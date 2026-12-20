"""Player appearance Re-ID clustering and substitution-based game segmentation.

Provides zero-external-weight multi-region LAB+HSV appearance Re-ID with CLAHE
luminance normalization, temporal cannot-link AgglomerativeClustering, and
sliding-window + rest-gap game boundary segmentation.
"""

from __future__ import annotations

import bisect
import gc
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import cv2
import numpy as np

from .detector_tracker import CropCollector, RawPersonTrack, RawVideoTracks, compute_bbox_iou
from .schema import CourtCalibration, GameSegment, PlayerInfo

logger = logging.getLogger(__name__)

# High-contrast sports broadcast palette (hex RGB) for distinct player badges/trails.
PLAYER_COLOR_PALETTE: list[str] = [
    "#FF5252",  # Coral Red
    "#29B6F6",  # Sky Blue
    "#66BB6A",  # Emerald Green
    "#FFA726",  # Vivid Orange
    "#AB47BC",  # Amethyst Purple
    "#26C6DA",  # Cyan Teal
    "#FFEE58",  # Warm Yellow
    "#EC407A",  # Magenta Pink
    "#9CCC65",  # Lime Green
    "#FF7043",  # Deep Tangerine
    "#5C6BC0",  # Indigo
    "#26A69A",  # Seafoam
    "#D4E157",  # Chartreuse
    "#8D6E63",  # Bronze
    "#78909C",  # Cool Slate
    "#EF5350",  # Crimson
]

CANNOT_LINK_DISTANCE = 100.0


def _natural_player_sort_key(player_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", str(player_id))
    if match:
        return (int(match.group(1)), str(player_id))
    return (10**9, str(player_id))


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _smooth_hist(hist: np.ndarray, circular: bool = False) -> np.ndarray:
    """Apply light 3-tap [0.25, 0.5, 0.25] bin smoothing to reduce bin-edge sensitivity."""
    h = np.asarray(hist, dtype=np.float32).ravel()
    if h.size < 3:
        return h
    if circular:
        return 0.25 * np.roll(h, 1) + 0.50 * h + 0.25 * np.roll(h, -1)
    padded = np.pad(h, (1, 1), mode="edge")
    return 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]


def _region_lab_hsv_hist(lab_roi: np.ndarray, hsv_roi: np.ndarray) -> np.ndarray:
    """Compute concatenated L2-normalized LAB + HSV histograms for a body region.

    Uses 3-tap bin smoothing, saturation-gated Hue (so white/black/gray regions
    do not falsely match on H=0), and downweighted luminance (L/V) for outdoor
    shadow robustness while retaining light-vs-dark jersey discrimination.
    """
    if lab_roi.size == 0 or hsv_roi.size == 0:
        return np.zeros(68, dtype=np.float32)

    n_pix = float(max(1, lab_roi.shape[0] * lab_roi.shape[1]))

    h_l = _smooth_hist(cv2.calcHist([lab_roi], [0], None, [8], [0, 256])) / n_pix
    h_a = _smooth_hist(cv2.calcHist([lab_roi], [1], None, [12], [0, 256])) / n_pix
    h_b = _smooth_hist(cv2.calcHist([lab_roi], [2], None, [12], [0, 256])) / n_pix

    # Only chromatic pixels (S >= 25) vote in Hue so achromatic black/white stay distinct.
    sat_mask = (hsv_roi[:, :, 1] >= 25).astype(np.uint8) * 255
    h_h = _smooth_hist(cv2.calcHist([hsv_roi], [0], sat_mask, [16], [0, 180]), circular=True) / n_pix
    h_s = _smooth_hist(cv2.calcHist([hsv_roi], [1], None, [12], [0, 256])) / n_pix
    h_v = _smooth_hist(cv2.calcHist([hsv_roi], [2], None, [8], [0, 256])) / n_pix

    feat = np.concatenate(
        [
            0.60 * h_l,
            1.15 * h_a,
            1.15 * h_b,
            1.35 * h_h,
            1.00 * h_s,
            0.45 * h_v,
        ]
    ).astype(np.float32)
    return _l2_normalize(feat)


def _geometry_cue(width: float, height: float) -> np.ndarray:
    """Compact aspect-ratio and relative-height cue vector."""
    h = max(1.0, float(height))
    w = max(1.0, float(width))
    aspect = float(np.clip(w / h, 0.15, 1.5))
    rel_h = float(np.clip(h / 250.0, 0.1, 2.0))
    vec = np.array(
        [aspect, max(0.0, 1.2 - aspect), rel_h, 1.0 / (1.0 + rel_h)],
        dtype=np.float32,
    )
    return _l2_normalize(vec)


def extract_crop_feature(
    crop_bgr: np.ndarray,
    bbox_wh: Optional[tuple[float, float]] = None,
    weights: tuple[float, float, float, float] = (0.50, 0.30, 0.15, 0.05),
) -> np.ndarray:
    """Extract multi-region appearance feature from a single BGR person crop.

    Applies blended CLAHE luminance normalization in LAB space to handle harsh
    outdoor shadows while preserving global dark-vs-light jersey contrast.

    Region weights (default):
      - Upper body (jersey/shirt, y=0.15..0.50): 0.50
      - Lower body (shorts,       y=0.50..0.78): 0.30
      - Shoes/lower-leg          (y=0.78..0.98): 0.15
      - Aspect-ratio / height cue:               0.05
    """
    w_upper, w_lower, w_shoes, w_geom = (float(x) for x in weights)
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim < 2:
        return np.zeros(68 * 3 + 4, dtype=np.float32)

    if crop_bgr.ndim == 2:
        bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr = crop_bgr

    h, w = bgr.shape[:2]
    if h < 6 or w < 4:
        return np.zeros(68 * 3 + 4, dtype=np.float32)

    # Normalize to a consistent compact working size for fast, uniform histograms.
    resized = cv2.resize(bgr, (64, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_clahe = clahe.apply(l_ch)
    # Blend CLAHE with original L so outdoor shadows normalize without collapsing
    # uniform solid black vs white jerseys.
    l_norm = cv2.addWeighted(l_clahe, 0.70, l_ch, 0.30, 0)
    lab_norm = cv2.merge([l_norm, a_ch, b_ch])
    bgr_norm = cv2.cvtColor(lab_norm, cv2.COLOR_LAB2BGR)
    hsv_norm = cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2HSV)

    # Focus on inner horizontal band [15%..85%] to reject court background edges.
    rh, rw = lab_norm.shape[:2]
    x1 = max(0, int(round(rw * 0.15)))
    x2 = min(rw, int(round(rw * 0.85)))
    if x2 <= x1:
        x1, x2 = 0, rw

    y_u1, y_u2 = int(round(rh * 0.15)), int(round(rh * 0.50))
    y_l1, y_l2 = int(round(rh * 0.50)), int(round(rh * 0.78))
    y_s1, y_s2 = int(round(rh * 0.78)), int(round(rh * 0.98))

    f_upper = _region_lab_hsv_hist(lab_norm[y_u1:y_u2, x1:x2], hsv_norm[y_u1:y_u2, x1:x2])
    f_lower = _region_lab_hsv_hist(lab_norm[y_l1:y_l2, x1:x2], hsv_norm[y_l1:y_l2, x1:x2])
    f_shoes = _region_lab_hsv_hist(lab_norm[y_s1:y_s2, x1:x2], hsv_norm[y_s1:y_s2, x1:x2])

    gw, gh = bbox_wh if bbox_wh is not None else (float(w), float(h))
    f_geom = _geometry_cue(gw, gh)

    # Scaling unit-norm sub-vectors by sqrt(weight) makes dot product equal the
    # exact weighted sum of per-region cosine similarities.
    combined = np.concatenate(
        [
            math.sqrt(max(0.0, w_upper)) * f_upper,
            math.sqrt(max(0.0, w_lower)) * f_lower,
            math.sqrt(max(0.0, w_shoes)) * f_shoes,
            math.sqrt(max(0.0, w_geom)) * f_geom,
        ]
    ).astype(np.float32)
    return _l2_normalize(combined)


def tracks_overlap_in_time(
    pts_a: Sequence[RawPersonTrack],
    pts_b: Sequence[RawPersonTrack],
    min_overlap_frames: int = 1,
    time_tol_sec: float = 0.04,
) -> bool:
    """Return True if two tracklets coexist on screen simultaneously."""
    if not pts_a or not pts_b:
        return False

    frames_a = {pt.frame_idx for pt in pts_a}
    frames_b = {pt.frame_idx for pt in pts_b}
    if len(frames_a & frames_b) >= min_overlap_frames:
        return True

    if time_tol_sec <= 0.0:
        return False

    times_a = sorted(pt.t for pt in pts_a)
    times_b = sorted(pt.t for pt in pts_b)
    if times_a[-1] + time_tol_sec < times_b[0] or times_b[-1] + time_tol_sec < times_a[0]:
        return False

    i = j = 0
    overlaps = 0
    while i < len(times_a) and j < len(times_b):
        diff = times_a[i] - times_b[j]
        if abs(diff) <= time_tol_sec:
            overlaps += 1
            if overlaps >= min_overlap_frames:
                return True
            i += 1
            j += 1
        elif diff < 0:
            i += 1
        else:
            j += 1
    return False


def _complete_linkage_cluster_fallback(
    dist_matrix: np.ndarray, distance_threshold: float
) -> np.ndarray:
    """Pure-NumPy complete-linkage agglomerative clustering fallback."""
    n = dist_matrix.shape[0]
    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_pair: Optional[tuple[int, int]] = None
        best_dist = float("inf")
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d_max = float(np.max(dist_matrix[np.ix_(clusters[i], clusters[j])]))
                if d_max < best_dist:
                    best_dist = d_max
                    best_pair = (i, j)
        if best_pair is None or best_dist >= distance_threshold:
            break
        ci, cj = best_pair
        clusters[ci].extend(clusters[cj])
        clusters.pop(cj)

    labels = np.zeros(n, dtype=int)
    for cid, members in enumerate(clusters):
        for m in members:
            labels[m] = cid
    return labels


@dataclass
class _TrackKinematics:
    """Start/end timestamps, 2D court-meter endpoints, and ending velocity vector."""

    t_start: float
    t_end: float
    p_start: np.ndarray  # shape (2,), meters
    p_end: np.ndarray    # shape (2,), meters
    v_end: np.ndarray    # shape (2,), m/s


def _project_foot_to_court_m(
    foot_px: tuple[float, float],
    H: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    court_size_m: tuple[float, float] = (15.0, 14.0),
) -> np.ndarray:
    """Project image foot coordinate to FIBA court meters (softly clamped to court bounds)."""
    court_w, court_l = float(court_size_m[0]), float(court_size_m[1])
    fx, fy = float(foot_px[0]), float(foot_px[1])
    if H is not None:
        vec = H @ np.array([fx, fy, 1.0], dtype=np.float64)
        w = float(vec[2])
        if abs(w) > 1e-4:
            xm, ym = float(vec[0] / w), float(vec[1] / w)
            if -60.0 <= xm <= 75.0 and -60.0 <= ym <= 75.0:
                xm = float(np.clip(xm, -0.5, court_w + 0.5))
                ym = float(np.clip(ym, -0.5, court_l + 0.5))
                return np.array([xm, ym], dtype=np.float64)
    w_safe = float(max(1, img_w))
    h_safe = float(max(1, img_h))
    xm = float(np.clip((fx / w_safe) * court_w, -0.5, court_w + 0.5))
    ym = float(np.clip((fy / h_safe) * court_l, -0.5, court_l + 0.5))
    return np.array([xm, ym], dtype=np.float64)


def _extract_track_kinematics(
    pts: Sequence[RawPersonTrack],
    H: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    max_speed_mps: float = 10.5,
    court_size_m: tuple[float, float] = (15.0, 14.0),
) -> _TrackKinematics:
    """Extract chronological endpoints (3-frame median when len>=5) and clamped ending velocity."""
    ordered = sorted(pts, key=lambda p: (p.t, p.frame_idx))
    t_start = float(ordered[0].t)
    t_end = float(ordered[-1].t)

    if len(ordered) >= 5:
        start_pts = np.stack(
            [_project_foot_to_court_m(p.foot_px, H, img_w, img_h, court_size_m) for p in ordered[:3]],
            axis=0,
        )
        end_pts = np.stack(
            [_project_foot_to_court_m(p.foot_px, H, img_w, img_h, court_size_m) for p in ordered[-3:]],
            axis=0,
        )
        p_start = np.median(start_pts, axis=0)
        p_end = np.median(end_pts, axis=0)
        t_end_eff = float(np.median([float(p.t) for p in ordered[-3:]]))
        search_from = len(ordered) - 3
    else:
        p_start = _project_foot_to_court_m(ordered[0].foot_px, H, img_w, img_h, court_size_m)
        p_end = _project_foot_to_court_m(ordered[-1].foot_px, H, img_w, img_h, court_size_m)
        t_end_eff = t_end
        search_from = len(ordered) - 2

    v_end = np.zeros(2, dtype=np.float64)
    if len(ordered) >= 2 and (t_end_eff - t_start) > 1e-4:
        # Look back ~0.12..0.50s before track end for a stable velocity estimate.
        ref_idx = 0
        for k in range(max(0, search_from), -1, -1):
            dt_back = t_end_eff - float(ordered[k].t)
            if dt_back >= 0.12:
                ref_idx = k
                if dt_back <= 0.50:
                    break
        dt_v = t_end_eff - float(ordered[ref_idx].t)
        if dt_v > 1e-4:
            p_ref = _project_foot_to_court_m(ordered[ref_idx].foot_px, H, img_w, img_h, court_size_m)
            v_raw = (p_end - p_ref) / dt_v
            speed = float(np.linalg.norm(v_raw))
            if speed > max_speed_mps > 0.0:
                v_raw = v_raw * (max_speed_mps / speed)
            v_end = v_raw

    return _TrackKinematics(
        t_start=t_start,
        t_end=t_end,
        p_start=p_start,
        p_end=p_end,
        v_end=v_end,
    )


def _crop_lab_signature(crop: np.ndarray) -> Optional[np.ndarray]:
    """Extract raw-BGR (NO CLAHE) 3-zone inner torso + shorts + knee-band CIELAB (9-dim).

    Samples tight inner boxes on (64, 128) resized crops to exclude court background:
      - Inner torso:  y in [22..62),  x in [18..46) (median L, a, b)
      - Inner shorts: y in [68..98),  x in [16..48) (median L, a, b)
      - Knee band:    y in [87..108), x in [12..52) (25th-percentile L ignores bright
        court floor between striding legs; median a, b)
    """
    if crop is None or crop.size == 0 or crop.ndim < 2:
        return None
    bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR) if crop.ndim == 2 else crop
    if bgr.shape[0] < 6 or bgr.shape[1] < 4:
        return None
    resized = cv2.resize(bgr, (64, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    top_roi = lab[22:62, 18:46].reshape(-1, 3)
    bot_roi = lab[68:98, 16:48].reshape(-1, 3)
    leg_roi = lab[87:108, 12:52].reshape(-1, 3)
    if top_roi.size == 0 or bot_roi.size == 0 or leg_roi.size == 0:
        return None
    leg_sig = np.array(
        [
            float(np.percentile(leg_roi[:, 0], 25)),
            float(np.median(leg_roi[:, 1])),
            float(np.median(leg_roi[:, 2])),
        ],
        dtype=np.float64,
    )
    return np.concatenate(
        [
            np.median(top_roi, axis=0),
            np.median(bot_roi, axis=0),
            leg_sig,
        ]
    ).astype(np.float64)


def _extract_jersey_shorts_lab(
    crops: Sequence[np.ndarray],
    min_upright_aspect: float = 1.35,
) -> Optional[np.ndarray]:
    """Extract raw-BGR (NO CLAHE) 3-zone median CIELAB vector (9-dim).

    Returns `(L_top, a_top, b_top, L_bot, a_bot, b_bot, L_leg, a_leg, b_leg)` as
    a float64 numpy array of shape `(9,)`, preferring upright crops (`h / w >= 1.35`).
    """
    valid_crops: list[np.ndarray] = []
    upright_crops: list[np.ndarray] = []
    for crop in crops:
        if crop is None or crop.size == 0 or crop.ndim < 2:
            continue
        ch, cw = crop.shape[:2]
        if ch < 6 or cw < 4:
            continue
        valid_crops.append(crop)
        if (float(ch) / float(max(cw, 1))) >= min_upright_aspect:
            upright_crops.append(crop)

    chosen = upright_crops if upright_crops else valid_crops
    sigs: list[np.ndarray] = []
    for crop in chosen:
        sig = _crop_lab_signature(crop)
        if sig is not None:
            sigs.append(sig)
    if not sigs:
        return None
    return np.median(np.stack(sigs, axis=0), axis=0).astype(np.float64)


def _unpack_kit_sig(
    sig: Union[np.ndarray, Sequence[float], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Normalize 9-dim vector, legacy 6-dim vector, or legacy (top, bot) tuple."""
    if isinstance(sig, tuple) and len(sig) == 2 and np.asarray(sig[0]).size == 3:
        return (
            np.asarray(sig[0], dtype=np.float64).ravel()[:3],
            np.asarray(sig[1], dtype=np.float64).ravel()[:3],
            None,
        )
    arr = np.asarray(sig, dtype=np.float64).ravel()
    top = arr[0:3]
    bot = arr[3:6]
    leg = arr[6:9] if arr.size >= 9 else None
    return top, bot, leg


def _compute_kit_distance(
    sig_a: Union[np.ndarray, Sequence[float], tuple[np.ndarray, np.ndarray]],
    sig_b: Union[np.ndarray, Sequence[float], tuple[np.ndarray, np.ndarray]],
) -> tuple[float, bool]:
    """Compute normalized [0, 1] 3-zone kit LAB distance and hard-mismatch flag.

    Handles both 9-dim (torso + shorts + lower-leg/knee-sleeves/socks) and legacy
    6-dim signatures cleanly. Includes a same-uniform accessory mismatch guard
    to separate identical-jersey teammates wearing different knee-sleeves/socks.
    """
    top_a, bot_a, leg_a = _unpack_kit_sig(sig_a)
    top_b, bot_b, leg_b = _unpack_kit_sig(sig_b)

    d_ab_top = math.hypot(float(top_a[1] - top_b[1]), float(top_a[2] - top_b[2])) / 42.0
    d_ab_bot = math.hypot(float(bot_a[1] - bot_b[1]), float(bot_a[2] - bot_b[2])) / 48.0

    # Shadow-invariant top-vs-bottom polarity contrast (L_top - L_bot)
    c_tb_a = float(top_a[0] - bot_a[0])
    c_tb_b = float(top_b[0] - bot_b[0])
    d_pol = abs(c_tb_a - c_tb_b) / 110.0

    # Soft absolute luminance diff for solid-color light vs dark separation
    top_l_a, top_l_b = float(top_a[0]), float(top_b[0])
    bot_l_a, bot_l_b = float(bot_a[0]), float(bot_b[0])
    top_l_diff = abs(top_l_a - top_l_b)
    bot_l_diff = abs(bot_l_a - bot_l_b)
    top_l_ratio = min(top_l_a, top_l_b) / max(top_l_a, top_l_b, 1.0)
    bot_l_ratio = min(bot_l_a, bot_l_b) / max(bot_l_a, bot_l_b, 1.0)
    d_lum = (0.65 * top_l_diff + 0.35 * bot_l_diff) / 130.0

    # Hard kit-mismatch guard (shadow-safe for 0.65x sRGB shadow where L ratio is ~0.68..0.73).
    hard_mismatch = bool(
        d_ab_top >= 0.82
        or d_ab_bot >= 0.85
        or d_pol >= 0.80
        or (top_l_diff >= 55.0 and top_l_ratio < 0.56)
        or (bot_l_diff >= 55.0 and bot_l_ratio < 0.56)
    )

    if leg_a is not None and leg_b is not None:
        d_leg = abs(float(leg_a[0] - leg_b[0])) / 95.0
        d_leg_pol = abs(float((bot_a[0] - leg_a[0]) - (bot_b[0] - leg_b[0]))) / 95.0
        kit_dist = min(
            1.0,
            0.32 * d_ab_top
            + 0.13 * d_ab_bot
            + 0.30 * d_pol
            + 0.13 * d_lum
            + 0.12 * min(1.5, 0.5 * d_leg + 0.5 * d_leg_pol),
        )
        # Illumination-invariant shorts-to-leg contrast ratio distinguishes black knee sleeves
        # from bare legs / white socks without falsely splitting the same player in 0.65x shadow.
        scale_a = max(float(top_a[0]), float(bot_a[0]), float(leg_a[0]), 60.0)
        scale_b = max(float(top_b[0]), float(bot_b[0]), float(leg_b[0]), 60.0)
        rel_leg_a = float(leg_a[0] - bot_a[0]) / scale_a
        rel_leg_b = float(leg_b[0] - bot_b[0]) / scale_b
        if (
            d_ab_top < 0.55
            and d_pol < 0.60
            and d_leg >= 0.50
            and d_leg_pol >= 0.50
            and abs(rel_leg_a - rel_leg_b) >= 0.22
        ):
            kit_dist = max(kit_dist, 0.58)
            hard_mismatch = True
    else:
        kit_dist = min(1.0, 0.35 * d_ab_top + 0.15 * d_ab_bot + 0.35 * d_pol + 0.15 * d_lum)

    return float(kit_dist), hard_mismatch


def _find_kit_switch_split_frames(
    lab_samples: Sequence[tuple[int, np.ndarray]],
    window_frames: int = 15,
    min_side_samples: int = 5,
    kit_switch_threshold: float = 0.48,
) -> list[int]:
    """Recursively locate exact persistent intra-track kit-switch transition frames.

    1. Scans sliding ~15-frame median windows to detect any persistent kit change
       (`kit_dist >= kit_switch_threshold`) without triggering on transient occluders.
    2. Refines the exact split index inside the transition zone by maximizing
       individual-frame assignment to the pre-switch vs post-switch kit signatures,
       eliminating plateau/window-edge over-splitting.
    """
    n = len(lab_samples)
    if n < 2 * min_side_samples:
        return []

    best_idx = -1
    best_dist = 0.0
    best_sigs: Optional[tuple[np.ndarray, np.ndarray]] = None
    best_span: tuple[int, int] = (0, n)
    frames = [s[0] for s in lab_samples]

    for b in range(min_side_samples, n - min_side_samples + 1):
        f_b = frames[b]
        left_idxs = [k for k in range(b) if (f_b - frames[k]) <= window_frames]
        if len(left_idxs) < min_side_samples:
            left_idxs = list(range(max(0, b - min_side_samples), b))
        right_idxs = [k for k in range(b, n) if (frames[k] - f_b) <= window_frames]
        if len(right_idxs) < min_side_samples:
            right_idxs = list(range(b, min(n, b + min_side_samples)))

        sig_l = np.median(np.stack([lab_samples[k][1] for k in left_idxs], axis=0), axis=0)
        sig_r = np.median(np.stack([lab_samples[k][1] for k in right_idxs], axis=0), axis=0)
        kd, _ = _compute_kit_distance(sig_l, sig_r)
        if kd >= kit_switch_threshold and kd > best_dist:
            best_dist = kd
            best_idx = b
            best_sigs = (sig_l, sig_r)
            best_span = (left_idxs[0], right_idxs[-1] + 1)

    if best_idx < 0 or best_sigs is None:
        return []

    # Refine exact split index inside [span_lo .. span_hi) by individual-frame kit votes.
    sig_l, sig_r = best_sigs
    span_lo, span_hi = best_span
    votes = []
    for k in range(span_lo, span_hi):
        fk_sig = lab_samples[k][1]
        d_l, _ = _compute_kit_distance(fk_sig, sig_l)
        d_r, _ = _compute_kit_distance(fk_sig, sig_r)
        votes.append(d_r - d_l)  # >0 closer to left kit, <0 closer to right kit

    s_lo = max(min_side_samples, span_lo + 1)
    s_hi = min(n - min_side_samples, span_hi - 1)
    refined_idx = best_idx
    if s_lo <= s_hi:
        best_sep = -float("inf")
        total_v = sum(votes)
        prefix_v = 0.0
        for rel_i in range(len(votes)):
            abs_s = span_lo + rel_i
            if s_lo <= abs_s <= s_hi:
                sep = prefix_v - (total_v - prefix_v)
                if sep > best_sep:
                    best_sep = sep
                    refined_idx = abs_s
            prefix_v += votes[rel_i]

    split_frame = frames[refined_idx]
    left_splits = _find_kit_switch_split_frames(
        lab_samples[:refined_idx],
        window_frames=window_frames,
        min_side_samples=min_side_samples,
        kit_switch_threshold=kit_switch_threshold,
    )
    right_splits = _find_kit_switch_split_frames(
        lab_samples[refined_idx:],
        window_frames=window_frames,
        min_side_samples=min_side_samples,
        kit_switch_threshold=kit_switch_threshold,
    )
    return sorted(set(left_splits + [split_frame] + right_splits))


def _detect_teleport_cut_frames(
    person_tracks: dict[int, list[RawPersonTrack]],
    min_tracks: int = 3,
    dist_px: float = 90.0,
    max_frame_step: int = 4,
) -> set[int]:
    """Detect frames where >= min_tracks simultaneous tracks teleport > dist_px in 1 step."""
    counts: Counter[int] = Counter()
    for pts in person_tracks.values():
        ordered = sorted(pts, key=lambda p: p.frame_idx)
        for k in range(1, len(ordered)):
            p0 = ordered[k - 1]
            p1 = ordered[k]
            df = p1.frame_idx - p0.frame_idx
            if df <= 0 or df > max_frame_step:
                continue
            cx0 = 0.5 * (p0.bbox[0] + p0.bbox[2])
            cy0 = 0.5 * (p0.bbox[1] + p0.bbox[3])
            cx1 = 0.5 * (p1.bbox[0] + p1.bbox[2])
            cy1 = 0.5 * (p1.bbox[1] + p1.bbox[3])
            if math.hypot(cx1 - cx0, cy1 - cy0) > dist_px:
                counts[p1.frame_idx] += 1
    return {f for f, cnt in counts.items() if cnt >= min_tracks}


def _detect_mad_cut_frames(
    mad_series: Sequence[tuple[int, float]],
    mad_min: float = 9.5,
    mad_ratio: float = 3.2,
    half_window: int = 15,
) -> set[int]:
    """Flag frames where 320x180 grayscale MAD spikes sharply above local median."""
    n = len(mad_series)
    if n < 2:
        return set()
    vals = [m for _, m in mad_series]
    cuts: set[int] = set()
    for i, (fidx, mv) in enumerate(mad_series):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        neighbors = [vals[k] for k in range(lo, hi) if k != i]
        local_med = float(np.median(neighbors)) if neighbors else 0.0
        if mv >= max(mad_min, mad_ratio * local_med):
            cuts.add(int(fidx))
    return cuts


def split_tracks_on_cuts_and_appearance(
    tracks: RawVideoTracks,
    video_path: Optional[Union[str, Path]] = None,
    mad_min: float = 9.5,
    mad_ratio: float = 3.2,
    teleport_min_tracks: int = 3,
    teleport_dist_px: float = 90.0,
    min_kit_split_frames: int = 20,
    kit_window_frames: int = 15,
    kit_switch_threshold: float = 0.48,
    min_upright_aspect: float = 1.35,
    max_crops_per_track: int = 8,
    extra_cut_frames: Optional[Iterable[int]] = None,
    per_frame_crops: Optional[dict[tuple[int, int], np.ndarray]] = None,
) -> RawVideoTracks:
    """Split tracks across same-camera jump-cuts and intra-track kit switches.

    Callable automatically at the end of `HalfCourtDetectorTracker.process_video`
    AND standalone on saved `scan_tracks.pkl` checkpoints:
      1. Detects same-camera jump-cuts via 320x180 grayscale frame-to-frame MAD
         spikes (`mad >= max(9.5, 3.2 * local_median_mad)`) OR `>= 3` simultaneous
         tracks teleporting `> 90px` in 1 step, splitting every crossing track.
      2. For every resulting tracklet `>= 20` frames, samples upright (`h/w >= 1.35`)
         inner torso+shorts CIELAB signatures in ~15-frame windows; splits on
         persistent kit switches (`_compute_kit_distance >= 0.48`).
      3. Re-populates `tracks.track_crops` cleanly via `CropCollector` for all
         surviving / newly split tracklets when `video_path` or `per_frame_crops`
         is available.
    """
    if not tracks.person_tracks:
        return tracks

    # Index original detections by frame for single-pass video scanning.
    by_frame: dict[int, list[RawPersonTrack]] = defaultdict(list)
    track_len: dict[int, int] = {}
    for tid, pts in tracks.person_tracks.items():
        track_len[tid] = len(pts)
        for pt in pts:
            by_frame[int(pt.frame_idx)].append(pt)

    sorted_frames = sorted(by_frame.keys())
    cut_frames: set[int] = set(int(f) for f in (extra_cut_frames or ()))
    cut_frames.update(
        _detect_teleport_cut_frames(
            tracks.person_tracks,
            min_tracks=teleport_min_tracks,
            dist_px=teleport_dist_px,
        )
    )

    # Collect per-(orig_tid, frame_idx) upright LAB signatures and candidate crops in 1 pass.
    lab_by_orig_tid: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    saved_frames_crops: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    mad_series: list[tuple[int, float]] = []

    has_video = bool(video_path) and Path(str(video_path)).is_file()
    if has_video and sorted_frames:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            try:
                max_needed = sorted_frames[-1]
                needed_set = set(sorted_frames)
                prev_small_gray: Optional[np.ndarray] = None
                crop_count_by_tid: Counter[int] = Counter()
                last_crop_f_by_tid: dict[int, int] = {}

                fidx = 0
                while fidx <= max_needed:
                    if fidx in needed_set:
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None:
                            break
                        small_gray = cv2.resize(
                            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY),
                            (320, 180),
                            interpolation=cv2.INTER_AREA,
                        ).astype(np.float32)
                        if prev_small_gray is not None:
                            mad_val = float(np.mean(np.abs(small_gray - prev_small_gray)))
                            mad_series.append((fidx, mad_val))
                        prev_small_gray = small_gray

                        fh, fw = frame_bgr.shape[:2]
                        frame_pts = by_frame[fidx]
                        for i, pt in enumerate(frame_pts):
                            x1 = max(0, int(math.floor(pt.bbox[0])))
                            y1 = max(0, int(math.floor(pt.bbox[1])))
                            x2 = min(fw, int(math.ceil(pt.bbox[2])))
                            y2 = min(fh, int(math.ceil(pt.bbox[3])))
                            cw, ch = x2 - x1, y2 - y1
                            if cw < 12 or ch < 20:
                                continue

                            occluded = False
                            for j, other in enumerate(frame_pts):
                                if i != j and compute_bbox_iou(pt.bbox, other.bbox) > 0.25:
                                    occluded = True
                                    break
                            if occluded:
                                continue

                            crop = frame_bgr[y1:y2, x1:x2]
                            aspect = float(ch) / float(max(cw, 1))
                            if track_len.get(pt.track_id, 0) >= min_kit_split_frames and aspect >= min_upright_aspect:
                                sig = _crop_lab_signature(crop)
                                if sig is not None:
                                    lab_by_orig_tid[pt.track_id].append((fidx, sig))

                            # Retain clean crops spaced along the track for post-split CropCollector.
                            if pt.in_court and cw >= 16 and ch >= 32:
                                t_total = track_len.get(pt.track_id, 1)
                                spacing = 2 if t_total <= 24 else 4
                                prev_cf = last_crop_f_by_tid.get(pt.track_id, -999)
                                if (fidx - prev_cf) >= spacing or crop_count_by_tid[pt.track_id] < 3:
                                    gray_c = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                                    sharp = min(float(cv2.Laplacian(gray_c, cv2.CV_64F).var()) / 500.0, 2.0)
                                    area_sc = min((cw * ch) / 20000.0, 1.5)
                                    upright_bonus = 0.6 if aspect >= min_upright_aspect else 0.0
                                    qual = float(pt.conf) * 2.0 + sharp + area_sc + upright_bonus
                                    saved_frames_crops[(pt.track_id, fidx)] = (crop.copy(), qual)
                                    last_crop_f_by_tid[pt.track_id] = fidx
                                    crop_count_by_tid[pt.track_id] += 1
                    else:
                        if not cap.grab():
                            break
                    fidx += 1
            finally:
                cap.release()

        cut_frames.update(
            _detect_mad_cut_frames(mad_series, mad_min=mad_min, mad_ratio=mad_ratio)
        )
    elif per_frame_crops:
        for (tid, fidx), crop in sorted(per_frame_crops.items()):
            if crop is None or crop.size == 0 or crop.ndim < 2:
                continue
            ch, cw = crop.shape[:2]
            aspect = float(ch) / float(max(cw, 1))
            if track_len.get(tid, 0) >= min_kit_split_frames and aspect >= min_upright_aspect:
                sig = _crop_lab_signature(crop)
                if sig is not None:
                    lab_by_orig_tid[tid].append((int(fidx), sig))
            saved_frames_crops[(int(tid), int(fidx))] = (crop.copy(), 1.0)

    sorted_cuts = sorted(cut_frames)
    next_tid = max(tracks.person_tracks.keys(), default=0) + 1
    new_person_tracks: dict[int, list[RawPersonTrack]] = {}
    new_track_crops: dict[int, list[np.ndarray]] = {}
    split_occurred = False

    def _collect_crops_for_segment(orig_tid: int, seg_pts: Sequence[RawPersonTrack]) -> list[np.ndarray]:
        candidates: list[tuple[float, int, np.ndarray]] = []
        for pt in seg_pts:
            item = saved_frames_crops.get((orig_tid, int(pt.frame_idx)))
            if item is not None:
                candidates.append((item[1], int(pt.frame_idx), item[0]))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return [c for _, _, c in candidates[:max_crops_per_track]]
        return []

    for orig_tid, raw_pts in sorted(tracks.person_tracks.items()):
        ordered = sorted(raw_pts, key=lambda p: (p.frame_idx, p.t))
        if not ordered:
            continue

        # 1. Split across jump-cut frames.
        cut_segments: list[list[RawPersonTrack]] = []
        cur_seg: list[RawPersonTrack] = [ordered[0]]
        for k in range(1, len(ordered)):
            prev_f = ordered[k - 1].frame_idx
            curr_f = ordered[k].frame_idx
            crossed_cut = any(prev_f < cf <= curr_f for cf in sorted_cuts)
            if crossed_cut:
                cut_segments.append(cur_seg)
                cur_seg = [ordered[k]]
            else:
                cur_seg.append(ordered[k])
        cut_segments.append(cur_seg)

        # 2. Within each cut segment >= min_kit_split_frames, split on persistent kit switches.
        final_segments: list[list[RawPersonTrack]] = []
        orig_labs = lab_by_orig_tid.get(orig_tid, [])
        for seg in cut_segments:
            if len(seg) >= min_kit_split_frames and orig_labs:
                f_lo = seg[0].frame_idx
                f_hi = seg[-1].frame_idx
                seg_labs = [s for s in orig_labs if f_lo <= s[0] <= f_hi]
                kit_splits = _find_kit_switch_split_frames(
                    seg_labs,
                    window_frames=kit_window_frames,
                    min_side_samples=5,
                    kit_switch_threshold=kit_switch_threshold,
                )
                if kit_splits:
                    sub_cur: list[RawPersonTrack] = []
                    split_ptr = 0
                    for pt in seg:
                        while split_ptr < len(kit_splits) and pt.frame_idx >= kit_splits[split_ptr]:
                            if sub_cur:
                                final_segments.append(sub_cur)
                                sub_cur = []
                            split_ptr += 1
                        sub_cur.append(pt)
                    if sub_cur:
                        final_segments.append(sub_cur)
                    continue
            final_segments.append(seg)

        if len(final_segments) > 1:
            split_occurred = True

        for seg_idx, seg in enumerate(final_segments):
            assigned_tid = orig_tid if seg_idx == 0 else next_tid
            if seg_idx > 0:
                next_tid += 1
            rebuilt_pts = [
                RawPersonTrack(
                    track_id=assigned_tid,
                    frame_idx=p.frame_idx,
                    t=p.t,
                    bbox=list(p.bbox),
                    conf=p.conf,
                    foot_px=p.foot_px,
                    in_court=p.in_court,
                )
                for p in seg
            ]
            new_person_tracks[assigned_tid] = rebuilt_pts

            seg_crops = _collect_crops_for_segment(orig_tid, seg)
            if seg_crops:
                new_track_crops[assigned_tid] = seg_crops
            elif len(final_segments) == 1 and orig_tid in tracks.track_crops:
                new_track_crops[assigned_tid] = list(tracks.track_crops[orig_tid])

    if not split_occurred and not has_video and not per_frame_crops:
        return tracks

    return RawVideoTracks(
        fps=tracks.fps,
        width=tracks.width,
        height=tracks.height,
        duration_sec=tracks.duration_sec,
        sampled_fps=tracks.sampled_fps,
        ball_dets=dict(tracks.ball_dets),
        person_tracks=new_person_tracks,
        net_flow_scores=dict(tracks.net_flow_scores),
        track_crops=new_track_crops,
        rim_bboxes={
            int(k): list(v) for k, v in (getattr(tracks, "rim_bboxes", None) or {}).items()
        },
    )


def _detect_track_turnover_cut_times(tracks: RawVideoTracks) -> list[float]:
    """Detect scene jump-cut timestamps via abrupt raw track-ID turnover.

    For adjacent processed frames (f0, f1), if >= 3 tracks exist at f0 and fewer
    than 35% of those track IDs survive at f1 AND across the next 4 frames,
    record f1's minimum timestamp as a scene jump-cut boundary.
    """
    raw_tids_by_fidx: dict[int, set[int]] = defaultdict(set)
    min_t_by_fidx: dict[int, float] = {}
    for tid, pts in tracks.person_tracks.items():
        tid_i = int(tid)
        for pt in pts:
            fidx = int(pt.frame_idx)
            raw_tids_by_fidx[fidx].add(tid_i)
            t_val = float(pt.t)
            prev_t = min_t_by_fidx.get(fidx)
            if prev_t is None or t_val < prev_t:
                min_t_by_fidx[fidx] = t_val

    sorted_fidxs = sorted(raw_tids_by_fidx.keys())
    n_f = len(sorted_fidxs)
    if n_f < 2:
        return []

    cut_times: list[float] = []
    for idx in range(n_f - 1):
        f0 = sorted_fidxs[idx]
        f1 = sorted_fidxs[idx + 1]
        s0 = raw_tids_by_fidx[f0]
        if len(s0) < 3:
            continue
        s1 = raw_tids_by_fidx[f1]
        s_ahead: set[int] = set()
        for k in range(idx + 1, min(n_f, idx + 5)):
            s_ahead.update(raw_tids_by_fidx[sorted_fidxs[k]])
        if not s_ahead:
            continue
        n0 = float(len(s0))
        if (len(s0 & s1) / n0) < 0.35 and (len(s0 & s_ahead) / n0) < 0.35:
            cut_times.append(min_t_by_fidx[f1])

    cut_times.sort()
    return cut_times


def _has_cut_between(
    cut_times: Sequence[float],
    t_a_end: float,
    t_b_start: float,
    pad_sec: float = 0.15,
) -> bool:
    """Return True if any scene jump-cut lies strictly in (t_a_end - pad, t_b_start + pad)."""
    if not cut_times:
        return False
    pos = bisect.bisect_right(cut_times, t_a_end - pad_sec)
    return pos < len(cut_times) and cut_times[pos] < (t_b_start + pad_sec)


@dataclass
class _ClusterProto:
    """Cached prototype statistics for Stage-2 cluster consolidation."""

    cid: int
    member_idxs: list[int]
    frames: set[int]
    total_frames: int
    color_feat: np.ndarray
    deep_feat: Optional[np.ndarray]
    kit_sig: Optional[np.ndarray]


class PlayerReIDClusterer:
    """Clusters fragmented tracklets into unified PlayerInfo identities.

    Uses multi-region LAB+HSV histograms with CLAHE shadow normalization,
    raw-BGR inner jersey+shorts LAB purity gating, optional video-centered
    torchvision ResNet18 embeddings, and complete-linkage AgglomerativeClustering
    with strict temporal cannot-link, 2D kinematic speed gating, and
    short-occlusion spatial continuity re-linking.
    """

    def __init__(
        self,
        distance_threshold: float = 0.26,
        min_track_frames: int = 1,
        filter_off_court: bool = True,
        min_in_court_ratio: float = 0.25,
        min_overlap_frames: int = 1,
        overlap_time_tol_sec: float = 0.04,
        region_weights: tuple[float, float, float, float] = (0.50, 0.30, 0.15, 0.05),
        use_deep_embedding: bool = False,
        deep_weight: float = 0.40,
        name_prefix: str = "球员",
        enable_kinematic_gate: bool = True,
        max_human_speed_mps: float = 10.5,
        pos_slack_m: float = 1.8,
        kinematic_gate_max_dt: float = 4.0,
        occlusion_relink_max_dt: float = 2.2,
        occlusion_relink_bonus: float = 0.12,
        occlusion_relink_max_app_dist: float = 0.46,
        occlusion_relink_max_speed_mps: float = 7.0,
        occlusion_relink_slack_m: float = 1.5,
        enable_prototype_consolidation: bool = True,
    ) -> None:
        self.distance_threshold = float(distance_threshold)
        self.min_track_frames = int(min_track_frames)
        self.filter_off_court = bool(filter_off_court)
        self.min_in_court_ratio = float(min_in_court_ratio)
        self.min_overlap_frames = int(min_overlap_frames)
        self.overlap_time_tol_sec = float(overlap_time_tol_sec)
        self.region_weights = region_weights
        self.use_deep_embedding = bool(use_deep_embedding)
        self.deep_weight = float(np.clip(deep_weight, 0.0, 0.9))
        self.name_prefix = str(name_prefix)
        self.enable_kinematic_gate = bool(enable_kinematic_gate)
        self.max_human_speed_mps = float(max_human_speed_mps)
        self.pos_slack_m = float(pos_slack_m)
        self.kinematic_gate_max_dt = float(kinematic_gate_max_dt)
        self.occlusion_relink_max_dt = float(occlusion_relink_max_dt)
        self.occlusion_relink_bonus = float(occlusion_relink_bonus)
        self.occlusion_relink_max_app_dist = float(occlusion_relink_max_app_dist)
        self.occlusion_relink_max_speed_mps = float(occlusion_relink_max_speed_mps)
        self.occlusion_relink_slack_m = float(occlusion_relink_slack_m)
        self.enable_prototype_consolidation = bool(enable_prototype_consolidation)

    def extract_track_feature(
        self,
        crops: Sequence[np.ndarray],
        track_points: Optional[Sequence[RawPersonTrack]] = None,
    ) -> np.ndarray:
        """Compute L2-normalized mean multi-region appearance feature for a tracklet."""
        avg_wh: Optional[tuple[float, float]] = None
        if track_points:
            ws = [max(1.0, pt.bbox[2] - pt.bbox[0]) for pt in track_points]
            hs = [max(1.0, pt.bbox[3] - pt.bbox[1]) for pt in track_points]
            avg_wh = (float(np.median(ws)), float(np.median(hs)))

        feats: list[np.ndarray] = []
        for crop in crops:
            f = extract_crop_feature(crop, bbox_wh=avg_wh, weights=self.region_weights)
            if np.linalg.norm(f) > 1e-6:
                feats.append(f)

        if feats:
            return _l2_normalize(np.mean(np.stack(feats, axis=0), axis=0))

        # Fallback when a synthetic tracklet has no image crops.
        fallback = np.zeros(68 * 3 + 4, dtype=np.float32)
        if avg_wh is not None:
            fallback[-4:] = _geometry_cue(avg_wh[0], avg_wh[1])
        return _l2_normalize(fallback)

    def _extract_deep_embeddings(
        self, tid_list: Sequence[int], track_crops: dict[int, list[np.ndarray]]
    ) -> Optional[dict[int, np.ndarray]]:
        """Optional torchvision ResNet18 visual embedding extraction."""
        if not self.use_deep_embedding:
            return None
        try:
            import torch
            import torchvision.models as models
        except Exception as exc:
            logger.warning("Deep Re-ID requested but torchvision unavailable: %s", exc)
            return None

        model = None
        try:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            weights_enum = getattr(models, "ResNet18_Weights", None)
            if weights_enum is not None:
                backbone = models.resnet18(weights=weights_enum.DEFAULT)
            else:
                backbone = models.resnet18(pretrained=True)
            model = torch.nn.Sequential(*list(backbone.children())[:-1]).to(device).eval()

            mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

            embeddings: dict[int, np.ndarray] = {}
            with torch.no_grad():
                for tid in tid_list:
                    crops = track_crops.get(tid, [])
                    if not crops:
                        continue
                    batch_imgs = []
                    for crop in crops:
                        rgb = cv2.cvtColor(
                            cv2.resize(crop, (128, 256), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2RGB,
                        )
                        batch_imgs.append(rgb.transpose(2, 0, 1))
                    tensor = (
                        torch.from_numpy(np.stack(batch_imgs, axis=0)).float().to(device) / 255.0
                    )
                    tensor = (tensor - mean) / std
                    out = model(tensor).flatten(1).cpu().numpy()
                    embeddings[tid] = _l2_normalize(np.mean(out, axis=0))
            return embeddings
        except Exception as exc:
            logger.warning("Deep Re-ID embedding failed (%s); falling back to color Re-ID.", exc)
            return None
        finally:
            if model is not None:
                del model
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _best_avatar_crop(crops: Sequence[np.ndarray]) -> Optional[np.ndarray]:
        best: Optional[np.ndarray] = None
        best_score = -1.0
        for crop in crops:
            if crop is None or crop.size == 0 or crop.ndim < 2:
                continue
            h, w = crop.shape[:2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            score = min(sharp / 400.0, 3.0) + min((h * w) / 15000.0, 2.0)
            if score > best_score:
                best_score = score
                best = crop
        return best

    @staticmethod
    def _save_png(crop: np.ndarray, out_path: Path) -> Optional[str]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            return None
        out_path.write_bytes(buf.tobytes())
        return str(out_path)

    def _run_agglomerative(self, dist_matrix: np.ndarray) -> np.ndarray:
        n = dist_matrix.shape[0]
        if n == 0:
            return np.array([], dtype=int)
        if n == 1:
            return np.array([0], dtype=int)

        try:
            from sklearn.cluster import AgglomerativeClustering

            try:
                model = AgglomerativeClustering(
                    n_clusters=None,
                    distance_threshold=self.distance_threshold,
                    metric="precomputed",
                    linkage="complete",
                )
            except TypeError:
                model = AgglomerativeClustering(
                    n_clusters=None,
                    distance_threshold=self.distance_threshold,
                    affinity="precomputed",
                    linkage="complete",
                )
            return np.asarray(model.fit_predict(dist_matrix), dtype=int)
        except ImportError:
            return _complete_linkage_cluster_fallback(dist_matrix, self.distance_threshold)

    def _compute_track_kinematics(
        self,
        valid_tids: Sequence[int],
        tracks: RawVideoTracks,
        calibration: Optional[CourtCalibration],
    ) -> list[_TrackKinematics]:
        H: Optional[np.ndarray] = None
        if calibration is not None and calibration.homography:
            try:
                cand_H = np.asarray(calibration.homography, dtype=np.float64)
                if cand_H.shape == (3, 3) and np.all(np.isfinite(cand_H)):
                    H = cand_H
            except Exception:
                H = None

        img_w = int(
            calibration.image_width
            if (calibration is not None and calibration.image_width > 0)
            else (tracks.width if tracks.width > 0 else 1280)
        )
        img_h = int(
            calibration.image_height
            if (calibration is not None and calibration.image_height > 0)
            else (tracks.height if tracks.height > 0 else 720)
        )
        return [
            _extract_track_kinematics(
                tracks.person_tracks[tid],
                H=H,
                img_w=img_w,
                img_h=img_h,
                max_speed_mps=self.max_human_speed_mps,
            )
            for tid in valid_tids
        ]

    def _apply_kinematic_constraints(
        self,
        dist_mat: np.ndarray,
        valid_tids: Sequence[int],
        tracks: RawVideoTracks,
        calibration: Optional[CourtCalibration],
        cut_times: Optional[Sequence[float]] = None,
        kinematics: Optional[Sequence[_TrackKinematics]] = None,
    ) -> None:
        """Apply cut-aware 2D kinematic teleportation cannot-link and occlusion re-link bonus."""
        if kinematics is None:
            kinematics = self._compute_track_kinematics(valid_tids, tracks, calibration)
        if cut_times is None:
            cut_times = _detect_track_turnover_cut_times(tracks)

        n = len(valid_tids)
        for i in range(n):
            ki = kinematics[i]
            for j in range(i + 1, n):
                if dist_mat[i, j] >= CANNOT_LINK_DISTANCE:
                    continue
                kj = kinematics[j]

                if ki.t_end < kj.t_start:
                    a, b = ki, kj
                elif kj.t_end < ki.t_start:
                    a, b = kj, ki
                else:
                    continue

                dt = b.t_start - a.t_end
                if dt <= 0.0:
                    continue

                # Across a scene jump-cut, skip BOTH teleport cannot-link and spatial continuity bonus.
                if cut_times and _has_cut_between(cut_times, a.t_end, b.t_start, pad_sec=0.15):
                    continue

                disp_vec = b.p_start - a.p_end
                dist_m = float(np.linalg.norm(disp_vec))

                # 1. Hard kinematic speed gate: impossible cross-court teleportation -> cannot-link.
                if dt <= self.kinematic_gate_max_dt:
                    max_reachable = self.max_human_speed_mps * dt + self.pos_slack_m
                    if dist_m > max_reachable:
                        dist_mat[i, j] = CANNOT_LINK_DISTANCE
                        dist_mat[j, i] = CANNOT_LINK_DISTANCE
                        continue

                # 2. Short-occlusion spatial continuity re-link bonus.
                if (
                    self.occlusion_relink_bonus > 0.0
                    and dt <= self.occlusion_relink_max_dt
                    and dist_mat[i, j] <= self.occlusion_relink_max_app_dist
                ):
                    relink_limit = self.occlusion_relink_max_speed_mps * dt + self.occlusion_relink_slack_m
                    if dist_m <= relink_limit:
                        pred_pos = a.p_end + a.v_end * dt
                        pred_err = float(np.linalg.norm(b.p_start - pred_pos))
                        best_err = min(dist_m, pred_err)
                        prox = max(0.0, 1.0 - best_err / max(relink_limit, 1e-6))

                        speed_a = float(np.linalg.norm(a.v_end))
                        if speed_a >= 0.4 and dist_m >= 0.25:
                            cos_align = float(np.dot(a.v_end, disp_vec) / (speed_a * dist_m))
                            if cos_align >= 0.0:
                                dir_factor = 0.70 + 0.30 * cos_align
                            else:
                                dir_factor = max(0.35, 0.70 + 0.35 * cos_align)
                        else:
                            dir_factor = 0.85

                        time_factor = max(
                            0.50,
                            1.0 - 0.25 * (dt / max(self.occlusion_relink_max_dt, 1e-6)),
                        )
                        bonus = self.occlusion_relink_bonus * prox * dir_factor * time_factor
                        new_d = max(0.0, float(dist_mat[i, j]) - bonus)
                        dist_mat[i, j] = new_d
                        dist_mat[j, i] = new_d

    def _consolidate_clusters(
        self,
        initial_groups: Sequence[list[int]],
        valid_tids: Sequence[int],
        tracks: RawVideoTracks,
        color_mat: np.ndarray,
        deep_by_idx: dict[int, np.ndarray],
        deep_is_centered: bool,
        kit_sigs: Sequence[Optional[np.ndarray]],
        kit_dist_mat: np.ndarray,
        kit_hard_mat: np.ndarray,
        kinematics: Sequence[_TrackKinematics],
        cut_times: Sequence[float],
    ) -> list[list[int]]:
        """Stage-2 prototype consolidation merging pure micro-clusters of the same player.

        Enforces 4 strict guards on every merge candidate:
          (a) Temporal co-occurrence: overlap_frames <= max(2, int(0.03 * min(len_a, len_b)))
          (b) 3-zone LAB kit purity + anti-chaining member guard: both clusters must
              have kit_sigs, prototype not hard_mismatch & kit_dist <= 0.30, AND no
              member pair has hard_mismatch & p75 member kit_dist <= 0.34
          (c) Prototype appearance distance: d_proto <= max(distance_threshold * 1.15, 0.30)
          (d) Within-scene kinematic guard: no within-scene 0 < dt <= 2.0s teleportation
        """
        if len(initial_groups) <= 1:
            return [list(g) for g in initial_groups]

        max_merge_dist = max(self.distance_threshold * 1.15, 0.30)
        track_frames_by_idx: list[set[int]] = [
            {int(p.frame_idx) for p in tracks.person_tracks[tid]} for tid in valid_tids
        ]
        track_weights: list[float] = [
            float(max(1, len(tracks.person_tracks[tid]))) for tid in valid_tids
        ]

        def _build_proto(cid: int, members: list[int]) -> _ClusterProto:
            frames: set[int] = set()
            w_color = np.zeros(color_mat.shape[1], dtype=np.float64)
            w_deep: Optional[np.ndarray] = None
            k_list: list[np.ndarray] = []

            for m in members:
                frames.update(track_frames_by_idx[m])
                w = track_weights[m]
                w_color += w * color_mat[m]
                dvec = deep_by_idx.get(m)
                if dvec is not None:
                    if w_deep is None:
                        w_deep = np.zeros_like(dvec, dtype=np.float64)
                    w_deep += w * dvec
                ks = kit_sigs[m]
                if ks is not None:
                    k_list.append(ks)

            c_norm = float(np.linalg.norm(w_color))
            color_feat = (w_color / c_norm) if c_norm > 1e-8 else w_color

            deep_feat: Optional[np.ndarray] = None
            if w_deep is not None:
                d_norm = float(np.linalg.norm(w_deep))
                if d_norm > 1e-8:
                    deep_feat = w_deep / d_norm

            kit_sig = (
                np.median(np.stack(k_list, axis=0), axis=0).astype(np.float64)
                if k_list
                else None
            )
            return _ClusterProto(
                cid=cid,
                member_idxs=list(members),
                frames=frames,
                total_frames=len(frames),
                color_feat=color_feat,
                deep_feat=deep_feat,
                kit_sig=kit_sig,
            )

        def _pair_dist(ca: _ClusterProto, cb: _ClusterProto) -> Optional[float]:
            # (a) Temporal co-occurrence guard
            overlap = len(ca.frames & cb.frames)
            allowed_ov = max(2, int(0.03 * min(ca.total_frames, cb.total_frames)))
            if overlap > allowed_ov:
                return None

            # (b) 3-zone LAB kit purity + anti-chaining member-level guard
            if ca.kit_sig is None or cb.kit_sig is None:
                return None
            kd, hard_mismatch = _compute_kit_distance(ca.kit_sig, cb.kit_sig)
            if hard_mismatch or kd > 0.30:
                return None
            kit_dist = kd

            kit_a = [m for m in ca.member_idxs if kit_sigs[m] is not None]
            kit_b = [m for m in cb.member_idxs if kit_sigs[m] is not None]
            if kit_a and kit_b:
                sub_idx = np.ix_(kit_a, kit_b)
                if bool(np.any(kit_hard_mat[sub_idx])):
                    return None
                if float(np.percentile(kit_dist_mat[sub_idx], 75)) > 0.34:
                    return None

            # (c) Prototype appearance distance
            cos_c = float(np.clip(np.dot(ca.color_feat, cb.color_feat), -1.0, 1.0))
            d_color = float(np.clip(1.0 - cos_c, 0.0, 2.0))
            if ca.deep_feat is not None and cb.deep_feat is not None:
                cos_d = float(np.clip(np.dot(ca.deep_feat, cb.deep_feat), -1.0, 1.0))
                d_deep = (
                    0.5 * (1.0 - cos_d)
                    if deep_is_centered
                    else float(np.clip(1.0 - cos_d, 0.0, 2.0))
                )
                w_d = self.deep_weight
                d_app = (1.0 - w_d) * d_color + w_d * d_deep
            else:
                d_app = d_color

            d_proto = max(d_app, 0.55 * d_app + 0.45 * kit_dist)
            if d_proto > max_merge_dist:
                return None

            # (d) Within-scene kinematic teleportation guard
            if self.enable_kinematic_gate:
                for mi in ca.member_idxs:
                    ki = kinematics[mi]
                    for mj in cb.member_idxs:
                        kj = kinematics[mj]
                        if ki.t_end < kj.t_start:
                            a, b = ki, kj
                        elif kj.t_end < ki.t_start:
                            a, b = kj, ki
                        else:
                            continue
                        dt = b.t_start - a.t_end
                        if 0.0 < dt <= 2.0:
                            if cut_times and _has_cut_between(cut_times, a.t_end, b.t_start, pad_sec=0.15):
                                continue
                            dist_m = float(np.linalg.norm(b.p_start - a.p_end))
                            if dist_m > self.max_human_speed_mps * dt + self.pos_slack_m:
                                return None

            return float(d_proto)

        protos: dict[int, _ClusterProto] = {
            cid: _build_proto(cid, g) for cid, g in enumerate(initial_groups)
        }
        next_cid = len(protos)

        # Cache valid merge distances; update only edges touching a newly merged cluster.
        edge_dist: dict[tuple[int, int], float] = {}
        active_cids = sorted(protos.keys())
        for i in range(len(active_cids)):
            ca_id = active_cids[i]
            for j in range(i + 1, len(active_cids)):
                cb_id = active_cids[j]
                d_val = _pair_dist(protos[ca_id], protos[cb_id])
                if d_val is not None:
                    edge_dist[(ca_id, cb_id)] = d_val

        while edge_dist:
            best_pair, best_d = min(edge_dist.items(), key=lambda kv: (kv[1], kv[0]))
            if best_d > max_merge_dist:
                break
            ca_id, cb_id = best_pair
            if ca_id not in protos or cb_id not in protos:
                edge_dist.pop(best_pair, None)
                continue

            merged_members = protos[ca_id].member_idxs + protos[cb_id].member_idxs
            del protos[ca_id]
            del protos[cb_id]

            # Remove stale edges involving ca_id or cb_id.
            stale_keys = [
                k for k in edge_dist if k[0] in (ca_id, cb_id) or k[1] in (ca_id, cb_id)
            ]
            for k in stale_keys:
                del edge_dist[k]

            new_id = next_cid
            next_cid += 1
            new_proto = _build_proto(new_id, merged_members)
            for other_id, other_proto in protos.items():
                d_val = _pair_dist(new_proto, other_proto)
                if d_val is not None:
                    key = (other_id, new_id) if other_id < new_id else (new_id, other_id)
                    edge_dist[key] = d_val
            protos[new_id] = new_proto

        return [p.member_idxs for p in protos.values()]

    def cluster(
        self,
        tracks: RawVideoTracks,
        avatars_dir: Optional[Union[str, Path]] = None,
        calibration: Optional[CourtCalibration] = None,
    ) -> tuple[list[PlayerInfo], dict[int, str]]:
        """Cluster raw person tracklets into unified PlayerInfo identities.

        Returns:
            (players, track_to_player) where track_to_player maps raw track_id -> player_id.
        """
        valid_tids: list[int] = []
        for tid, pts in sorted(tracks.person_tracks.items()):
            if len(pts) < self.min_track_frames:
                continue
            if self.filter_off_court:
                in_court_ratio = sum(1 for p in pts if p.in_court) / float(len(pts))
                if in_court_ratio < self.min_in_court_ratio:
                    continue
            valid_tids.append(tid)

        if not valid_tids:
            return [], {}

        deep_embs = self._extract_deep_embeddings(valid_tids, tracks.track_crops)

        color_list: list[np.ndarray] = [
            self.extract_track_feature(
                tracks.track_crops.get(tid, []),
                tracks.person_tracks.get(tid, []),
            )
            for tid in valid_tids
        ]
        color_mat = np.stack(color_list, axis=0)
        color_sim = np.clip(color_mat @ color_mat.T, -1.0, 1.0).astype(np.float64)
        dist_mat = np.clip(1.0 - color_sim, 0.0, 2.0).astype(np.float64)

        # Blend optional deep ResNet18 embeddings (video-mean-centered when >= 4 tracklets
        # so ImageNet human-cone compression does not collapse distinct players together).
        deep_by_idx: dict[int, np.ndarray] = {}
        deep_is_centered = False
        if deep_embs:
            deep_indices = [idx for idx, tid in enumerate(valid_tids) if tid in deep_embs]
            if len(deep_indices) >= 2:
                deep_mat = np.stack(
                    [
                        _l2_normalize(np.asarray(deep_embs[valid_tids[idx]], dtype=np.float32))
                        for idx in deep_indices
                    ],
                    axis=0,
                ).astype(np.float64)
                if len(deep_indices) >= 4:
                    centered = deep_mat - np.mean(deep_mat, axis=0, keepdims=True)
                    norms = np.linalg.norm(centered, axis=1, keepdims=True)
                    deep_c = np.where(norms > 1e-8, centered / np.maximum(norms, 1e-8), deep_mat)
                    deep_sim = np.clip(deep_c @ deep_c.T, -1.0, 1.0)
                    deep_dist = 0.5 * (1.0 - deep_sim)
                    deep_is_centered = True
                    for pos_i, orig_idx in enumerate(deep_indices):
                        deep_by_idx[orig_idx] = deep_c[pos_i]
                else:
                    deep_sim = np.clip(deep_mat @ deep_mat.T, -1.0, 1.0)
                    deep_dist = np.clip(1.0 - deep_sim, 0.0, 2.0)
                    for pos_i, orig_idx in enumerate(deep_indices):
                        deep_by_idx[orig_idx] = deep_mat[pos_i]
                w_d = self.deep_weight
                w_c = 1.0 - w_d
                sub = np.ix_(deep_indices, deep_indices)
                dist_mat[sub] = w_c * dist_mat[sub] + w_d * deep_dist

        # Raw-BGR inner jersey+shorts LAB purity gate (prevents cross-kit contamination).
        kit_sigs = [
            _extract_jersey_shorts_lab(tracks.track_crops.get(tid, []))
            for tid in valid_tids
        ]
        n = len(valid_tids)
        kit_dist_mat = np.zeros((n, n), dtype=np.float64)
        kit_hard_mat = np.zeros((n, n), dtype=bool)
        for i in range(n):
            sig_i = kit_sigs[i]
            if sig_i is None:
                continue
            for j in range(i + 1, n):
                sig_j = kit_sigs[j]
                if sig_j is None:
                    continue
                kit_dist, hard_mismatch = _compute_kit_distance(sig_i, sig_j)
                kit_dist_mat[i, j] = kit_dist
                kit_dist_mat[j, i] = kit_dist
                kit_hard_mat[i, j] = hard_mismatch
                kit_hard_mat[j, i] = hard_mismatch
                d_cur = float(dist_mat[i, j])
                d_new = max(d_cur, 0.55 * d_cur + 0.45 * kit_dist)
                if hard_mismatch:
                    d_new = max(d_new, 0.65)
                dist_mat[i, j] = d_new
                dist_mat[j, i] = d_new

        np.fill_diagonal(dist_mat, 0.0)

        # Enforce hard cannot-link constraint on temporally overlapping tracklets.
        for i in range(n):
            pts_i = tracks.person_tracks[valid_tids[i]]
            for j in range(i + 1, n):
                pts_j = tracks.person_tracks[valid_tids[j]]
                if tracks_overlap_in_time(
                    pts_i,
                    pts_j,
                    min_overlap_frames=self.min_overlap_frames,
                    time_tol_sec=self.overlap_time_tol_sec,
                ):
                    dist_mat[i, j] = CANNOT_LINK_DISTANCE
                    dist_mat[j, i] = CANNOT_LINK_DISTANCE

        cut_times = _detect_track_turnover_cut_times(tracks) if n >= 2 else []
        kinematics = (
            self._compute_track_kinematics(valid_tids, tracks, calibration)
            if (n >= 2 and (self.enable_kinematic_gate or self.enable_prototype_consolidation))
            else []
        )

        # Apply cut-aware 2D kinematic speed gate and short-occlusion spatial continuity bonus.
        if self.enable_kinematic_gate and n >= 2:
            self._apply_kinematic_constraints(
                dist_mat,
                valid_tids,
                tracks,
                calibration,
                cut_times=cut_times,
                kinematics=kinematics,
            )

        labels = self._run_agglomerative(dist_mat)

        cluster_to_idxs: dict[int, list[int]] = defaultdict(list)
        for idx_i, lbl in enumerate(labels):
            cluster_to_idxs[int(lbl)].append(idx_i)

        grouped_idxs = list(cluster_to_idxs.values())
        if self.enable_prototype_consolidation and len(grouped_idxs) > 1:
            grouped_idxs = self._consolidate_clusters(
                initial_groups=grouped_idxs,
                valid_tids=valid_tids,
                tracks=tracks,
                color_mat=color_mat,
                deep_by_idx=deep_by_idx,
                deep_is_centered=deep_is_centered,
                kit_sigs=kit_sigs,
                kit_dist_mat=kit_dist_mat,
                kit_hard_mat=kit_hard_mat,
                kinematics=kinematics,
                cut_times=cut_times,
            )

        cluster_tids_list = [[valid_tids[m] for m in grp] for grp in grouped_idxs]

        # Deterministic ordering: earliest appearance first, then total frames descending.
        def _cluster_sort_key(tids: list[int]) -> tuple[int, int, int]:
            earliest = min(
                pt.frame_idx for tid in tids for pt in tracks.person_tracks[tid]
            )
            total_frames = sum(len(tracks.person_tracks[tid]) for tid in tids)
            return (earliest, -total_frames, min(tids))

        ordered_clusters = sorted(cluster_tids_list, key=_cluster_sort_key)

        avatar_root = Path(avatars_dir) if avatars_dir is not None else None
        players: list[PlayerInfo] = []
        track_to_player: dict[int, str] = {}

        for idx, tids in enumerate(ordered_clusters):
            pid = f"p{idx + 1}"
            name = f"{self.name_prefix}{idx + 1}"
            color = PLAYER_COLOR_PALETTE[idx % len(PLAYER_COLOR_PALETTE)]

            all_crops: list[np.ndarray] = []
            for tid in tids:
                track_to_player[tid] = pid
                all_crops.extend(tracks.track_crops.get(tid, []))

            avatar_path: Optional[str] = None
            if avatar_root is not None and all_crops:
                best_crop = self._best_avatar_crop(all_crops)
                if best_crop is not None:
                    avatar_path = self._save_png(best_crop, avatar_root / f"{pid}.png")

            players.append(
                PlayerInfo(id=pid, name=name, color=color, avatar_path=avatar_path)
            )

        return players, track_to_player


def jaccard_similarity(roster_a: set[str], roster_b: set[str]) -> float:
    """Compute Jaccard similarity between two active player sets."""
    if not roster_a and not roster_b:
        return 1.0
    union = roster_a | roster_b
    if not union:
        return 1.0
    return float(len(roster_a & roster_b)) / float(len(union))


@dataclass
class _SlidingWindow:
    start: float
    end: float
    roster: set[str]
    n_active_frames: int


class GameSegmenter:
    """Detects game boundaries from player substitutions and rest/dead-ball gaps.

    Computes active on-court rosters in sliding windows and splits games when:
      1. Roster Jaccard similarity drops below `jaccard_threshold` and remains
         sustained for at least `sustain_sec`, OR
      2. A prolonged dead-ball/rest gap (>= `rest_gap_sec`) is followed by a
         lineup change.
    """

    def __init__(
        self,
        window_sec: float = 12.0,
        step_sec: float = 2.0,
        min_game_sec: float = 20.0,
        jaccard_threshold: float = 0.75,
        sustain_sec: float = 6.0,
        rest_gap_sec: float = 15.0,
        min_presence_ratio: float = 0.25,
    ) -> None:
        self.window_sec = float(window_sec)
        self.step_sec = float(step_sec)
        self.min_game_sec = float(min_game_sec)
        self.jaccard_threshold = float(jaccard_threshold)
        self.sustain_sec = float(sustain_sec)
        self.rest_gap_sec = float(rest_gap_sec)
        self.min_presence_ratio = float(min_presence_ratio)

    def _active_roster_in_range(
        self,
        presence: Sequence[tuple[float, set[str]]],
        start_t: float,
        end_t: float,
    ) -> tuple[set[str], int]:
        counts: Counter[str] = Counter()
        n_active = 0
        for t, pids in presence:
            if t < start_t:
                continue
            if t > end_t:
                break
            if not pids:
                continue
            n_active += 1
            for pid in pids:
                counts[pid] += 1

        if n_active == 0:
            return set(), 0

        min_count = max(1, int(math.ceil(n_active * self.min_presence_ratio)))
        roster = {pid for pid, cnt in counts.items() if cnt >= min_count}
        if not roster:
            roster = set(counts.keys())
        return roster, n_active

    def _refine_split_time(
        self,
        presence: Sequence[tuple[float, set[str]]],
        old_roster: set[str],
        new_roster: set[str],
        search_start: float,
        search_end: float,
        fallback_t: float,
    ) -> float:
        """Pinpoint substitution transition time using departing/entering players."""
        departed = old_roster - new_roster
        entered = new_roster - old_roster

        last_depart: Optional[float] = None
        first_enter: Optional[float] = None

        for t, pids in presence:
            if t < search_start:
                continue
            if t > search_end:
                break
            if departed and (pids & departed):
                last_depart = t
            if entered and first_enter is None and (pids & entered):
                first_enter = t

        if last_depart is not None and first_enter is not None:
            return float(0.5 * (last_depart + first_enter))
        if first_enter is not None:
            return float(first_enter)
        if last_depart is not None:
            return float(last_depart)
        return float(fallback_t)

    def segment_from_presence(
        self,
        presence_by_time: Union[
            Sequence[tuple[float, Iterable[str]]],
            dict[float, Iterable[str]],
        ],
        duration_sec: Optional[float] = None,
    ) -> list[GameSegment]:
        """Segment video into contiguous GameSegments from timestamped player sets."""
        if isinstance(presence_by_time, dict):
            raw_items = presence_by_time.items()
        else:
            raw_items = presence_by_time

        merged_by_t: dict[float, set[str]] = defaultdict(set)
        for t_val, pids in raw_items:
            t_f = round(float(t_val), 4)
            if t_f < 0.0:
                continue
            merged_by_t[t_f].update(str(p) for p in pids)

        presence: list[tuple[float, set[str]]] = [
            (t, pids) for t, pids in sorted(merged_by_t.items())
        ]

        max_t = presence[-1][0] if presence else 0.0
        total_dur = float(duration_sec) if (duration_sec is not None and duration_sec > 0) else max_t
        if total_dur < max_t:
            total_dur = max_t

        active_points = [(t, pids) for t, pids in presence if pids]
        if not active_points:
            return [
                GameSegment(
                    game_id="game_1",
                    index=1,
                    start_sec=0.0,
                    end_sec=total_dur,
                    roster=[],
                )
            ]

        win = min(self.window_sec, max(1.0, total_dur))
        step = max(0.25, min(self.step_sec, win * 0.5))

        # 1. Detect rest / dead-ball gaps followed by a lineup change.
        rest_boundaries: list[float] = []
        for idx in range(len(active_points) - 1):
            t_prev = active_points[idx][0]
            t_next = active_points[idx + 1][0]
            if (t_next - t_prev) >= self.rest_gap_sec:
                before_r, _ = self._active_roster_in_range(
                    presence, max(0.0, t_prev - win), t_prev
                )
                after_r, _ = self._active_roster_in_range(
                    presence, t_next, min(total_dur, t_next + win)
                )
                if before_r and after_r and before_r != after_r:
                    rest_boundaries.append(0.5 * (t_prev + t_next))

        # 2. Build sliding windows and detect sustained Jaccard similarity drops.
        windows: list[_SlidingWindow] = []
        t_cur = 0.0
        while t_cur < total_dur - 1e-6:
            w_end = min(total_dur, t_cur + win)
            roster, n_act = self._active_roster_in_range(presence, t_cur, w_end)
            if n_act > 0 and roster:
                windows.append(_SlidingWindow(t_cur, w_end, roster, n_act))
            if w_end >= total_dur - 1e-6:
                break
            t_cur += step

        if not windows:
            all_players = sorted(
                {p for _, pids in active_points for p in pids},
                key=_natural_player_sort_key,
            )
            return [
                GameSegment(
                    game_id="game_1",
                    index=1,
                    start_sec=0.0,
                    end_sec=total_dur,
                    roster=all_players,
                )
            ]

        required_steps = max(1, int(math.ceil(self.sustain_sec / step)))
        sub_boundaries: list[float] = []

        baseline_roster = set(windows[0].roster)
        last_stable_idx = 0
        current_seg_start = 0.0
        cand_start_idx: Optional[int] = None
        cand_rosters: list[set[str]] = []

        for idx in range(1, len(windows)):
            w = windows[idx]

            # If we crossed an accepted rest-gap boundary, reset baseline to the post-gap roster.
            crossed_rest = [
                rb for rb in rest_boundaries if current_seg_start < rb <= w.start
            ]
            if crossed_rest:
                rb = crossed_rest[0]
                if (rb - current_seg_start) >= self.min_game_sec and (
                    total_dur - rb
                ) >= self.min_game_sec:
                    sub_boundaries.append(rb)
                    current_seg_start = rb
                    baseline_roster = set(w.roster)
                    last_stable_idx = idx
                    cand_start_idx = None
                    cand_rosters = []
                    continue

            sim = jaccard_similarity(baseline_roster, w.roster)
            if sim < self.jaccard_threshold:
                if cand_start_idx is None:
                    cand_start_idx = idx
                    cand_rosters = [w.roster]
                else:
                    cand_rosters.append(w.roster)

                if len(cand_rosters) >= required_steps:
                    # Aggregate consensus roster across sustained candidate windows.
                    vote: Counter[str] = Counter()
                    for cr in cand_rosters:
                        for pid in cr:
                            vote[pid] += 1
                    min_votes = max(1, int(math.ceil(len(cand_rosters) * 0.5)))
                    new_roster = {pid for pid, c in vote.items() if c >= min_votes}
                    if not new_roster:
                        new_roster = set(w.roster)

                    search_lo = windows[last_stable_idx].start
                    search_hi = windows[cand_start_idx].end
                    fallback_t = windows[cand_start_idx].start
                    split_t = self._refine_split_time(
                        presence,
                        baseline_roster,
                        new_roster,
                        search_lo,
                        search_hi,
                        fallback_t,
                    )

                    if (split_t - current_seg_start) >= self.min_game_sec and (
                        total_dur - split_t
                    ) >= self.min_game_sec:
                        sub_boundaries.append(split_t)
                        current_seg_start = split_t
                        baseline_roster = new_roster
                        last_stable_idx = idx
                        cand_start_idx = None
                        cand_rosters = []
            else:
                last_stable_idx = idx
                cand_start_idx = None
                cand_rosters = []

        # Merge any remaining valid rest-gap boundaries not already covered.
        all_candidates = sorted(set(sub_boundaries + rest_boundaries))
        accepted: list[float] = []
        prev_cut = 0.0
        for cut in all_candidates:
            if (cut - prev_cut) >= self.min_game_sec and (total_dur - cut) >= self.min_game_sec:
                accepted.append(round(float(cut), 3))
                prev_cut = cut

        bounds = [0.0] + accepted + [round(float(total_dur), 3)]
        segments: list[GameSegment] = []
        for idx in range(len(bounds) - 1):
            s_start = bounds[idx]
            s_end = bounds[idx + 1]
            roster_set, _ = self._active_roster_in_range(presence, s_start, s_end)
            if not roster_set:
                roster_set = {
                    p
                    for t, pids in active_points
                    if s_start <= t <= s_end
                    for p in pids
                }
            roster_sorted = sorted(roster_set, key=_natural_player_sort_key)
            segments.append(
                GameSegment(
                    game_id=f"game_{idx + 1}",
                    index=idx + 1,
                    start_sec=float(s_start),
                    end_sec=float(s_end),
                    roster=roster_sorted,
                )
            )

        return segments

    def segment(
        self,
        tracks: RawVideoTracks,
        track_to_player: dict[int, str],
        duration_sec: Optional[float] = None,
    ) -> list[GameSegment]:
        """Segment a video into GameSegments from RawVideoTracks and Re-ID mapping."""
        presence_by_t: dict[float, set[str]] = defaultdict(set)
        for tid, pts in tracks.person_tracks.items():
            pid = track_to_player.get(tid)
            if pid is None:
                continue
            for pt in pts:
                if pt.in_court:
                    presence_by_t[round(float(pt.t), 4)].add(pid)

        dur = duration_sec if duration_sec is not None else tracks.duration_sec
        return self.segment_from_presence(presence_by_t, duration_sec=dur)
