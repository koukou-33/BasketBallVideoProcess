"""GPU detection, multi-object tracking, small-ball recovery, and net optical flow.

Designed for fixed half-court cameras targeting NVIDIA RTX 3060 Laptop (6GB VRAM)
with FP16 CUDA inference and clean CPU fallback for unit tests.
"""

from __future__ import annotations

import gc
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from .ball_detector import BallDetectorConfig, MultiStageBallDetector
from .schema import CourtCalibration

logger = logging.getLogger(__name__)

COCO_PERSON_CLASS = 0
COCO_SPORTS_BALL_CLASS = 32


@dataclass
class RawBallDet:
    """Single-frame ball detection (observed or short-gap interpolated)."""

    frame_idx: int
    t: float
    bbox: list[float]
    conf: float
    interpolated: bool = False

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


@dataclass
class RawPersonTrack:
    """Single-frame tracked person observation."""

    track_id: int
    frame_idx: int
    t: float
    bbox: list[float]
    conf: float
    foot_px: tuple[float, float]
    in_court: bool


@dataclass
class RawVideoTracks:
    """Raw output of Stage 1 (detection, tracking, net flow, dynamic rim, and Re-ID crops)."""

    fps: float
    width: int
    height: int
    duration_sec: float
    sampled_fps: float
    ball_dets: dict[int, RawBallDet] = field(default_factory=dict)
    person_tracks: dict[int, list[RawPersonTrack]] = field(default_factory=dict)
    net_flow_scores: dict[int, float] = field(default_factory=dict)
    track_crops: dict[int, list[np.ndarray]] = field(default_factory=dict)
    rim_bboxes: dict[int, list[float]] = field(default_factory=dict)


def compute_bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def is_point_in_court(
    foot_px: tuple[float, float],
    court_polygon_px: Sequence[Sequence[float]],
    margin_px: float = 0.0,
) -> bool:
    """Return True if a player's foot point lies inside the calibrated court polygon."""
    if not court_polygon_px or len(court_polygon_px) < 3:
        return True
    poly = np.asarray(court_polygon_px, dtype=np.float32).reshape((-1, 1, 2))
    dist = cv2.pointPolygonTest(poly, (float(foot_px[0]), float(foot_px[1])), True)
    return bool(dist >= -float(margin_px))


def is_ball_near_rim(
    ball_bbox: Sequence[float],
    rim_bbox: Sequence[float],
    backboard_bbox: Optional[Sequence[float]] = None,
    expand_ratio: float = 2.5,
    min_margin_px: float = 90.0,
) -> bool:
    """Check whether the ball center is inside an expanded rim/backboard zone."""
    if not rim_bbox or len(rim_bbox) < 4:
        return False

    bx = 0.5 * (float(ball_bbox[0]) + float(ball_bbox[2]))
    by = 0.5 * (float(ball_bbox[1]) + float(ball_bbox[3]))

    rx1, ry1, rx2, ry2 = (float(v) for v in rim_bbox[:4])
    if backboard_bbox and len(backboard_bbox) >= 4:
        bbx1, bby1, bbx2, bby2 = (float(v) for v in backboard_bbox[:4])
        zx1 = min(rx1, bbx1)
        zy1 = min(ry1, bby1)
        zx2 = max(rx2, bbx2)
        zy2 = max(ry2, bby2)
    else:
        zx1, zy1, zx2, zy2 = rx1, ry1, rx2, ry2

    rw = max(1.0, rx2 - rx1)
    rh = max(1.0, ry2 - ry1)
    margin_x = max(min_margin_px, rw * expand_ratio)
    margin_y = max(min_margin_px, max(rw, rh) * expand_ratio)

    return (zx1 - margin_x) <= bx <= (zx2 + margin_x) and (zy1 - margin_y) <= by <= (
        zy2 + margin_y
    )


def compute_net_flow_energy(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    rim_bbox: Sequence[float],
    noise_floor: float = 0.35,
) -> float:
    """Compute dense optical flow energy inside the lower rim/net region.

    Used to help distinguish made shots (net swish disturbance below the rim)
    from airballs or shots passing behind the backboard.
    """
    if prev_gray is None or curr_gray is None or not rim_bbox or len(rim_bbox) < 4:
        return 0.0
    if prev_gray.shape != curr_gray.shape or prev_gray.ndim < 2:
        return 0.0

    h, w = prev_gray.shape[:2]
    rx1, ry1, rx2, ry2 = (float(v) for v in rim_bbox[:4])
    rw = max(4.0, rx2 - rx1)
    rh = max(4.0, ry2 - ry1)

    # Net region sits immediately at and below the rim.
    nx1 = max(0, int(math.floor(rx1 - 0.15 * rw)))
    nx2 = min(w, int(math.ceil(rx2 + 0.15 * rw)))
    ny1 = max(0, int(math.floor(ry1)))
    ny2 = min(h, int(math.ceil(ry2 + max(1.6 * rw, 2.5 * rh))))

    if (nx2 - nx1) < 4 or (ny2 - ny1) < 4:
        return 0.0

    roi_prev = prev_gray[ny1:ny2, nx1:nx2]
    roi_curr = curr_gray[ny1:ny2, nx1:nx2]

    flow = cv2.calcOpticalFlowFarneback(
        roi_prev,
        roi_curr,
        None,
        pyr_scale=0.5,
        levels=2,
        winsize=9,
        iterations=2,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    mag = np.hypot(flow[..., 0], flow[..., 1])
    active_mag = np.maximum(mag - float(noise_floor), 0.0)
    return float(np.mean(active_mag))


class RimDriftTracker:
    """Multi-scale template-matching backboard/rim tracker with temporal consensus.

    Precomputes grayscale templates across multiple zoom scales around frame 0's
    backboard (falling back to a padded rim box if backboard is absent/small)
    and searches within `+-search_margin_px` around the initial backboard via
    `cv2.TM_CCOEFF_NORMED`.

    Acceptance rule:
      - High-confidence single frame (`corr >= min_corr`, default 0.62): snaps
        immediately on large shifts (`>= 10px`) or zoom changes (`>= 0.08`) when
        `corr >= snap_min_corr` (0.68), otherwise applies smooth EMA update.
      - Temporal consensus (`consensus_min_corr <= corr < min_corr`, default
        0.45..0.62, e.g. dusk lighting behind transparent acrylic glass): snaps
        once 2 consecutive update checks agree within `<= 8px` and `<= 0.10` scale.
      - Transient 1-frame occlusions hold `cur_rim_bbox` steady.
    """

    def __init__(
        self,
        init_rim_bbox: Sequence[float],
        init_backboard_bbox: Optional[Sequence[float]] = None,
        search_margin_px: int = 160,
        min_corr: float = 0.62,
        consensus_min_corr: float = 0.45,
        consensus_pos_tol_px: float = 8.0,
        consensus_scale_tol: float = 0.10,
        snap_shift_px: float = 10.0,
        snap_scale_diff: float = 0.08,
        snap_min_corr: float = 0.68,
        smooth_alpha: float = 0.35,
        scales: Sequence[float] = (0.82, 0.88, 0.94, 1.00, 1.07, 1.15, 1.24),
    ) -> None:
        self.init_rim_bbox: list[float] = (
            [float(v) for v in init_rim_bbox[:4]] if (init_rim_bbox and len(init_rim_bbox) >= 4) else []
        )
        self.init_backboard_bbox: list[float] = (
            [float(v) for v in init_backboard_bbox[:4]]
            if (init_backboard_bbox and len(init_backboard_bbox) >= 4)
            else []
        )
        self.search_margin_px = int(max(8, search_margin_px))
        self.min_corr = float(min_corr)
        self.consensus_min_corr = float(consensus_min_corr)
        self.consensus_pos_tol_px = float(consensus_pos_tol_px)
        self.consensus_scale_tol = float(consensus_scale_tol)
        self.snap_shift_px = float(snap_shift_px)
        self.snap_scale_diff = float(snap_scale_diff)
        self.snap_min_corr = float(snap_min_corr)
        self.smooth_alpha = float(np.clip(smooth_alpha, 0.05, 1.0))
        self.scales: tuple[float, ...] = tuple(float(s) for s in scales if float(s) > 0.2) or (1.0,)

        self.cur_rim_bbox: list[float] = list(self.init_rim_bbox)
        self.cur_scale: float = 1.0
        self._template: Optional[np.ndarray] = None
        self._scaled_templates: list[tuple[float, np.ndarray]] = []
        self._tpl_origin: tuple[int, int] = (0, 0)
        self._base_tpl_size: tuple[int, int] = (0, 0)  # (tw, th)
        self._rim_offset: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._pending_consensus: Optional[tuple[list[float], float]] = None
        self.last_corr: float = 0.0

    def _choose_template_box(self, frame_w: int, frame_h: int) -> Optional[tuple[int, int, int, int]]:
        if not self.init_rim_bbox:
            return None
        use_bb = False
        if len(self.init_backboard_bbox) >= 4:
            bbw = self.init_backboard_bbox[2] - self.init_backboard_bbox[0]
            bbh = self.init_backboard_bbox[3] - self.init_backboard_bbox[1]
            if bbw >= 24.0 and bbh >= 18.0:
                use_bb = True

        if use_bb:
            tx1, ty1, tx2, ty2 = self.init_backboard_bbox
        else:
            rx1, ry1, rx2, ry2 = self.init_rim_bbox
            rw = max(16.0, rx2 - rx1)
            tx1 = rx1 - rw
            ty1 = ry1 - 1.5 * rw
            tx2 = rx2 + rw
            ty2 = ry2 + 0.5 * rw

        ix1 = max(0, min(frame_w - 2, int(math.floor(tx1))))
        iy1 = max(0, min(frame_h - 2, int(math.floor(ty1))))
        ix2 = max(ix1 + 1, min(frame_w, int(math.ceil(tx2))))
        iy2 = max(iy1 + 1, min(frame_h, int(math.ceil(ty2))))
        if (ix2 - ix1) < 12 or (iy2 - iy1) < 12:
            return None
        return (ix1, iy1, ix2, iy2)

    def _initialize(self, frame_gray: np.ndarray) -> None:
        fh, fw = frame_gray.shape[:2]
        tbox = self._choose_template_box(fw, fh)
        if tbox is None:
            return
        tx1, ty1, tx2, ty2 = tbox
        tpl = frame_gray[ty1:ty2, tx1:tx2].copy()
        if tpl.size == 0 or float(np.std(tpl)) < 1e-3:
            return
        self._template = tpl
        self._tpl_origin = (tx1, ty1)
        th, tw = tpl.shape[:2]
        self._base_tpl_size = (tw, th)

        scaled: list[tuple[float, np.ndarray]] = []
        for s in self.scales:
            if abs(s - 1.0) < 1e-6:
                scaled.append((1.0, tpl))
            else:
                sw = max(8, int(round(tw * s)))
                sh = max(8, int(round(th * s)))
                interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
                scaled.append((s, cv2.resize(tpl, (sw, sh), interpolation=interp)))
        self._scaled_templates = scaled

        rx1, ry1, rx2, ry2 = self.init_rim_bbox
        self._rim_offset = [rx1 - tx1, ry1 - ty1, rx2 - tx1, ry2 - ty1]

    def current_backboard_bbox(self) -> list[float]:
        """Return initial backboard bbox shifted and scaled to match current rim drift."""
        if not self.init_backboard_bbox or not self.init_rim_bbox or not self.cur_rim_bbox:
            return list(self.init_backboard_bbox)
        bx1, by1, bx2, by2 = self.init_backboard_bbox
        rx1, ry1, rx2, ry2 = self.init_rim_bbox
        crx1, cry1, crx2, cry2 = self.cur_rim_bbox
        rcx = 0.5 * (rx1 + rx2)
        rcy = 0.5 * (ry1 + ry2)
        crcx = 0.5 * (crx1 + crx2)
        crcy = 0.5 * (cry1 + cry2)
        s = self.cur_scale
        return [
            crcx + (bx1 - rcx) * s,
            crcy + (by1 - rcy) * s,
            crcx + (bx2 - rcx) * s,
            crcy + (by2 - rcy) * s,
        ]

    def update(self, frame_gray: np.ndarray, force: bool = False) -> list[float]:
        """Update and return the tracked rim_bbox [x1, y1, x2, y2] for this frame."""
        if not self.init_rim_bbox or frame_gray is None or frame_gray.size == 0:
            return list(self.cur_rim_bbox)
        if frame_gray.ndim == 3:
            frame_gray = cv2.cvtColor(frame_gray, cv2.COLOR_BGR2GRAY)

        if self._template is None:
            self._initialize(frame_gray)
            return list(self.cur_rim_bbox)

        fh, fw = frame_gray.shape[:2]
        tw, th = self._base_tpl_size
        ox, oy = self._tpl_origin
        max_s = max(self.scales) if self.scales else 1.0

        sx1 = max(0, int(math.floor(ox - self.search_margin_px)))
        sy1 = max(0, int(math.floor(oy - self.search_margin_px)))
        sx2 = min(fw, int(math.ceil(ox + tw * max_s + self.search_margin_px)))
        sy2 = min(fh, int(math.ceil(oy + th * max_s + self.search_margin_px)))
        if (sx2 - sx1) < 8 or (sy2 - sy1) < 8:
            return list(self.cur_rim_bbox)

        roi = frame_gray[sy1:sy2, sx1:sx2]
        if float(np.std(roi)) < 1e-3:
            self.last_corr = 0.0
            self._pending_consensus = None
            return list(self.cur_rim_bbox)

        best_corr = -1.0
        best_scale = 1.0
        best_loc: Optional[tuple[int, int]] = None
        roi_h, roi_w = roi.shape[:2]

        for s, tpl_s in self._scaled_templates:
            t_h, t_w = tpl_s.shape[:2]
            if roi_h < t_h or roi_w < t_w:
                continue
            res = cv2.matchTemplate(roi, tpl_s, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if math.isfinite(mv) and mv > best_corr:
                best_corr = float(mv)
                best_scale = float(s)
                best_loc = (int(ml[0]), int(ml[1]))

        if best_loc is None or best_corr < 0.0:
            self.last_corr = 0.0
            self._pending_consensus = None
            return list(self.cur_rim_bbox)

        self.last_corr = best_corr
        bx = float(sx1 + best_loc[0])
        by = float(sy1 + best_loc[1])
        off = self._rim_offset
        cand_rim = [
            bx + off[0] * best_scale,
            by + off[1] * best_scale,
            bx + off[2] * best_scale,
            by + off[3] * best_scale,
        ]

        # Path A: High-confidence single-frame match
        if best_corr >= self.min_corr:
            self._pending_consensus = None
            shift = math.hypot(
                cand_rim[0] - self.cur_rim_bbox[0],
                cand_rim[1] - self.cur_rim_bbox[1],
            )
            scale_diff = abs(best_scale - self.cur_scale)
            if force or (
                (shift >= self.snap_shift_px or scale_diff >= self.snap_scale_diff)
                and best_corr >= self.snap_min_corr
            ):
                self.cur_rim_bbox = cand_rim
                self.cur_scale = best_scale
            else:
                a = self.smooth_alpha
                self.cur_rim_bbox = [
                    a * c + (1.0 - a) * o for o, c in zip(self.cur_rim_bbox, cand_rim)
                ]
                self.cur_scale = a * best_scale + (1.0 - a) * self.cur_scale
            return list(self.cur_rim_bbox)

        # Path B: 2-frame temporal consensus for low-contrast lighting / transparent acrylic glass
        if best_corr >= self.consensus_min_corr:
            if self._pending_consensus is not None:
                prev_rim, prev_scale = self._pending_consensus
                prev_cx = 0.5 * (prev_rim[0] + prev_rim[2])
                prev_cy = 0.5 * (prev_rim[1] + prev_rim[3])
                cand_cx = 0.5 * (cand_rim[0] + cand_rim[2])
                cand_cy = 0.5 * (cand_rim[1] + cand_rim[3])
                pos_diff = math.hypot(cand_cx - prev_cx, cand_cy - prev_cy)
                if (
                    pos_diff <= self.consensus_pos_tol_px
                    and abs(best_scale - prev_scale) <= self.consensus_scale_tol
                ):
                    self.cur_rim_bbox = cand_rim
                    self.cur_scale = best_scale
                    self._pending_consensus = None
                    return list(self.cur_rim_bbox)
            self._pending_consensus = (cand_rim, best_scale)
            return list(self.cur_rim_bbox)

        # Path C: Occluded / poor match -> clear pending consensus and hold steady
        self._pending_consensus = None
        return list(self.cur_rim_bbox)


class BallKalmanTracker:
    """Constant-velocity + gravity-aware 2D Kalman tracker for ball prediction."""

    def __init__(
        self,
        gravity_px_per_frame2: float = 0.45,
        process_noise: float = 6.0,
        measurement_noise: float = 4.0,
    ) -> None:
        self.gravity = float(gravity_px_per_frame2)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self._state: Optional[np.ndarray] = None  # [x, y, vx, vy]
        self._cov: Optional[np.ndarray] = None
        self._last_frame: Optional[int] = None

    def reset(self) -> None:
        self._state = None
        self._cov = None
        self._last_frame = None

    @property
    def last_frame(self) -> Optional[int]:
        return self._last_frame

    def can_predict(self, frame_idx: int, max_age: int = 8) -> bool:
        if self._state is None or self._last_frame is None:
            return False
        dt = frame_idx - self._last_frame
        return 0 < dt <= max_age

    def _transition(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        control = np.array(
            [0.0, 0.5 * self.gravity * dt * dt, 0.0, self.gravity * dt],
            dtype=np.float64,
        )
        return F, control

    def predict(self, frame_idx: int) -> Optional[tuple[float, float]]:
        """Predict ball (cx, cy) at frame_idx without mutating filter state."""
        if self._state is None or self._last_frame is None:
            return None
        dt = max(0.0, float(frame_idx - self._last_frame))
        F, control = self._transition(dt)
        pred = F @ self._state + control
        return (float(pred[0]), float(pred[1]))

    def update(self, cx: float, cy: float, frame_idx: int) -> tuple[float, float]:
        """Update filter with an observed ball center (cx, cy) at frame_idx."""
        z = np.array([float(cx), float(cy)], dtype=np.float64)
        if self._state is None or self._last_frame is None or frame_idx <= self._last_frame:
            self._state = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
            self._cov = np.diag([25.0, 25.0, 100.0, 100.0])
            self._last_frame = int(frame_idx)
            return (float(z[0]), float(z[1]))

        dt = float(frame_idx - self._last_frame)
        if dt > 20.0:
            # Re-initialize after long absence to avoid stale velocity spikes.
            self._state = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
            self._cov = np.diag([25.0, 25.0, 100.0, 100.0])
            self._last_frame = int(frame_idx)
            return (float(z[0]), float(z[1]))

        F, control = self._transition(dt)
        Q = np.diag(
            [
                self.process_noise * dt,
                self.process_noise * dt,
                self.process_noise * 2.0 * dt,
                self.process_noise * 2.0 * dt,
            ]
        )
        pred_state = F @ self._state + control
        pred_cov = F @ self._cov @ F.T + Q

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([self.measurement_noise, self.measurement_noise])
        y_res = z - H @ pred_state
        S = H @ pred_cov @ H.T + R
        K = pred_cov @ H.T @ np.linalg.inv(S)

        self._state = pred_state + K @ y_res
        self._cov = (np.eye(4) - K @ H) @ pred_cov
        self._last_frame = int(frame_idx)
        return (float(self._state[0]), float(self._state[1]))


def interpolate_ball_gaps(
    ball_dets: dict[int, RawBallDet],
    fps: float,
    max_gap_frames: int = 8,
    max_accel_px: float = 4.5,
) -> dict[int, RawBallDet]:
    """Fill short missing ball gaps (<= max_gap_frames) using parabolic interpolation.

    Fits local vertical curvature (gravity) from neighboring detections while
    preserving exact endpoint continuity at gap boundaries.
    """
    if len(ball_dets) < 2 or max_gap_frames <= 0:
        return dict(ball_dets)

    fps = float(fps) if fps > 0 else 30.0
    obs_frames = sorted(ball_dets.keys())
    out: dict[int, RawBallDet] = dict(ball_dets)

    def _box_geom(det: RawBallDet) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = det.bbox
        return (
            0.5 * (x1 + x2),
            0.5 * (y1 + y2),
            max(2.0, x2 - x1),
            max(2.0, y2 - y1),
        )

    for idx in range(len(obs_frames) - 1):
        f1 = obs_frames[idx]
        f2 = obs_frames[idx + 1]
        missing = f2 - f1 - 1
        if missing <= 0 or missing > max_gap_frames:
            continue

        d1 = ball_dets[f1]
        d2 = ball_dets[f2]
        cx1, cy1, w1, h1 = _box_geom(d1)
        cx2, cy2, w2, h2 = _box_geom(d2)
        span = float(f2 - f1)

        # Collect nearby anchor frames to estimate vertical parabolic curvature.
        anchor_frames = [f1, f2]
        if idx > 0 and (f1 - obs_frames[idx - 1]) <= (max_gap_frames + 2):
            anchor_frames.insert(0, obs_frames[idx - 1])
        if idx + 2 < len(obs_frames) and (obs_frames[idx + 2] - f2) <= (max_gap_frames + 2):
            anchor_frames.append(obs_frames[idx + 2])

        accel_y = 0.0
        if len(anchor_frames) >= 3:
            dts = np.array([float(f - f1) for f in anchor_frames], dtype=np.float64)
            ys = np.array([_box_geom(ball_dets[f])[1] for f in anchor_frames], dtype=np.float64)
            try:
                coeffs = np.polyfit(dts, ys, 2)
                accel_y = float(np.clip(coeffs[0], -max_accel_px, max_accel_px))
            except np.linalg.LinAlgError:
                accel_y = 0.0

        # Exact endpoint-preserving parabola: y(u) = cy1 + b*u + accel_y*u^2
        # with y(0) = cy1 and y(span) = cy2.
        slope_y = (cy2 - cy1) / span - accel_y * span
        base_conf = min(float(d1.conf), float(d2.conf)) * 0.75

        for f in range(f1 + 1, f2):
            u = float(f - f1)
            alpha = u / span
            cx = cx1 + alpha * (cx2 - cx1)
            cy = cy1 + slope_y * u + accel_y * u * u
            bw = w1 + alpha * (w2 - w1)
            bh = h1 + alpha * (h2 - h1)
            out[f] = RawBallDet(
                frame_idx=f,
                t=f / fps,
                bbox=[cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh],
                conf=base_conf,
                interpolated=True,
            )

    return dict(sorted(out.items()))


class CropCollector:
    """Collects up to N clean, non-occluded person crops per track_id for Re-ID."""

    def __init__(
        self,
        max_crops_per_track: int = 8,
        max_overlap_iou: float = 0.25,
        min_width: int = 16,
        min_height: int = 32,
        min_frame_spacing: int = 5,
    ) -> None:
        self.max_crops_per_track = int(max_crops_per_track)
        self.max_overlap_iou = float(max_overlap_iou)
        self.min_width = int(min_width)
        self.min_height = int(min_height)
        self.min_frame_spacing = int(min_frame_spacing)
        # track_id -> list of (quality_score, frame_idx, crop_bgr)
        self._items: dict[int, list[tuple[float, int, np.ndarray]]] = {}

    @staticmethod
    def _crop_sharpness(crop: np.ndarray) -> float:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def maybe_add(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        tracks_in_frame: Sequence[RawPersonTrack],
    ) -> None:
        """Evaluate all in-court detections in a frame and retain clean crops."""
        if frame_bgr is None or frame_bgr.size == 0 or not tracks_in_frame:
            return
        fh, fw = frame_bgr.shape[:2]

        for i, trk in enumerate(tracks_in_frame):
            if not trk.in_court:
                continue

            # Skip occluded players heavily overlapping another person box.
            occluded = False
            for j, other in enumerate(tracks_in_frame):
                if i == j:
                    continue
                if compute_bbox_iou(trk.bbox, other.bbox) > self.max_overlap_iou:
                    occluded = True
                    break
            if occluded:
                continue

            x1 = max(0, int(math.floor(trk.bbox[0])))
            y1 = max(0, int(math.floor(trk.bbox[1])))
            x2 = min(fw, int(math.ceil(trk.bbox[2])))
            y2 = min(fh, int(math.ceil(trk.bbox[3])))
            cw, ch = x2 - x1, y2 - y1
            if cw < self.min_width or ch < self.min_height:
                continue

            existing = self._items.setdefault(trk.track_id, [])
            if existing and (frame_idx - existing[-1][1]) < self.min_frame_spacing:
                if len(existing) >= self.max_crops_per_track:
                    continue

            crop = frame_bgr[y1:y2, x1:x2].copy()
            sharpness = min(self._crop_sharpness(crop) / 500.0, 2.0)
            area_score = min((cw * ch) / 20000.0, 1.5)
            quality = float(trk.conf) * 2.0 + sharpness + area_score

            if len(existing) < self.max_crops_per_track:
                existing.append((quality, frame_idx, crop))
            else:
                # Replace lowest-quality crop if the new candidate is clearly better.
                min_idx = min(range(len(existing)), key=lambda k: existing[k][0])
                if quality > existing[min_idx][0] * 1.05:
                    existing[min_idx] = (quality, frame_idx, crop)

    def get_crops(self) -> dict[int, list[np.ndarray]]:
        """Return retained crops per track sorted by descending quality."""
        result: dict[int, list[np.ndarray]] = {}
        for tid, items in self._items.items():
            ordered = sorted(items, key=lambda x: x[0], reverse=True)
            result[tid] = [crop for _, _, crop in ordered]
        return result


class HalfCourtDetectorTracker:
    """GPU YOLO11 + BoT-SORT/ByteTrack detector/tracker for fixed half-court video.

    Key design features for RTX 3060 Laptop (6GB VRAM):
    - FP16 CUDA inference when available, with clean CPU fallback.
    - Adaptive temporal sampling (15fps normal, 30fps when ball is near the rim).
    - Static rim/backboard locking from CourtCalibration + dense optical flow
      energy inside the net region to confirm made shots.
    - Small-ball cropped high-res re-detection around Kalman-predicted coordinates
      plus short-gap parabolic interpolation (<= 8 frames).
    - Sideline spectator filtering via calibrated court polygon.
    - Explicit GPU memory release (`del model; torch.cuda.empty_cache()`) on exit.
    """

    def __init__(
        self,
        model_path: str = "yolo11s.pt",
        ball_model_path: Optional[str] = None,
        tracker_config: str = "botsort.yaml",
        device: Optional[str] = None,
        use_fp16: bool = True,
        conf_person: float = 0.30,
        conf_ball: float = 0.08,
        imgsz: int = 1280,
        normal_fps: float = 15.0,
        rim_zone_fps: float = 30.0,
        max_interp_gap: int = 8,
        max_crops_per_track: int = 8,
        crop_redetect_size: int = 320,
        court_margin_px: float = 12.0,
        rim_boost_sec: float = 1.2,
        use_multistage_ball: bool = True,
        ball_config: Optional[BallDetectorConfig] = None,
    ) -> None:
        self.use_multistage_ball = bool(use_multistage_ball)
        self.ball_config = ball_config
        self.model_path = str(model_path)
        self.ball_model_path = None if ball_model_path is None else str(ball_model_path)
        self.tracker_config = str(tracker_config)
        self.requested_device = device
        self.use_fp16 = bool(use_fp16)
        self.conf_person = float(conf_person)
        self.conf_ball = float(conf_ball)
        self.imgsz = int(imgsz)
        self.normal_fps = float(normal_fps)
        self.rim_zone_fps = float(rim_zone_fps)
        self.max_interp_gap = int(max_interp_gap)
        self.max_crops_per_track = int(max_crops_per_track)
        self.crop_redetect_size = int(crop_redetect_size)
        self.court_margin_px = float(court_margin_px)
        self.rim_boost_sec = float(rim_boost_sec)

        self._model: Any = None
        self._ball_model: Any = None
        self._device: str = "cpu"
        self._half: bool = False
        self._active_tracker_config: str = self.tracker_config

    def _resolve_device(self) -> tuple[str, bool]:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False

        if self.requested_device is not None:
            dev = str(self.requested_device)
        else:
            dev = "cuda:0" if cuda_ok else "cpu"

        is_cuda = dev.lower().startswith("cuda") and cuda_ok
        if dev.lower().startswith("cuda") and not cuda_ok:
            logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", dev)
            dev = "cpu"
        half = bool(self.use_fp16 and is_cuda)
        return dev, half

    def _load_models(self) -> None:
        from ultralytics import YOLO

        self._device, self._half = self._resolve_device()
        self._active_tracker_config = self.tracker_config
        logger.info(
            "Loading YOLO model %s on device=%s (fp16=%s)",
            self.model_path,
            self._device,
            self._half,
        )
        self._model = YOLO(self.model_path)
        if self.ball_model_path:
            logger.info("Loading custom ball/rim model %s", self.ball_model_path)
            self._ball_model = YOLO(self.ball_model_path)

    def release_gpu(self) -> None:
        """Explicitly delete loaded models and release CUDA VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._ball_model is not None:
            del self._ball_model
            self._ball_model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def _run_track_step(self, frame_bgr: np.ndarray) -> Any:
        base_conf = min(self.conf_person, self.conf_ball)
        try:
            return self._model.track(
                frame_bgr,
                persist=True,
                tracker=self._active_tracker_config,
                classes=[COCO_PERSON_CLASS, COCO_SPORTS_BALL_CLASS],
                conf=base_conf,
                imgsz=self.imgsz,
                device=self._device,
                half=self._half,
                verbose=False,
            )
        except Exception as exc:
            if self._active_tracker_config != "bytetrack.yaml":
                logger.warning(
                    "Tracker %s failed (%s); falling back to bytetrack.yaml.",
                    self._active_tracker_config,
                    exc,
                )
                self._active_tracker_config = "bytetrack.yaml"
                return self._model.track(
                    frame_bgr,
                    persist=True,
                    tracker=self._active_tracker_config,
                    classes=[COCO_PERSON_CLASS, COCO_SPORTS_BALL_CLASS],
                    conf=base_conf,
                    imgsz=self.imgsz,
                    device=self._device,
                    half=self._half,
                    verbose=False,
                )
            raise

    def _redetect_ball_in_crop(
        self,
        frame_bgr: np.ndarray,
        pred_xy: tuple[float, float],
        frame_idx: int,
        t: float,
    ) -> Optional[RawBallDet]:
        """High-resolution cropped re-detection around predicted ball coordinates."""
        fh, fw = frame_bgr.shape[:2]
        half_sz = self.crop_redetect_size // 2
        px, py = int(round(pred_xy[0])), int(round(pred_xy[1]))

        x1 = max(0, min(fw - 1, px - half_sz))
        y1 = max(0, min(fh - 1, py - half_sz))
        x2 = min(fw, x1 + self.crop_redetect_size)
        y2 = min(fh, y1 + self.crop_redetect_size)
        x1 = max(0, x2 - self.crop_redetect_size)
        y1 = max(0, y2 - self.crop_redetect_size)

        if (x2 - x1) < 32 or (y2 - y1) < 32:
            return None

        crop = frame_bgr[y1:y2, x1:x2]
        detector = self._ball_model if self._ball_model is not None else self._model
        classes = None if self._ball_model is not None else [COCO_SPORTS_BALL_CLASS]
        low_conf = max(0.08, self.conf_ball * 0.65)

        predict_kwargs: dict[str, Any] = {
            "conf": low_conf,
            "imgsz": self.crop_redetect_size,
            "device": self._device,
            "half": self._half,
            "verbose": False,
        }
        if classes is not None:
            predict_kwargs["classes"] = classes

        results = detector.predict(crop, **predict_kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        boxes = results[0].boxes
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()

        best_idx = int(np.argmax(confs))
        bx1, by1, bx2, by2 = xyxy[best_idx]
        return RawBallDet(
            frame_idx=frame_idx,
            t=t,
            bbox=[
                float(bx1 + x1),
                float(by1 + y1),
                float(bx2 + x1),
                float(by2 + y1),
            ],
            conf=float(confs[best_idx]),
            interpolated=False,
        )

    def _detect_custom_ball(
        self, frame_bgr: np.ndarray, frame_idx: int, t: float
    ) -> list[RawBallDet]:
        if self._ball_model is None:
            return []
        results = self._ball_model.predict(
            frame_bgr,
            conf=self.conf_ball,
            imgsz=self.imgsz,
            device=self._device,
            half=self._half,
            verbose=False,
        )
        out: list[RawBallDet] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return out
        xyxy = results[0].boxes.xyxy.detach().cpu().numpy()
        confs = results[0].boxes.conf.detach().cpu().numpy()
        for box, conf in zip(xyxy, confs):
            out.append(
                RawBallDet(
                    frame_idx=frame_idx,
                    t=t,
                    bbox=[float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    conf=float(conf),
                    interpolated=False,
                )
            )
        return out

    @staticmethod
    def _select_best_ball(
        candidates: Sequence[RawBallDet],
        pred_xy: Optional[tuple[float, float]],
    ) -> Optional[RawBallDet]:
        if not candidates:
            return None
        if len(candidates) == 1 or pred_xy is None:
            return max(candidates, key=lambda d: d.conf)

        px, py = pred_xy

        def _score(det: RawBallDet) -> float:
            cx, cy = det.center
            dist = math.hypot(cx - px, cy - py)
            return float(det.conf) - 0.0005 * min(dist, 500.0)

        return max(candidates, key=_score)

    def process_video(
        self,
        video_path: str | Path,
        calibration: CourtCalibration,
        max_frames: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> RawVideoTracks:
        """Run full detection, multi-object tracking, and net-flow analysis on a video."""
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {vpath}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 1e-3:
                fps = 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or calibration.image_width)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or calibration.image_height)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if max_frames is not None and total_frames > 0:
                total_frames = min(total_frames, int(max_frames))

            normal_stride = max(1, int(round(fps / max(1.0, self.normal_fps))))
            rim_stride = max(1, int(round(fps / max(1.0, self.rim_zone_fps))))
            effective_sampled_fps = fps / float(normal_stride)

            self._load_models()

            ball_dets: dict[int, RawBallDet] = {}
            person_tracks: dict[int, list[RawPersonTrack]] = {}
            net_flow_scores: dict[int, float] = {}
            rim_bboxes: dict[int, list[float]] = {}
            crop_collector = CropCollector(max_crops_per_track=self.max_crops_per_track)
            ball_kf = BallKalmanTracker()
            rim_tracker: Optional[RimDriftTracker] = (
                RimDriftTracker(calibration.rim_bbox, calibration.backboard_bbox)
                if len(calibration.rim_bbox) >= 4
                else None
            )
            cur_rim_bbox: list[float] = list(calibration.rim_bbox)
            ms_ball: Optional[MultiStageBallDetector] = None
            if self.use_multistage_ball:
                cfg = self.ball_config or BallDetectorConfig(
                    yolo_conf=self.conf_ball, yolo_imgsz=self.imgsz
                )
                ms_ball = MultiStageBallDetector(
                    cfg=cfg,
                    model=self._model,
                    custom_model=self._ball_model,
                    device=self._device,
                    half=self._half,
                    fps=fps,
                    rim_bbox=cur_rim_bbox,
                )

            rim_boost_until = -1
            prev_gray: Optional[np.ndarray] = None
            prev_gray_idx = -1
            fallback_tid_counter = 100_000
            frames_read = 0
            processed_count = 0

            while True:
                if max_frames is not None and frames_read >= int(max_frames):
                    break
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break

                frame_idx = frames_read
                frames_read += 1
                t = frame_idx / fps

                in_rim_boost = frame_idx <= rim_boost_until
                stride = rim_stride if in_rim_boost else normal_stride
                if frame_idx % stride != 0:
                    if in_rim_boost:
                        prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                        prev_gray_idx = frame_idx
                    continue

                curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

                # Update dynamic rim tracker on frame 0 and every ~12 processed frames.
                if rim_tracker is not None:
                    if processed_count == 0 or (processed_count % 12 == 0):
                        cur_rim_bbox = rim_tracker.update(curr_gray)
                    rim_bboxes[frame_idx] = list(cur_rim_bbox)
                elif len(cur_rim_bbox) >= 4:
                    rim_bboxes[frame_idx] = list(cur_rim_bbox)

                # Always-on net optical flow on every processed frame (<0.15ms on tiny net ROI).
                cur_net_flow = 0.0
                if len(cur_rim_bbox) >= 4:
                    if prev_gray is not None and (frame_idx - prev_gray_idx) <= max(2, normal_stride):
                        cur_net_flow = compute_net_flow_energy(prev_gray, curr_gray, cur_rim_bbox)
                        net_flow_scores[frame_idx] = cur_net_flow
                        if cur_net_flow >= 0.35:
                            rim_boost_until = max(
                                rim_boost_until,
                                frame_idx + int(round(fps * self.rim_boost_sec)),
                            )
                prev_gray = curr_gray
                prev_gray_idx = frame_idx
                processed_count += 1

                results = self._run_track_step(frame_bgr)

                frame_persons: list[RawPersonTrack] = []
                ball_candidates: list[RawBallDet] = []

                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.detach().cpu().numpy()
                    classes = boxes.cls.detach().cpu().numpy().astype(int)
                    confs = boxes.conf.detach().cpu().numpy()
                    track_ids = (
                        boxes.id.detach().cpu().numpy().astype(int)
                        if boxes.id is not None
                        else None
                    )

                    for idx_box, (box, cls_id, conf) in enumerate(zip(xyxy, classes, confs)):
                        x1, y1, x2, y2 = (float(v) for v in box[:4])
                        conf_f = float(conf)

                        if cls_id == COCO_PERSON_CLASS and conf_f >= self.conf_person:
                            if track_ids is not None:
                                tid = int(track_ids[idx_box])
                            else:
                                fallback_tid_counter += 1
                                tid = fallback_tid_counter
                            foot_px = (0.5 * (x1 + x2), y2)
                            in_court = is_point_in_court(
                                foot_px,
                                calibration.court_polygon_px,
                                margin_px=self.court_margin_px,
                            )
                            pt = RawPersonTrack(
                                track_id=tid,
                                frame_idx=frame_idx,
                                t=t,
                                bbox=[x1, y1, x2, y2],
                                conf=conf_f,
                                foot_px=foot_px,
                                in_court=in_court,
                            )
                            frame_persons.append(pt)
                            person_tracks.setdefault(tid, []).append(pt)

                        elif cls_id == COCO_SPORTS_BALL_CLASS and conf_f >= self.conf_ball:
                            ball_candidates.append(
                                RawBallDet(
                                    frame_idx=frame_idx,
                                    t=t,
                                    bbox=[x1, y1, x2, y2],
                                    conf=conf_f,
                                    interpolated=False,
                                )
                            )

                crop_collector.maybe_add(frame_bgr, frame_idx, frame_persons)

                pred_xy = (
                    ball_kf.predict(frame_idx)
                    if ball_kf.can_predict(frame_idx, max_age=self.max_interp_gap)
                    else None
                )
                if ms_ball is not None:
                    # Multi-stage: tracker-pass YOLO + tiles + color/motion + dedicated Rim-ROI + fusion.
                    fused = ms_ball.detect(
                        frame_bgr,
                        frame_idx,
                        yolo_boxes=[(d.bbox, d.conf) for d in ball_candidates],
                        rim_bbox=cur_rim_bbox if len(cur_rim_bbox) >= 4 else None,
                        force_rim_roi=(cur_net_flow >= 0.30),
                    )
                    best_ball = (
                        RawBallDet(frame_idx, t, fused.bbox, fused.conf, False)
                        if fused is not None
                        else None
                    )
                else:
                    if self._ball_model is not None:
                        ball_candidates.extend(self._detect_custom_ball(frame_bgr, frame_idx, t))
                    best_ball = self._select_best_ball(ball_candidates, pred_xy)

                # Small-ball recovery via cropped high-res re-detection.
                if best_ball is None and pred_xy is not None:
                    best_ball = self._redetect_ball_in_crop(frame_bgr, pred_xy, frame_idx, t)

                cur_bb_bbox = (
                    rim_tracker.current_backboard_bbox()
                    if rim_tracker is not None
                    else calibration.backboard_bbox
                )
                if best_ball is not None:
                    ball_dets[frame_idx] = best_ball
                    bcx, bcy = best_ball.center
                    ball_kf.update(bcx, bcy, frame_idx)
                    if is_ball_near_rim(best_ball.bbox, cur_rim_bbox, cur_bb_bbox):
                        rim_boost_until = max(
                            rim_boost_until,
                            frame_idx + int(round(fps * self.rim_boost_sec)),
                        )

                if progress_callback is not None:
                    progress_callback(frames_read, total_frames)

            duration_sec = frames_read / fps if frames_read > 0 else 0.0
            interp_balls = interpolate_ball_gaps(
                ball_dets, fps=fps, max_gap_frames=self.max_interp_gap
            )

            raw_tracks = RawVideoTracks(
                fps=fps,
                width=width,
                height=height,
                duration_sec=duration_sec,
                sampled_fps=effective_sampled_fps,
                ball_dets=interp_balls,
                person_tracks=person_tracks,
                net_flow_scores=net_flow_scores,
                track_crops=crop_collector.get_crops(),
                rim_bboxes=rim_bboxes,
            )
            if person_tracks:
                from .reid_segmentation import split_tracks_on_cuts_and_appearance

                raw_tracks = split_tracks_on_cuts_and_appearance(
                    raw_tracks,
                    video_path=str(vpath),
                    max_crops_per_track=self.max_crops_per_track,
                )
            return raw_tracks
        finally:
            cap.release()
            self.release_gpu()
