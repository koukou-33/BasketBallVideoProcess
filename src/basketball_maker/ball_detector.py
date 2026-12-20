"""Robust multi-stage small-basketball detector for fixed half-court video.

Stages:
  a) YOLO (COCO class 32 or custom 1-class weights) at low confidence, full-frame
     imgsz=1280 plus SAHI-style overlapping tiles over the upper part of the frame.
  b) Classical fallback: orange/brown HSV color mask AND frame-difference motion
     mask, circularity/size filtering scaled by frame height, rejection of
     low-saturation blobs, elongated blobs, floor reflections and static blobs.
  c) Temporal fusion: multi-hypothesis Kalman tracks with gating and trajectory
     continuity scoring; the best track yields one ball per frame with confidence.

All classical / fusion parts are pure NumPy + OpenCV and unit-testable on CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import cv2
import numpy as np

COCO_SPORTS_BALL_CLASS = 32


@dataclass
class BallCandidate:
    """A single ball hypothesis from one detection stage."""

    cx: float
    cy: float
    w: float
    h: float
    conf: float
    source: str  # "yolo", "yolo_tile", "custom", "color"

    @property
    def bbox(self) -> list[float]:
        return [
            self.cx - 0.5 * self.w,
            self.cy - 0.5 * self.h,
            self.cx + 0.5 * self.w,
            self.cy + 0.5 * self.h,
        ]


@dataclass
class BallDetectorConfig:
    # YOLO stage
    yolo_conf: float = 0.08
    yolo_imgsz: int = 1280
    use_tiles: bool = True
    tile_size: int = 640
    tile_overlap: float = 0.25
    tile_region_frac: float = 0.75  # tiles cover the upper 75% of the frame
    max_ball_frac_h: float = 0.08  # reject YOLO boxes larger than this * frame height
    # Classical stage
    use_color: bool = True
    hsv_lower1: tuple[int, int, int] = (3, 90, 60)
    hsv_upper1: tuple[int, int, int] = (22, 255, 255)
    min_saturation_mean: float = 95.0
    min_sat_p75: float = 125.0  # ball leather p75 S >= ~135; skin p75 S <= ~115
    motion_thresh: int = 18
    min_diam_frac: float = 0.010  # of frame height (~7px at 720p)
    max_diam_frac: float = 0.045  # (~32px at 720p)
    min_circularity: float = 0.55
    max_aspect: float = 1.8
    min_fill: float = 0.45
    color_base_conf: float = 0.30
    static_sec: float = 0.7
    static_radius_px: float = 4.0
    static_radius_frac: float = 0.6  # of ball width (slow drift of a held spare ball)
    static_memory_sec: float = 1.0
    # Reflection rejection
    reflection_x_tol_frac: float = 0.6  # of ball width
    # Fusion / tracking
    gate_px_per_frame: float = 45.0
    max_track_miss: int = 8
    min_track_hits: int = 3
    min_output_conf: float = 0.35
    takeover_grace_frames: int = 6  # a fresh track can't steal focus from a recently-seen active ball
    # Dedicated Rim-ROI ball re-detection & breakaway
    rim_roi_size: int = 320
    rim_roi_conf: float = 0.06
    rim_breakaway_conf: float = 0.15


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


_SOURCE_PRIORITY = {
    "color": 0,
    "yolo_tile": 1,
    "yolo": 2,
    "custom": 3,
    "yolo_rim": 4,
}


def nms_candidates(cands: list[BallCandidate], iou_thr: float = 0.3) -> list[BallCandidate]:
    """Greedy NMS across stages (also merges near-coincident centers)."""
    out: list[BallCandidate] = []
    for c in sorted(cands, key=lambda c: c.conf, reverse=True):
        dup = False
        for o in out:
            close = math.hypot(c.cx - o.cx, c.cy - o.cy) < 0.6 * max(c.w, o.w, 6.0)
            if close or _iou(c.bbox, o.bbox) > iou_thr:
                # Agreement between independent stages raises confidence and keeps stronger source label.
                if c.source != o.source:
                    o.conf = min(0.99, o.conf + 0.5 * c.conf * (1.0 - o.conf))
                    if _SOURCE_PRIORITY.get(c.source, 0) > _SOURCE_PRIORITY.get(o.source, 0):
                        o.source = c.source
                dup = True
                break
        if not dup:
            out.append(BallCandidate(c.cx, c.cy, c.w, c.h, c.conf, c.source))
    return out


def make_tiles(
    width: int, height: int, tile: int, overlap: float, region_frac: float
) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles covering the top `region_frac` of the frame."""
    region_h = max(tile, int(round(height * region_frac)))
    region_h = min(region_h, height)
    stride = max(1, int(tile * (1.0 - overlap)))

    def _starts(length: int) -> list[int]:
        if length <= tile:
            return [0]
        s = list(range(0, length - tile + 1, stride))
        if s[-1] != length - tile:
            s.append(length - tile)
        return s

    tiles = []
    for y0 in _starts(region_h):
        for x0 in _starts(width):
            tiles.append((x0, y0, min(width, x0 + tile), min(height, y0 + tile)))
    return tiles


class ColorMotionBallProposer:
    """Classical orange-ball candidate generator (HSV color AND motion)."""

    def __init__(self, cfg: BallDetectorConfig, fps: float = 30.0) -> None:
        self.cfg = cfg
        self.fps = float(fps) if fps > 0 else 30.0
        self._prev_gray: Optional[np.ndarray] = None
        # static blob memory: list of [cx, cy, first_frame, last_frame]
        self._static: list[list[float]] = []

    def reset(self) -> None:
        self._prev_gray = None
        self._static = []

    def _is_static(self, cx: float, cy: float, frame_idx: int) -> bool:
        cfg = self.cfg
        hit = None
        for s in self._static:
            if math.hypot(cx - s[0], cy - s[1]) <= cfg.static_radius_px:
                hit = s
                break
        if hit is None:
            self._static.append([cx, cy, float(frame_idx), float(frame_idx)])
            return False
        hit[3] = float(frame_idx)
        return (hit[3] - hit[2]) / self.fps >= cfg.static_sec

    def _prune_static(self, frame_idx: int) -> None:
        keep_frames = self.fps * 0.5
        self._static = [s for s in self._static if frame_idx - s[3] <= keep_frames]

    def color_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, np.array(self.cfg.hsv_lower1), np.array(self.cfg.hsv_upper1))

    def propose(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        exclude_boxes: Sequence[Sequence[float]] = (),
        require_motion: bool = True,
    ) -> list[BallCandidate]:
        cfg = self.cfg
        h, w = frame_bgr.shape[:2]
        gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        prev = self._prev_gray
        self._prev_gray = gray

        cmask = self.color_mask(frame_bgr)
        mmask: Optional[np.ndarray] = None
        if require_motion:
            if prev is None or prev.shape != gray.shape:
                return []
            diff = cv2.absdiff(gray, prev)
            _, mmask = cv2.threshold(diff, cfg.motion_thresh, 255, cv2.THRESH_BINARY)
            mmask = cv2.dilate(mmask, np.ones((5, 5), np.uint8), iterations=1)
        # Color blobs are segmented on the colour mask; motion is used as a per-blob gate
        # (AND-ing masks would carve slow balls into crescents and break circularity).
        mask = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        for b in exclude_boxes:  # e.g. the static orange rim
            x1, y1, x2, y2 = (int(round(v)) for v in b[:4])
            mask[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)] = 0

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        dmin = cfg.min_diam_frac * h
        dmax = cfg.max_diam_frac * h
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw: list[tuple[BallCandidate, float]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.25 * math.pi * (dmin * 0.5) ** 2:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            diam = 0.5 * (bw + bh)
            if diam < dmin or diam > dmax:
                continue
            aspect = max(bw, bh) / max(1.0, min(bw, bh))
            if aspect > cfg.max_aspect:
                continue
            per = cv2.arcLength(cnt, True)
            circ = 4.0 * math.pi * area / (per * per) if per > 0 else 0.0
            fill = area / max(1.0, bw * bh)
            if circ < cfg.min_circularity or fill < cfg.min_fill:
                continue
            if mmask is not None:
                moving_frac = float(np.count_nonzero(mmask[y : y + bh, x : x + bw])) / max(1.0, bw * bh)
                if moving_frac < 0.15:
                    continue
            roi = hsv[y : y + bh, x : x + bw]
            blob = mask[y : y + bh, x : x + bw] > 0
            sat = float(roi[..., 1][blob].mean()) if blob.any() else 0.0
            if sat < cfg.min_saturation_mean:
                continue
            sat_p75 = float(np.percentile(roi[..., 1], 75)) if roi.size else 0.0
            if sat_p75 < cfg.min_sat_p75:  # rejects skin (faces, arms, hands)
                continue
            cx, cy = x + 0.5 * bw, y + 0.5 * bh
            if self._is_static(cx, cy, frame_idx):
                continue
            score = cfg.color_base_conf * (0.6 + 0.4 * min(1.0, circ)) * (0.7 + 0.3 * min(1.0, sat / 180.0))
            raw.append((BallCandidate(cx, cy, float(bw), float(bh), float(score), "color"), sat))
        self._prune_static(frame_idx)
        return reject_reflections([c for c, _ in raw], cfg.reflection_x_tol_frac)


def reject_reflections(cands: list[BallCandidate], x_tol_frac: float = 0.6) -> list[BallCandidate]:
    """Drop candidates that look like a floor mirror image of a stronger one above.

    On glossy floors the reflection appears directly below (same x) the real
    ball, usually dimmer. We keep the upper, higher-confidence candidate.
    """
    if len(cands) < 2:
        return list(cands)
    drop = set()
    for i, a in enumerate(cands):
        for j, b in enumerate(cands):
            if i == j or j in drop:
                continue
            # b below a with near-identical x and similar size -> b is a reflection
            if b.cy > a.cy + 0.8 * a.h and abs(b.cx - a.cx) < x_tol_frac * max(a.w, 6.0):
                size_ratio = (b.w * b.h) / max(1.0, a.w * a.h)
                if 0.3 < size_ratio < 3.0 and b.conf <= a.conf * 1.15:
                    drop.add(j)
    return [c for k, c in enumerate(cands) if k not in drop]


@dataclass
class _Track:
    tid: int
    x: np.ndarray  # [cx, cy, vx, vy]
    P: np.ndarray
    last_frame: int
    w: float
    h: float
    hits: int = 1
    misses: int = 0
    score: float = 0.0
    conf_sum: float = 0.0
    moving: float = 0.0
    last_source: str = ""
    has_yolo: bool = False
    last_conf: float = 0.0
    history: list[tuple[int, float, float]] = field(default_factory=list)


class BallTemporalFuser:
    """Multi-hypothesis Kalman tracker selecting one ball per frame."""

    def __init__(self, cfg: BallDetectorConfig) -> None:
        self.cfg = cfg
        self.tracks: list[_Track] = []
        self._next_id = 1
        self._active_id: Optional[int] = None

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1
        self._active_id = None

    @staticmethod
    def _predict(tr: _Track, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        dt = float(frame_idx - tr.last_frame)
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q = 4.0 * max(dt, 1.0)
        Q = np.diag([q, q, 3 * q, 3 * q])
        return F @ tr.x, F @ tr.P @ F.T + Q

    def predict_xy(self, frame_idx: int) -> Optional[tuple[float, float]]:
        tr = self._get_active()
        if tr is None or frame_idx - tr.last_frame > self.cfg.max_track_miss:
            return None
        x, _ = self._predict(tr, frame_idx)
        return float(x[0]), float(x[1])

    def _get_active(self) -> Optional[_Track]:
        for t in self.tracks:
            if t.tid == self._active_id:
                return t
        return None

    def update(
        self,
        frame_idx: int,
        cands: list[BallCandidate],
        rim_bbox: Optional[Sequence[float]] = None,
    ) -> Optional[BallCandidate]:
        cfg = self.cfg
        preds = {t.tid: self._predict(t, frame_idx) for t in self.tracks}
        used: set[int] = set()
        # Greedy association: best (distance - conf bonus) pairs first.
        pairs = []
        for t in self.tracks:
            xp, _ = preds[t.tid]
            gap = max(1, frame_idx - t.last_frame)
            gate = cfg.gate_px_per_frame * min(gap, 4) + 0.5 * cfg.gate_px_per_frame
            for ci, c in enumerate(cands):
                d = math.hypot(c.cx - xp[0], c.cy - xp[1])
                if d <= gate:
                    pairs.append((d / gate - 0.5 * c.conf, t.tid, ci))
        pairs.sort()
        assigned: dict[int, int] = {}
        for _, tid, ci in pairs:
            if tid in assigned or ci in used:
                continue
            assigned[tid] = ci
            used.add(ci)

        for t in self.tracks:
            if t.tid in assigned:
                c = cands[assigned[t.tid]]
                xp, Pp = preds[t.tid]
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
                R = np.diag([4.0, 4.0])
                S = H @ Pp @ H.T + R
                K = Pp @ H.T @ np.linalg.inv(S)
                prev_xy = (t.x[0], t.x[1])
                t.x = xp + K @ (np.array([c.cx, c.cy]) - H @ xp)
                t.P = (np.eye(4) - K @ H) @ Pp
                step = math.hypot(c.cx - prev_xy[0], c.cy - prev_xy[1])
                t.moving = 0.7 * t.moving + 0.3 * min(1.0, step / 3.0)
                t.last_frame = frame_idx
                t.w, t.h = 0.6 * t.w + 0.4 * c.w, 0.6 * t.h + 0.4 * c.h
                t.hits += 1
                t.misses = 0
                t.conf_sum += c.conf
                t.score = 0.85 * t.score + c.conf
                t.last_source = c.source
                t.last_conf = c.conf
                if c.source != "color":
                    t.has_yolo = True
                t.history.append((frame_idx, c.cx, c.cy))
            else:
                t.misses += 1
                t.score *= 0.8

        for ci, c in enumerate(cands):
            if ci in used:
                continue
            self.tracks.append(
                _Track(
                    tid=self._next_id,
                    x=np.array([c.cx, c.cy, 0.0, 0.0]),
                    P=np.diag([16.0, 16.0, 400.0, 400.0]),
                    last_frame=frame_idx,
                    w=c.w,
                    h=c.h,
                    score=c.conf,
                    conf_sum=c.conf,
                    last_source=c.source,
                    has_yolo=(c.source != "color"),
                    last_conf=c.conf,
                    history=[(frame_idx, c.cx, c.cy)],
                )
            )
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.misses <= cfg.max_track_miss]
        if not self.tracks:
            self._active_id = None
            return None

        active = self._get_active()
        active_is_color_only = (
            active is None or (not active.has_yolo) or active.last_source == "color"
        )

        def _is_near_rim(cx: float, cy: float) -> bool:
            if not rim_bbox or len(rim_bbox) < 4:
                return True
            rcx = 0.5 * (float(rim_bbox[0]) + float(rim_bbox[2]))
            rcy = 0.5 * (float(rim_bbox[1]) + float(rim_bbox[3]))
            half_roi = 0.65 * float(cfg.rim_roi_size)
            return abs(cx - rcx) <= half_roi and abs(cy - rcy) <= half_roi

        def _is_rim_breakaway(t: _Track) -> bool:
            return (
                t.misses == 0
                and t.last_source == "yolo_rim"
                and t.last_conf >= cfg.rim_breakaway_conf
                and _is_near_rim(float(t.x[0]), float(t.x[1]))
            )

        def _rank(t: _Track) -> float:
            continuity = min(1.0, t.hits / float(cfg.min_track_hits))
            base = t.score * continuity * (0.6 + 0.4 * t.moving)
            # Strong yolo_rim hit breaks away immediately from a faraway color-only distractor.
            if _is_rim_breakaway(t) and active_is_color_only:
                return 10.0 + t.last_conf + base
            if t.tid == self._active_id:
                return 1.5 * base + 0.25
            return base

        best = max(self.tracks, key=_rank)
        if best.misses > 0:
            return None
        mean_conf = best.conf_sum / max(1, best.hits)
        rim_breakaway = _is_rim_breakaway(best) and active_is_color_only
        active_recent = (
            active is not None
            and active.tid != best.tid
            and active.misses > 0  # active ball temporarily lost (occlusion/blur)
            and (frame_idx - active.last_frame) <= cfg.takeover_grace_frames
        )
        trusted_single = (
            (best.hits < cfg.min_track_hits and mean_conf >= 0.45 and not active_recent)
            or rim_breakaway
        )
        if active_recent and not rim_breakaway:
            # Never jump to a FAR blob (e.g. spare ball on the sideline) while the
            # active ball was seen within the grace window; nearby re-spawns are fine.
            ax, _ = self._predict(active, frame_idx)
            jump = math.hypot(best.x[0] - ax[0], best.x[1] - ax[1])
            if jump > 3.0 * cfg.gate_px_per_frame:
                return None
        if best.hits < cfg.min_track_hits and not trusted_single:
            return None
        self._active_id = best.tid
        c = cands[assigned[best.tid]] if best.tid in assigned else None
        if c is None:  # newly spawned track this frame
            c = next(
                (cc for cc in cands if abs(cc.cx - best.x[0]) < 1e-6 and abs(cc.cy - best.x[1]) < 1e-6),
                None,
            )
            if c is None:
                return None
        conf = float(np.clip(0.5 * c.conf + 0.5 * min(1.0, mean_conf + 0.05 * best.hits), 0.0, 0.99))
        if rim_breakaway:
            conf = float(np.clip(max(conf, c.conf), 0.0, 0.99))
        elif conf < cfg.min_output_conf:
            return None
        return BallCandidate(c.cx, c.cy, c.w, c.h, conf, c.source)


class MultiStageBallDetector:
    """Combines YOLO (full + tiles), optional custom weights, color/motion and fusion.

    Usage per frame (sequential frames recommended):
        det.detect(frame_bgr, frame_idx, yolo_boxes=...)  -> Optional[BallCandidate]

    `yolo_boxes` lets the caller pass ball boxes already produced by its own
    full-frame tracking pass (avoids a duplicate full-frame inference).
    """

    def __init__(
        self,
        cfg: Optional[BallDetectorConfig] = None,
        model: Any = None,
        custom_model: Any = None,
        device: str = "cpu",
        half: bool = False,
        fps: float = 30.0,
        rim_bbox: Optional[Sequence[float]] = None,
    ) -> None:
        self.cfg = cfg or BallDetectorConfig()
        self.model = model
        self.custom_model = custom_model
        self.device = device
        self.half = half
        self.rim_bbox = list(rim_bbox) if rim_bbox and len(rim_bbox) >= 4 else None
        self.proposer = ColorMotionBallProposer(self.cfg, fps=fps)
        self.fuser = BallTemporalFuser(self.cfg)
        self.fps = float(fps) if fps > 0 else 30.0
        # Static-object memory for ANY source: [cx, cy, first_frame, last_frame]
        self._static_any: list[list[float]] = []
        self.static_penalty = 0.35

    def _apply_static_penalty(self, cands: list[BallCandidate], frame_idx: int) -> None:
        """Down-weight balls parked at the same pixel > static_sec (spare balls held/on floor)."""
        cfg = self.cfg
        for c in cands:
            hit = None
            for s in self._static_any:
                if math.hypot(c.cx - s[0], c.cy - s[1]) <= max(cfg.static_radius_px, cfg.static_radius_frac * c.w):
                    hit = s
                    break
            if hit is None:
                self._static_any.append([c.cx, c.cy, float(frame_idx), float(frame_idx)])
                continue
            hit[3] = float(frame_idx)
            # Track slow drift (a held spare ball sways) so it still counts as static.
            hit[0] = 0.8 * hit[0] + 0.2 * c.cx
            hit[1] = 0.8 * hit[1] + 0.2 * c.cy
            if (hit[3] - hit[2]) / self.fps >= cfg.static_sec:
                c.conf *= self.static_penalty
        keep = self.fps * cfg.static_memory_sec
        self._static_any = [s for s in self._static_any if frame_idx - s[3] <= keep]

    def reset(self) -> None:
        self.proposer.reset()
        self.fuser.reset()
        self._static_any = []

    def _boxes_from_result(self, res: Any, offset=(0, 0), source="yolo") -> list[BallCandidate]:
        out: list[BallCandidate] = []
        if res is None or getattr(res, "boxes", None) is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.detach().cpu().numpy()
        confs = res.boxes.conf.detach().cpu().numpy()
        for b, c in zip(xyxy, confs):
            x1, y1, x2, y2 = (float(v) for v in b[:4])
            out.append(
                BallCandidate(
                    0.5 * (x1 + x2) + offset[0],
                    0.5 * (y1 + y2) + offset[1],
                    x2 - x1,
                    y2 - y1,
                    float(c),
                    source,
                )
            )
        return out

    def _yolo_candidates(self, frame_bgr: np.ndarray, run_full: bool) -> list[BallCandidate]:
        cfg = self.cfg
        cands: list[BallCandidate] = []
        kw = dict(conf=cfg.yolo_conf, device=self.device, half=self.half, verbose=False)
        if self.custom_model is not None:
            r = self.custom_model.predict(frame_bgr, imgsz=cfg.yolo_imgsz, **kw)
            cands += self._boxes_from_result(r[0] if r else None, source="custom")
        if self.model is None:
            return cands
        if run_full:
            r = self.model.predict(frame_bgr, imgsz=cfg.yolo_imgsz, classes=[COCO_SPORTS_BALL_CLASS], **kw)
            cands += self._boxes_from_result(r[0] if r else None, source="yolo")
        if cfg.use_tiles:
            h, w = frame_bgr.shape[:2]
            tiles = make_tiles(w, h, cfg.tile_size, cfg.tile_overlap, cfg.tile_region_frac)
            crops = [frame_bgr[y0:y1, x0:x1] for (x0, y0, x1, y1) in tiles]
            rs = self.model.predict(crops, imgsz=cfg.tile_size, classes=[COCO_SPORTS_BALL_CLASS], **kw)
            for (x0, y0, _, _), r in zip(tiles, rs):
                cands += self._boxes_from_result(r, offset=(x0, y0), source="yolo_tile")
        return cands

    def detect_rim_roi(
        self,
        frame_bgr: np.ndarray,
        rim_bbox: Optional[Sequence[float]] = None,
    ) -> list[BallCandidate]:
        """Fast 320x320 YOLO class-32 inference centered on the live rim_bbox."""
        active_rim = rim_bbox if (rim_bbox and len(rim_bbox) >= 4) else self.rim_bbox
        if not active_rim or len(active_rim) < 4:
            return []
        detector = self.custom_model if self.custom_model is not None else self.model
        if detector is None:
            return []

        cfg = self.cfg
        fh, fw = frame_bgr.shape[:2]
        roi_sz = max(64, int(cfg.rim_roi_size))
        half_sz = roi_sz // 2
        rcx = int(round(0.5 * (float(active_rim[0]) + float(active_rim[2]))))
        rcy = int(round(0.5 * (float(active_rim[1]) + float(active_rim[3]))))

        x1 = max(0, min(fw - 1, rcx - half_sz))
        y1 = max(0, min(fh - 1, rcy - half_sz))
        x2 = min(fw, x1 + roi_sz)
        y2 = min(fh, y1 + roi_sz)
        x1 = max(0, x2 - roi_sz)
        y1 = max(0, y2 - roi_sz)
        if (x2 - x1) < 32 or (y2 - y1) < 32:
            return []

        crop = frame_bgr[y1:y2, x1:x2]
        kw: dict[str, Any] = dict(
            conf=cfg.rim_roi_conf,
            imgsz=roi_sz,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        if self.custom_model is None:
            kw["classes"] = [COCO_SPORTS_BALL_CLASS]

        results = detector.predict(crop, **kw)
        cands = self._boxes_from_result(
            results[0] if results else None, offset=(x1, y1), source="yolo_rim"
        )
        return [c for c in cands if max(c.w, c.h) <= cfg.max_ball_frac_h * fh]

    def gather_candidates(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        yolo_boxes: Optional[Sequence[tuple[Sequence[float], float]]] = None,
        rim_bbox: Optional[Sequence[float]] = None,
        force_rim_roi: bool = False,
    ) -> list[BallCandidate]:
        cfg = self.cfg
        h = frame_bgr.shape[0]
        active_rim = list(rim_bbox) if (rim_bbox and len(rim_bbox) >= 4) else self.rim_bbox
        if active_rim:
            self.rim_bbox = active_rim

        cands: list[BallCandidate] = []
        if yolo_boxes:
            for b, c in yolo_boxes:
                cands.append(
                    BallCandidate(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), b[2] - b[0], b[3] - b[1], float(c), "yolo")
                )
        cands += self._yolo_candidates(frame_bgr, run_full=yolo_boxes is None)
        cands = [c for c in cands if max(c.w, c.h) <= cfg.max_ball_frac_h * h]
        fw = frame_bgr.shape[1]
        for c in cands:  # partially visible blobs on the image border are rarely the game ball
            x1, y1, x2, y2 = c.bbox
            if x1 <= 2 or y1 <= 2 or x2 >= fw - 3 or y2 >= h - 3:
                c.conf *= 0.5
        if cfg.use_color:
            excl = []
            if active_rim is not None:
                x1, y1, x2, y2 = active_rim
                pad = 0.15 * (x2 - x1)
                excl.append([x1 - pad, y1 - pad, x2 + pad, y2 + pad])
            cands += self.proposer.propose(frame_bgr, frame_idx, exclude_boxes=excl)
        cands = nms_candidates(cands)
        self._apply_static_penalty(cands, frame_idx)
        cands = reject_reflections(cands, cfg.reflection_x_tol_frac)

        # Dedicated Rim-ROI pass when net flow surges OR (no YOLO ball >= 0.55 AND
        # either no recent real YOLO ball or ball is in upper court: cy < rim_cy + 240).
        has_strong_yolo = any(c.source != "color" and c.conf >= 0.55 for c in cands)
        rim_cy = 0.5 * (float(active_rim[1]) + float(active_rim[3])) if active_rim else 0.0
        active_tr = self.fuser._get_active()
        has_recent_low_ball = (
            active_tr is not None
            and active_tr.has_yolo
            and active_tr.last_source != "color"
            and (frame_idx - active_tr.last_frame) <= self.cfg.max_track_miss
            and float(active_tr.x[1]) >= (rim_cy + 240.0)
        )
        if active_rim and (force_rim_roi or (not has_strong_yolo and not has_recent_low_ball)):
            rim_cands = self.detect_rim_roi(frame_bgr, active_rim)
            if rim_cands:
                cands = nms_candidates(cands + rim_cands)
                cands = reject_reflections(cands, cfg.reflection_x_tol_frac)
        return cands

    def detect(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        yolo_boxes: Optional[Sequence[tuple[Sequence[float], float]]] = None,
        rim_bbox: Optional[Sequence[float]] = None,
        force_rim_roi: bool = False,
    ) -> Optional[BallCandidate]:
        active_rim = list(rim_bbox) if (rim_bbox and len(rim_bbox) >= 4) else self.rim_bbox
        cands = self.gather_candidates(
            frame_bgr,
            frame_idx,
            yolo_boxes=yolo_boxes,
            rim_bbox=active_rim,
            force_rim_roi=force_rim_roi,
        )
        return self.fuser.update(frame_idx, cands, rim_bbox=active_rim)
