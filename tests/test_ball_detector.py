"""CPU-only unit tests for the multi-stage ball detector (owned by cv-pipeline)."""

from __future__ import annotations

import cv2
import numpy as np

from basketball_maker.ball_detector import (
    BallCandidate,
    BallDetectorConfig,
    BallTemporalFuser,
    ColorMotionBallProposer,
    MultiStageBallDetector,
    make_tiles,
    nms_candidates,
    reject_reflections,
)
from basketball_maker.detector_tracker import RimDriftTracker

BALL_BGR = (30, 80, 200)  # orange-brown leather, high saturation


def _frame(ball_xy=None, r=8, extra=None) -> np.ndarray:
    # Neutral low-saturation gray-green background (NOT orange, distinct luminance from ball).
    f = np.full((720, 1280, 3), (150, 160, 140), np.uint8)
    if ball_xy is not None:
        cv2.circle(f, (int(ball_xy[0]), int(ball_xy[1])), r, BALL_BGR, -1)
    if extra is not None:
        cv2.circle(f, extra, r, BALL_BGR, -1)
    return f


def test_make_tiles_covers_upper_region() -> None:
    tiles = make_tiles(1280, 720, 640, 0.25, 0.75)
    assert len(tiles) >= 3
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 1280
    assert all(t[3] <= 720 for t in tiles)


def test_nms_merges_cross_stage_and_boosts_conf() -> None:
    a = BallCandidate(100, 100, 16, 16, 0.5, "yolo")
    b = BallCandidate(102, 101, 15, 15, 0.4, "color")
    out = nms_candidates([a, b])
    assert len(out) == 1 and out[0].conf > 0.5


def test_reject_reflection_below_ball() -> None:
    real = BallCandidate(400, 300, 16, 16, 0.6, "color")
    refl = BallCandidate(401, 380, 16, 16, 0.4, "color")
    other = BallCandidate(900, 380, 16, 16, 0.4, "color")
    kept = reject_reflections([real, refl, other])
    assert real in kept and other in kept and refl not in kept


def test_color_motion_proposer_moving_vs_static_and_skin() -> None:
    cfg = BallDetectorConfig()
    prop = ColorMotionBallProposer(cfg, fps=30.0)
    hits = 0
    for i in range(40):
        # moving ball + static spare ball at (100, 500) (never moves -> no motion)
        f = _frame((300 + 6 * i, 200 + 2 * i), extra=(100, 500))
        # skin-coloured moving blob (low saturation) must be rejected
        cv2.circle(f, (900, 200 + 3 * i), 9, (120, 150, 200), -1)
        cands = prop.propose(f, i)
        for c in cands:
            assert abs(c.cx - 100) > 20, "static spare ball must not be proposed"
            assert abs(c.cx - 900) > 20, "low-saturation skin blob must not be proposed"
        if any(abs(c.cx - (300 + 6 * i)) < 10 for c in cands):
            hits += 1
    assert hits >= 30


def test_temporal_fuser_tracks_and_ignores_far_flicker() -> None:
    fuser = BallTemporalFuser(BallDetectorConfig())
    outs = []
    for i in range(20):
        cands = [BallCandidate(200 + 10 * i, 300, 16, 16, 0.7, "yolo")]
        if i == 12:  # spurious single-frame distractor far away
            cands.append(BallCandidate(1100, 600, 16, 16, 0.9, "yolo"))
        outs.append(fuser.update(i, cands))
    good = [o for o in outs if o is not None]
    assert len(good) >= 16
    assert all(abs(o.cy - 300) < 5 for o in good)


def test_multistage_detector_cpu_color_only() -> None:
    det = MultiStageBallDetector(BallDetectorConfig(), model=None, fps=30.0)
    found = 0
    for i in range(30):
        b = det.detect(_frame((200 + 8 * i, 150 + 4 * i)), i)
        if b is not None:
            found += 1
            assert abs(b.cx - (200 + 8 * i)) < 10
    assert found >= 20


def _render_hoop_scene_gray(dx: int = 0, dy: int = 0, occluded: bool = False) -> np.ndarray:
    """Render a synthetic grayscale gym scene with backboard, shooter's square, and rim."""
    img = np.full((720, 1280), 90, dtype=np.uint8)
    # Subtle background gym wall stripes shifted with the camera
    for x in range(0, 1280, 120):
        cv2.line(img, (x + dx, 0), (x + dx, 720), 102, 2)

    bx1, by1, bx2, by2 = 560 + dx, 140 + dy, 720 + dx, 250 + dy
    # Backboard glass + bold white outer border + inner shooter's box
    cv2.rectangle(img, (bx1, by1), (bx2, by2), 185, -1)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), 245, 4)
    cv2.rectangle(img, (bx1 + 52, by1 + 48), (bx2 - 52, by2 - 14), 255, 3)
    # Rim bar and net crosshatch
    rx1, ry1, rx2, ry2 = 615 + dx, 225 + dy, 665 + dx, 245 + dy
    cv2.rectangle(img, (rx1, ry1), (rx2, ry1 + 6), 40, -1)
    cv2.line(img, (rx1 + 4, ry1 + 6), (rx2 - 8, ry2 + 22), 230, 2)
    cv2.line(img, (rx2 - 4, ry1 + 6), (rx1 + 8, ry2 + 22), 230, 2)

    if occluded:
        # Solid occluder covering the entire search region around the backboard
        cv2.rectangle(img, (bx1 - 140, by1 - 140), (bx2 + 140, by2 + 140), 30, -1)
    return img


def test_rim_drift_tracker_tracks_shift_and_holds_under_occlusion() -> None:
    init_bb = [560.0, 140.0, 720.0, 250.0]
    init_rim = [615.0, 225.0, 665.0, 245.0]

    tracker = RimDriftTracker(init_rim, init_bb, search_margin_px=110, min_corr=0.62)

    # Frame 0: initializes template, keeps initial rim
    frame0 = _render_hoop_scene_gray(dx=0, dy=0)
    r0 = tracker.update(frame0)
    assert all(abs(a - b) <= 1e-6 for a, b in zip(r0, init_rim))

    # Tripod bump / zoom shift by (-50, +32) px -> snaps cleanly within <= 2px
    frame_shifted = _render_hoop_scene_gray(dx=-50, dy=32)
    r_shifted = tracker.update(frame_shifted)
    expected = [615.0 - 50.0, 225.0 + 32.0, 665.0 - 50.0, 245.0 + 32.0]
    max_err = max(abs(a - b) for a, b in zip(r_shifted, expected))
    assert max_err <= 2.0, f"Expected shift (-50,+32) within 2px, got {r_shifted} vs {expected}"

    # Heavy occlusion over backboard -> holds steady at shifted position
    frame_occ = _render_hoop_scene_gray(dx=-50, dy=32, occluded=True)
    r_occ = tracker.update(frame_occ)
    assert all(abs(a - b) <= 1e-6 for a, b in zip(r_occ, r_shifted))


def test_rim_drift_tracker_multiscale_zoom_and_consensus() -> None:
    init_bb = [560.0, 140.0, 720.0, 250.0]
    init_rim = [615.0, 225.0, 665.0, 245.0]
    bx1, by1, bx2, by2 = (int(v) for v in init_bb)
    bw, bh = bx2 - bx1, by2 - by1

    frame0 = _render_hoop_scene_gray(dx=0, dy=0)
    base_patch = frame0[by1:by2, bx1:bx2].copy()

    # 1. Multi-scale 1.24x zoom tracking
    tracker_zoom = RimDriftTracker(init_rim, init_bb, search_margin_px=160)
    tracker_zoom.update(frame0)

    scale = 1.24
    zw, zh = int(round(bw * scale)), int(round(bh * scale))
    zoom_patch = cv2.resize(base_patch, (zw, zh), interpolation=cv2.INTER_LINEAR)
    z_bx, z_by = bx1 - 24, by1 - 12
    frame_zoom = np.full((720, 1280), 90, dtype=np.uint8)
    frame_zoom[z_by : z_by + zh, z_bx : z_bx + zw] = zoom_patch

    r_zoom = tracker_zoom.update(frame_zoom)
    off = [init_rim[0] - bx1, init_rim[1] - by1, init_rim[2] - bx1, init_rim[3] - by1]
    expected_zoom = [
        z_bx + off[0] * scale,
        z_by + off[1] * scale,
        z_bx + off[2] * scale,
        z_by + off[3] * scale,
    ]
    assert max(abs(a - b) for a, b in zip(r_zoom, expected_zoom)) <= 3.0
    assert abs(tracker_zoom.cur_scale - scale) <= 0.05

    # 2. Low-contrast dusk/acrylic (-46, +32) shift (corr ~0.52) via 2-frame consensus
    tracker_cons = RimDriftTracker(init_rim, init_bb, search_margin_px=160)
    tracker_cons.update(frame0)

    rng = np.random.default_rng(7)
    tpl_f = base_patch.astype(np.float64)
    tpl_c = tpl_f - tpl_f.mean()
    noise = rng.normal(0.0, 1.0, size=tpl_f.shape)
    noise -= noise.mean()
    # Orthogonalize noise against centered template so exact Pearson corr ~= 0.52
    proj = float(np.sum(noise * tpl_c) / max(np.sum(tpl_c * tpl_c), 1e-9))
    noise = noise - proj * tpl_c
    noise *= float(np.std(tpl_c) / max(np.std(noise), 1e-9))
    low_patch = np.clip(tpl_f.mean() + 0.52 * tpl_c + 0.85 * noise, 0, 255).astype(np.uint8)

    s_bx, s_by = bx1 - 46, by1 + 32
    frame_low = np.full((720, 1280), 90, dtype=np.uint8)
    frame_low[s_by : s_by + bh, s_bx : s_bx + bw] = low_patch

    # 1st low-corr check holds steady (rejects single-frame transient disturbance)
    r_first = tracker_cons.update(frame_low)
    assert 0.45 <= tracker_cons.last_corr < 0.62, f"Expected corr in [0.45, 0.62), got {tracker_cons.last_corr:.3f}"
    assert all(abs(a - b) <= 1e-6 for a, b in zip(r_first, init_rim))

    # 2nd consecutive agreeing low-corr check triggers consensus snap!
    r_second = tracker_cons.update(frame_low)
    expected_shift = [init_rim[0] - 46.0, init_rim[1] + 32.0, init_rim[2] - 46.0, init_rim[3] + 32.0]
    assert max(abs(a - b) for a, b in zip(r_second, expected_shift)) <= 2.0

    # Transient 1-frame occlusion holds steady at the consensus-tracked shifted rim
    frame_occ = _render_hoop_scene_gray(dx=-46, dy=32, occluded=True)
    r_occ = tracker_cons.update(frame_occ)
    assert all(abs(a - b) <= 1e-6 for a, b in zip(r_occ, r_second))


def test_temporal_fuser_yolo_rim_breaks_away_from_color_distractor() -> None:
    fuser = BallTemporalFuser(BallDetectorConfig())
    rim_bbox = [620.0, 180.0, 680.0, 210.0]

    # Lock fuser onto a faraway orange color-only distractor for 8 frames.
    last_out = None
    for f in range(8):
        distractor = BallCandidate(180.0 + 2.0 * f, 480.0, 16.0, 16.0, 0.45, "color")
        last_out = fuser.update(f, [distractor], rim_bbox=rim_bbox)
    assert last_out is not None and last_out.source == "color" and abs(last_out.cx - 194.0) < 5.0

    # On frame 8, real shot appears at the rim via yolo_rim (conf=0.22) while color distractor persists.
    distractor_f8 = BallCandidate(196.0, 480.0, 16.0, 16.0, 0.45, "color")
    rim_shot = BallCandidate(650.0, 192.0, 18.0, 18.0, 0.22, "yolo_rim")
    out = fuser.update(8, [distractor_f8, rim_shot], rim_bbox=rim_bbox)

    assert out is not None, "yolo_rim candidate should break away from color-only distractor"
    assert out.source == "yolo_rim"
    assert abs(out.cx - 650.0) < 5.0 and abs(out.cy - 192.0) < 5.0

    # Conversely, if active track is already a strong real YOLO ball elsewhere, weak yolo_rim must NOT hijack it.
    fuser2 = BallTemporalFuser(BallDetectorConfig())
    for f in range(6):
        real_ball = BallCandidate(200.0 + 8.0 * f, 420.0, 18.0, 18.0, 0.80, "yolo")
        fuser2.update(f, [real_ball], rim_bbox=rim_bbox)
    real_f6 = BallCandidate(248.0, 420.0, 18.0, 18.0, 0.80, "yolo")
    weak_rim = BallCandidate(650.0, 192.0, 18.0, 18.0, 0.18, "yolo_rim")
    out2 = fuser2.update(6, [real_f6, weak_rim], rim_bbox=rim_bbox)
    assert out2 is not None and out2.source == "yolo" and abs(out2.cx - 248.0) < 5.0
