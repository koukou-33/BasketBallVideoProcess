"""Real-video robustness regressions for the analytics state machine.

Reproduces failure modes observed on data/test.mp4 (low tripod camera, oblique 'right' view):
1. Rim/backboard bbox is large in image space and overlaps torsos of players under the basket,
   so the old wide rim zone suppressed every possession near the hoop (0 events).
2. A pass flying over a third player's head for 1-2 frames was counted as a catch.
3. Detector ghosts (static spare balls) appear while the real ball is occluded by the rim/net,
   breaking the upper->lower rim-plane crossing check.
4. Ball-only frames (30fps near rim) have no person boxes (15fps), dropping possession.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from basketball_maker.analytics import BasketballAnalyticsEngine
from basketball_maker.schema import CourtCalibration, GameSegment, PlayerInfo

FPS = 30.0
RIM = [658.0, 271.0, 722.0, 339.0]
BACKBOARD = [633.0, 240.0, 762.0, 310.0]

PLAYERS_BOX = {
    1: [840.0, 380.0, 920.0, 545.0],  # A: passer (right wing)
    2: [770.0, 395.0, 810.0, 540.0],  # B: stands under the pass trajectory
    3: [600.0, 410.0, 650.0, 528.0],  # C: under the basket, torso overlaps old rim zone
}


def _torso(box: list[float]) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), box[1] + 0.42 * (box[3] - box[1]))


def _lerp(a: tuple[float, float], b: tuple[float, float], u: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


def _ball_at(t: float) -> tuple[float, float]:
    a_t, c_t = _torso(PLAYERS_BOX[1]), _torso(PLAYERS_BOX[3])
    if t < 1.0:
        return a_t
    if t < 1.6:  # pass A -> C, arcing just above B's head
        u = (t - 1.0) / 0.6
        x, y = _lerp((860.0, 372.0), c_t, u)
        return (x, y - 40.0 * math.sin(math.pi * u))
    if t < 2.2:
        return c_t
    if t < 2.7:  # put-back rises to the rim
        return _lerp((630.0, 440.0), (683.0, 288.0), (t - 2.2) / 0.5)
    if t < 3.0:  # rolls on the rim
        return (683.0, 288.0)
    if t < 3.15:  # occluded: detector locks on a static sideline spare ball
        return (838.0, 437.0)
    if t < 3.3:  # ... and a static ball at the left frame edge
        return (19.0, 445.0)
    if t < 3.8:  # drops through the net
        return _lerp((687.0, 330.0), (720.0, 444.0), (t - 3.3) / 0.5)
    return (720.0, 450.0)


def _build():
    calib = CourtCalibration(
        image_width=1280,
        image_height=720,
        court_points_px=[[0, 0], [1200, 0], [0, 700], [1200, 700]],
        court_points_m=[[0, 0], [15, 0], [0, 14], [15, 14]],
        homography=[[1.0 / 80.0, 0.0, 0.0], [0.0, 1.0 / 50.0, 0.0], [0.0, 0.0, 1.0]],
        rim_bbox=RIM,
        backboard_bbox=BACKBOARD,
        rim_court_xy=[0.5, 0.1125],
        court_polygon_px=[[0, 0], [1280, 0], [1280, 720], [0, 720]],
        camera_angle="right",
    )
    person_tracks: dict[int, list] = {tid: [] for tid in PLAYERS_BOX}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}
    for f in range(int(5.0 * FPS)):
        t = f / FPS
        if f % 2 == 0:  # persons sampled at 15fps, ball at 30fps
            for tid, box in PLAYERS_BOX.items():
                person_tracks[tid].append(
                    SimpleNamespace(
                        track_id=tid, frame_idx=f, t=t, bbox=list(box), conf=0.9,
                        foot_px=(0.5 * (box[0] + box[2]), box[3]), in_court=True,
                    )
                )
        bx, by = _ball_at(t)
        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.5, interpolated=False
        )
        if 3.0 <= t <= 3.6:
            net_flow[f] = 1.0
    tracks = SimpleNamespace(
        fps=FPS, width=1280, height=720, duration_sec=5.0, sampled_fps=15.0,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("pA", "A", "#FF5A36"),
        PlayerInfo("pB", "B", "#3B82F6"),
        PlayerInfo("pC", "C", "#10B981"),
    ]
    t2p = {1: "pA", 2: "pB", 3: "pC"}
    games = [GameSegment("game_1", 1, 0.0, 5.0, ["pA", "pB", "pC"])]
    return calib, tracks, players, t2p, games


def test_low_camera_putback_score_and_assist_survive_real_video_noise() -> None:
    calib, tracks, players, t2p, games = _build()
    result = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(tracks, players, t2p, games)

    scores = [e for e in result.events if e.type == "SCORE"]
    assists = [e for e in result.events if e.type == "ASSIST"]
    rebounds = [e for e in result.events if e.type == "REBOUND"]

    assert len(scores) == 1, result.events
    assert scores[0].player_id == "pC"
    assert 3.2 <= scores[0].t <= 3.9
    assert len(assists) == 1, result.events
    assert assists[0].player_id == "pA"  # not pB, whom the pass merely flew over
    assert assists[0].linked_event_id == scores[0].id
    assert rebounds == []

    # Player C holding the ball under the basket is a real possession, not a rim touch
    owners_c = [f for f in result.frames if f.ball and f.ball.owner == "pC" and 1.7 <= f.t <= 2.15]
    assert len(owners_c) >= 5


def test_ball_track_gate_rejects_ghost_teleports() -> None:
    calib, tracks, players, t2p, games = _build()
    engine = BasketballAnalyticsEngine(calib)
    samples = engine._assemble_samples(tracks, players, t2p, games)
    ghosts = [s for s in samples if 3.0 <= s.t < 3.3]
    assert ghosts and all(s.ball_center_px is None for s in ghosts)
    # Ball-only (odd) frames inherit recent player boxes
    odd = [s for s in samples if s.frame_idx % 2 == 1 and s.t < 2.0]
    assert odd and all(len(s.players_px) == 3 for s in odd)


def test_oblique_rim_roll_and_slow_30fps_net_drop_scores() -> None:
    """Reproduce real test.mp4 drop: 30fps, tall rim+net bbox (rh=68px), ~0.55s rim roll +
    brief rim occlusion + slow 5px/frame drop through the net on an oblique 'right' camera.
    Must emit SCORE + ASSIST (and NOT a false REBOUND).
    """
    calib, _, players, t2p, games = _build()
    a_t, c_t = _torso(PLAYERS_BOX[1]), _torso(PLAYERS_BOX[3])
    person_tracks: dict[int, list] = {tid: [] for tid in PLAYERS_BOX}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(int(5.2 * FPS)):
        t = f / FPS
        if f % 2 == 0:
            for tid, box in PLAYERS_BOX.items():
                person_tracks[tid].append(
                    SimpleNamespace(
                        track_id=tid, frame_idx=f, t=t, bbox=list(box), conf=0.9,
                        foot_px=(0.5 * (box[0] + box[2]), box[3]), in_court=True,
                    )
                )

        pos: tuple[float, float] | None
        if t < 0.8:
            pos = a_t
        elif t < 1.3:
            u = (t - 0.8) / 0.5
            x, y = _lerp((860.0, 375.0), c_t, u)
            pos = (x, y - 35.0 * math.sin(math.pi * u))
        elif t < 2.0:
            pos = c_t
        elif t < 2.5:  # shot rises to rim
            pos = _lerp((630.0, 440.0), (682.0, 286.0), (t - 2.0) / 0.5)
        elif t < 2.75:  # rolls on rim (~0.25s)
            pos = (684.0, 288.0)
        elif t < 2.95:  # occluded behind rim/net for ~6 frames
            pos = None
        elif t < 3.45:  # slow drop through tall 68px rim+net bbox (~5px/frame at 30fps)
            dt = t - 2.95
            pos = (687.5, 324.5 + 150.0 * dt)
            if dt <= 0.25:
                net_flow[f] = 1.0
        else:  # settles near pC (must NOT trigger a false REBOUND after MADE!)
            pos = c_t

        if pos is not None:
            bx, by = pos
            ball_dets[f] = SimpleNamespace(
                frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.6, interpolated=False
            )

    tracks = SimpleNamespace(
        fps=FPS, width=1280, height=720, duration_sec=5.2, sampled_fps=15.0,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(tracks, players, t2p, games)
    scores = [e for e in res.events if e.type == "SCORE"]
    assists = [e for e in res.events if e.type == "ASSIST"]
    rebounds = [e for e in res.events if e.type == "REBOUND"]

    assert len(scores) == 1, res.events
    assert scores[0].player_id == "pC"
    assert len(assists) == 1 and assists[0].player_id == "pA", res.events
    assert rebounds == [], res.events


def test_2d_ball_smoothness_no_phantom_unseen_and_no_teleports() -> None:
    """Verify 2D ball trajectory fixes:
    1) No phantom (0.5, 0.45) ball emitted before first detection or after >0.45s unseen gap.
    2) Airborne LOOSE pixels between possessions are bridged smoothly (no raw H explosion).
    3) PASS stays strictly on passer->receiver path (never yanked to rim_xy).
    4) Max frame-to-frame 2D displacement across contiguous non-None frames <= 0.06 norm units.
    """
    calib, _, players, t2p, games = _build()
    a_t, c_t = _torso(PLAYERS_BOX[1]), _torso(PLAYERS_BOX[3])
    person_tracks: dict[int, list] = {tid: [] for tid in PLAYERS_BOX}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(int(5.6 * FPS)):
        t = f / FPS
        if f % 2 == 0:
            for tid, box in PLAYERS_BOX.items():
                person_tracks[tid].append(
                    SimpleNamespace(
                        track_id=tid, frame_idx=f, t=t, bbox=list(box), conf=0.9,
                        foot_px=(0.5 * (box[0] + box[2]), box[3]), in_court=True,
                    )
                )

        pos: tuple[float, float] | None
        if t < 1.2:
            # No ball detected yet -> must emit ball=None (no phantom placeholder!)
            pos = None
        elif t < 1.8:
            # pA holds ball
            pos = a_t
        elif t < 2.4:
            # Pass pA -> pC arcing high in the air (raw H would throw it off court)
            u = (t - 1.8) / 0.6
            x, y = _lerp((860.0, 372.0), c_t, u)
            pos = (x, y - 55.0 * math.sin(math.pi * u))
        elif t < 3.0:
            # pC holds under basket
            pos = c_t
        elif t < 3.5:
            # Shot from pC to rim
            pos = _lerp((630.0, 440.0), (684.0, 286.0), (t - 3.0) / 0.5)
        elif t < 4.0:
            # Drops through rim/net
            dt = t - 3.5
            pos = (687.5, 295.0 + 180.0 * dt)
            if dt <= 0.3:
                net_flow[f] = 1.0
        else:
            # Ball leaves frame for 1.6s -> must become ball=None after >0.45s
            pos = None

        if pos is not None:
            bx, by = pos
            ball_dets[f] = SimpleNamespace(
                frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.7, interpolated=False
            )

    tracks = SimpleNamespace(
        fps=FPS, width=1280, height=720, duration_sec=5.6, sampled_fps=15.0,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(tracks, players, t2p, games)

    # 1. No phantom ball before first detection (t < 1.2s)
    pre_frames = [fr for fr in res.frames if fr.t < 1.19]
    assert pre_frames and all(fr.ball is None for fr in pre_frames), (
        f"Expected ball=None before first detection, got {[fr.ball for fr in pre_frames if fr.ball][:3]}"
    )

    # 2. Trailing unseen gap (>0.45s after MADE cooldown ends) must drop to ball=None
    tail_frames = [fr for fr in res.frames if fr.t >= 5.2]
    assert tail_frames and all(fr.ball is None for fr in tail_frames), (
        f"Expected ball=None after prolonged unseen gap, got {[fr.ball for fr in tail_frames if fr.ball][:3]}"
    )

    # 3. PASS frames must never be yanked to rim_court_xy (0.5, 0.1125)
    pass_frames = [fr for fr in res.frames if fr.ball and fr.ball.state == "PASS"]
    assert len(pass_frames) >= 4
    rim_x, rim_y = calib.rim_court_xy
    for pf in pass_frames:
        assert math.hypot(pf.ball.x - rim_x, pf.ball.y - rim_y) > 0.05, f"PASS yanked to rim: {pf.ball}"

    # 4. Max frame-to-frame 2D ball step across contiguous visible segments <= 0.06
    max_step = 0.0
    for k in range(1, len(res.frames)):
        b0, b1 = res.frames[k - 1].ball, res.frames[k].ball
        if b0 is not None and b1 is not None:
            step = math.hypot(b1.x - b0.x, b1.y - b0.y)
            if step > max_step:
                max_step = step
    assert max_step <= 0.06, f"2D ball teleport detected: max_step={max_step:.4f}"


def test_player_occlusion_interpolation_jump_retention_and_edge_entry() -> None:
    """Verify 2D occlusion frame interpolation and confirmed-player jump retention:
    - Interior player p1 has 0.25s start delay + in_court=False jump frames + 1.2s interior
      occlusion gap + 0.3s end delay -> 0 missing frames across the clip & smooth 2D glide.
    - Edge-entering player p2 enters from left border (bbox[0] == 0.0) at t=2.5s ->
      must NOT be falsely pre-filled from t=0.0s.
    - Frame player list preserves exact user-confirmed roster order.
    """
    calib, _, _, _, _ = _build()
    fps = 15.0
    total_f = int(4.0 * fps)  # 60 frames (0.0 .. 3.93s)

    person_tracks: dict[int, list] = {1: [], 2: [], 3: []}
    for f in range(total_f):
        t = f / fps
        # Anchor background player p3 present every frame so all 60 timestamps exist
        person_tracks[3].append(
            SimpleNamespace(
                track_id=3, frame_idx=f, t=t, bbox=[900.0, 380.0, 960.0, 520.0],
                conf=0.9, foot_px=(930.0, 520.0), in_court=True,
            )
        )

        # Confirmed interior player p1:
        # - Missing 0.00..0.25s (interior start delay)
        # - Present 0.25..1.60s, with in_court=False jump/baseline frames at 0.80..1.10s
        # - Completely occluded for 1.2s (1.60..2.80s) while moving from x=400 -> x=720
        # - Present 2.80..3.65s, then missing last 0.3s (interior end hold)
        if 0.25 <= t <= 1.60 or 2.80 <= t <= 3.65:
            x_px = 400.0 + (720.0 - 400.0) * (t / 4.0)
            jumping = 0.80 <= t <= 1.10
            foot_y = -15.0 if jumping else 460.0  # negative y tests baseline clamping
            box_y2 = 420.0 if jumping else 460.0
            person_tracks[1].append(
                SimpleNamespace(
                    track_id=1, frame_idx=f, t=t,
                    bbox=[x_px - 28.0, box_y2 - 120.0, x_px + 28.0, box_y2],
                    conf=0.92, foot_px=(x_px, foot_y), in_court=(not jumping),
                )
            )

        # Edge-entering player p2: steps in from left screen edge (x1=0.0) at t=2.5s
        if t >= 2.50:
            x1 = max(0.0, (t - 2.50) * 120.0)
            person_tracks[2].append(
                SimpleNamespace(
                    track_id=2, frame_idx=f, t=t,
                    bbox=[x1, 360.0, x1 + 60.0, 520.0],
                    conf=0.90, foot_px=(x1 + 30.0, 520.0), in_court=True,
                )
            )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=4.0, sampled_fps=fps,
        ball_dets={}, person_tracks=person_tracks, net_flow_scores={}, track_crops={},
    )
    # Intentionally custom user-confirmed order: p2, p1, p3
    players = [
        PlayerInfo("p2", "边线进场", "#3B82F6"),
        PlayerInfo("p1", "内线主力", "#FF5A36"),
        PlayerInfo("p3", "背景队友", "#10B981"),
    ]
    t2p = {1: "p1", 2: "p2", 3: "p3"}
    games = [GameSegment("game_1", 1, 0.0, 4.0, ["p2", "p1", "p3"])]

    res = BasketballAnalyticsEngine(calib).analyze(tracks, players, t2p, games)
    assert len(res.frames) == total_f

    # 1. p1 must have 0 missing frames across the entire 4.0s clip
    p1_by_t = {}
    for fr in res.frames:
        pmap = {p.id: p for p in fr.players}
        assert "p1" in pmap, f"p1 vanished at t={fr.t}"
        p1_by_t[fr.t] = pmap["p1"]
        assert 0.02 <= pmap["p1"].x <= 0.98
        assert 0.02 <= pmap["p1"].y <= 0.98

    # 2. Smooth monotonic 2D interpolation across the 1.2s occlusion gap (1.60..2.80s)
    gap_xs = [p1_by_t[fr.t].x for fr in res.frames if 1.60 <= fr.t <= 2.80]
    assert len(gap_xs) >= 15
    for a, b in zip(gap_xs, gap_xs[1:]):
        assert b >= a - 1e-4, f"Non-monotonic glide during occlusion: {a} -> {b}"
        assert abs(b - a) <= 0.04, f"Sudden jump during occlusion: {a} -> {b}"

    # 3. Edge-entering player p2 must NOT be pre-filled before t=2.5s
    for fr in res.frames:
        ids = [p.id for p in fr.players]
        if fr.t < 2.45:
            assert "p2" not in ids, f"Edge-entering p2 falsely pre-filled at t={fr.t}"
        elif fr.t >= 2.55:
            assert "p2" in ids, f"p2 missing after entry at t={fr.t}"
            # 4. Exact user-confirmed roster order preserved
            assert ids == ["p2", "p1", "p3"], f"Unexpected player order: {ids}"


def test_jump_and_leg_occlusion_foot_stabilization_prevents_2d_drift() -> None:
    """Verify jump & lower-leg occlusion foot stabilization on a right-oblique camera:
    - p_jump stands at (7.3m, 2.6m), jumps vertically 65px for 0.45s, then has 40px lower-leg
      occlusion for 0.40s -> 2D (x, y) stays within < 0.06 norm units (< 0.9m) of take-off
      spot (instead of drifting diagonally toward the baseline).
    - p_walk genuinely walks 5m deeper along the court (y: 9.0m -> 4.0m) -> 2D position tracks
      the full walk accurately without being frozen.
    """
    from basketball_maker.analytics import AnalyticsConfig
    from basketball_maker.synthetic_demo import SyntheticCourtCamera

    cam = SyntheticCourtCamera(1280, 720, camera_angle="right")
    calib = cam.build_calibration()

    fps = 30.0
    duration = 2.0
    total_f = int(duration * fps)

    true_jump_m = (7.3, 2.6)
    true_jump_norm = (true_jump_m[0] / 15.0, true_jump_m[1] / 14.0)
    j_foot_u, j_foot_v, _ = cam.project(true_jump_m[0], true_jump_m[1], 0.0)
    _, j_head_v, _ = cam.project(true_jump_m[0], true_jump_m[1], 1.85)
    j_h = j_foot_v - j_head_v
    j_w = j_h * 0.38

    person_tracks: dict[int, list] = {1: [], 2: []}
    for f in range(total_f):
        t = f / fps

        # Track 1: grounded -> 65px vertical jump (0.60..1.05s) -> 40px leg occlusion (1.05..1.45s) -> grounded
        if 0.60 <= t < 1.05:
            # Smooth vertical jump rising 65px (both head & feet rise together)
            u_j = (t - 0.60) / 0.45
            lift = 65.0 * math.sin(math.pi * u_j)
            y1 = j_head_v - lift
            y2 = j_foot_v - lift
        elif 1.05 <= t < 1.45:
            # Lower-leg occlusion behind teammate: head at grounded level, legs cut off by 40px
            y1 = j_head_v
            y2 = j_foot_v - 40.0
        else:
            y1 = j_head_v
            y2 = j_foot_v

        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t,
                bbox=[j_foot_u - 0.5 * j_w, y1, j_foot_u + 0.5 * j_w, y2],
                conf=0.93, foot_px=(j_foot_u, y2), in_court=True,
            )
        )

        # Track 2: genuinely walks 5.0m deeper along court (4.0m, 9.0m) -> (4.0m, 4.0m)
        u_w = t / duration
        wx_m = 4.0
        wy_m = 9.0 - 5.0 * u_w
        wf_u, wf_v, _ = cam.project(wx_m, wy_m, 0.0)
        _, wh_v, _ = cam.project(wx_m, wy_m, 1.85)
        wh = max(wf_v - wh_v, 30.0)
        ww = wh * 0.38
        person_tracks[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t,
                bbox=[wf_u - 0.5 * ww, wh_v, wf_u + 0.5 * ww, wf_v],
                conf=0.93, foot_px=(wf_u, wf_v), in_court=True,
            )
        )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=duration, sampled_fps=fps,
        ball_dets={}, person_tracks=person_tracks, net_flow_scores={}, track_crops={},
    )
    players = [
        PlayerInfo("p_jump", "跳投球员", "#FF5A36"),
        PlayerInfo("p_walk", "跑位球员", "#3B82F6"),
    ]
    t2p = {1: "p_jump", 2: "p_walk"}
    games = [GameSegment("game_1", 1, 0.0, duration, ["p_jump", "p_walk"])]

    # Confirm raw unstabilized projection WOULD drift badly during the jump/occlusion
    raw_res = BasketballAnalyticsEngine(
        calib, config=AnalyticsConfig(enable_foot_stabilization=False)
    ).analyze(tracks, players, t2p, games)
    raw_max_drift = max(
        math.hypot(p.x - true_jump_norm[0], p.y - true_jump_norm[1])
        for fr in raw_res.frames
        for p in fr.players
        if p.id == "p_jump" and 0.60 <= fr.t <= 1.45
    )
    assert raw_max_drift > 0.08, f"Expected noticeable raw jump drift, got {raw_max_drift:.4f}"

    # With default foot stabilization enabled: jump + leg occlusion stays < 0.06 norm units (< 0.9m)
    res = BasketballAnalyticsEngine(calib).analyze(tracks, players, t2p, games)
    stab_max_drift = max(
        math.hypot(p.x - true_jump_norm[0], p.y - true_jump_norm[1])
        for fr in res.frames
        for p in fr.players
        if p.id == "p_jump"
    )
    assert stab_max_drift < 0.06, f"Stabilized jump/occlusion drifted too far: {stab_max_drift:.4f}"

    # Verify raw det.bbox for p_jump is still preserved for AR rendering during jump apex
    apex_fr = min(res.frames, key=lambda fr: abs(fr.t - 0.825))
    apex_p = [p for p in apex_fr.players if p.id == "p_jump"][0]
    assert apex_p.bbox[3] * 720.0 < j_foot_v - 45.0, "Raw bbox should remain untouched for AR overlay"

    # Verify p_walk genuinely tracks the full 5m depth walk without freezing
    walk_pts = [
        (fr.t, p.x, p.y)
        for fr in res.frames
        for p in fr.players
        if p.id == "p_walk"
    ]
    start_err = math.hypot(walk_pts[0][1] - 4.0 / 15.0, walk_pts[0][2] - 9.0 / 14.0)
    end_err = math.hypot(walk_pts[-1][1] - 4.0 / 15.0, walk_pts[-1][2] - 4.0 / 14.0)
    assert start_err < 0.04, f"Walk start err too large: {start_err:.4f}"
    assert end_err < 0.06, f"Walk end err too large (depth walk frozen?): {end_err:.4f}"


def test_dribble_body_occlusion_keeps_ball_in_possession() -> None:
    """Player holds/dribbles across 2.2s with 1.4s of zero raw ball detections (body occlusion):
    - 0 ball=None frames across the clip.
    - Ball stays in POSSESSION on p1 and smoothly follows p1's moving 2D (x, y).
    """
    calib, _, _, _, _ = _build()
    fps = 15.0
    duration = 2.2
    total_f = int(round(duration * fps))

    person_tracks: dict[int, list] = {1: []}
    ball_dets: dict[int, SimpleNamespace] = {}

    for f in range(total_f):
        t = f / fps
        # p1 dribbles smoothly from x_px=240 (3.0m) -> x_px=720 (9.0m), y_px=450 (9.0m)
        cx = 240.0 + (720.0 - 240.0) * (t / duration)
        y2 = 450.0
        y1 = 320.0
        pbox = [cx - 28.0, y1, cx + 28.0, y2]
        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=pbox,
                conf=0.92, foot_px=(cx, y2), in_court=True,
            )
        )
        # Ball visibly detected 0.00..0.40s and 1.80..2.20s; body-occluded for 1.4s in between!
        if t <= 0.40 or t >= 1.80:
            by = y1 + 0.42 * (y2 - y1)
            ball_dets[f] = SimpleNamespace(
                frame_idx=f, t=t, bbox=[cx - 9.0, by - 9.0, cx + 9.0, by + 9.0],
                conf=0.80, interpolated=False,
            )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=duration, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores={}, track_crops={},
    )
    players = [PlayerInfo("p1", "控球后卫", "#FF5A36")]
    games = [GameSegment("game_1", 1, 0.0, duration, ["p1"])]

    res = BasketballAnalyticsEngine(calib).analyze(tracks, players, {1: "p1"}, games)
    assert len(res.frames) == total_f

    # 1. Zero ball=None frames across the entire dribble sequence
    none_frames = [fr.t for fr in res.frames if fr.ball is None]
    assert none_frames == [], f"Ball vanished during body-occluded dribble at t={none_frames[:5]}"

    # 2. Throughout the 1.4s occlusion window (0.40..1.80s), ball stays in POSSESSION on p1
    #    and tracks p1's moving 2D position closely
    occ_frames = [fr for fr in res.frames if 0.40 <= fr.t <= 1.80]
    assert len(occ_frames) >= 18
    xs_seen = []
    for fr in occ_frames:
        assert fr.ball is not None
        assert fr.ball.state == "POSSESSION" and fr.ball.owner == "p1", (
            f"Lost possession during dribble occlusion at t={fr.t}: {fr.ball}"
        )
        p1 = fr.players[0]
        dist_2d = math.hypot(fr.ball.x - p1.x, fr.ball.y - p1.y)
        assert dist_2d <= 0.055, f"Ball drifted from dribbler at t={fr.t}: dist={dist_2d:.4f}"
        xs_seen.append(fr.ball.x)
    # Ball moved substantially across the court along with p1
    assert xs_seen[-1] - xs_seen[0] > 0.20, f"Ball failed to move with dribbler: {xs_seen[0]} -> {xs_seen[-1]}"


def test_merged_overlapping_tracks_disambiguated_by_spatial_continuity() -> None:
    """Two overlapping tracks 6m apart mapped to the same player_id (p13) with alternating
    higher YOLO confidence + a 2-frame primary dropout must stay locked onto one trajectory
    with max_step < 0.08 and zero cross-court ping-pong.
    """
    calib, _, _, _, _ = _build()
    fps = 15.0
    total_f = 45  # 3.0s

    # Homography in _build(): x_m = x_px / 80.0, y_m = y_px / 50.0
    # Track 10 near x=3.5m (280px), moving smoothly to 5.0m (400px)
    # Track 20 6m away near x=9.5m (760px), moving smoothly to 11.0m (880px)
    person_tracks: dict[int, list] = {10: [], 20: []}
    for f in range(total_f):
        t = f / fps
        u = f / max(total_f - 1, 1)

        # Primary track 10 (with a 2-frame dropout at f=20, 21 to also exercise the outlier damper)
        if f not in (20, 21):
            x10 = 280.0 + 120.0 * u
            conf10 = 0.92 if (f % 2 == 0) else 0.65
            person_tracks[10].append(
                SimpleNamespace(
                    track_id=10, frame_idx=f, t=t,
                    bbox=[x10 - 26.0, 320.0, x10 + 26.0, 450.0],
                    conf=conf10, foot_px=(x10, 450.0), in_court=True,
                )
            )

        # Conflicting merged track 20, 6m away, starts at f=3 and alternates higher confidence
        # on odd frames (and is the ONLY detection during track 10's 2-frame dropout at f=20,21!)
        if f >= 3:
            x20 = 760.0 + 120.0 * u
            conf20 = 0.65 if (f % 2 == 0) else 0.94
            person_tracks[20].append(
                SimpleNamespace(
                    track_id=20, frame_idx=f, t=t,
                    bbox=[x20 - 26.0, 320.0, x20 + 26.0, 450.0],
                    conf=conf20, foot_px=(x20, 450.0), in_court=True,
                )
            )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.0, sampled_fps=fps,
        ball_dets={}, person_tracks=person_tracks, net_flow_scores={}, track_crops={},
    )
    players = [PlayerInfo("p13", "合并球员", "#A855F7")]
    t2p = {10: "p13", 20: "p13"}
    games = [GameSegment("game_1", 1, 0.0, 3.0, ["p13"])]

    res = BasketballAnalyticsEngine(calib).analyze(tracks, players, t2p, games)
    pts = [
        (fr.t, p.x, p.y)
        for fr in res.frames
        for p in fr.players
        if p.id == "p13"
    ]
    assert len(pts) == total_f, f"Expected continuous trajectory (0 dropouts), got {len(pts)}/{total_f}"

    # Verify zero cross-court ping-pong: every frame-to-frame step < 0.08 norm units
    max_step = max(
        math.hypot(pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2])
        for k in range(1, len(pts))
    )
    assert max_step < 0.08, f"Merged overlapping tracks ping-ponged: max_step={max_step:.4f}"
    # Stayed consistently on one side of the court (either track 10's x in [0.20..0.38] or track 20's [0.60..0.78])
    x_span = max(p[1] for p in pts) - min(p[1] for p in pts)
    assert x_span < 0.20, f"Trajectory jumped across court: x_span={x_span:.4f}"


def test_backward_window_credits_quick_catch_and_finish_and_passer_assist() -> None:
    """p29 passes to cutting p14 who catches for only 0.10s (3 frames at 30fps) and immediately
    lays it up into the basket:
    - SCORE must go to finisher p14 (NOT passer p29!).
    - ASSIST must go to passer p29 linked to p14's SCORE.
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(3.2 * fps)

    box_p29 = [860.0, 380.0, 930.0, 545.0]  # passer on right wing
    box_p14 = [595.0, 405.0, 645.0, 525.0]  # cutter finishing under basket
    t29 = _torso(box_p29)
    t14 = _torso(box_p14)

    person_tracks: dict[int, list] = {29: [], 14: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        person_tracks[29].append(
            SimpleNamespace(
                track_id=29, frame_idx=f, t=t, bbox=list(box_p29),
                conf=0.92, foot_px=(0.5 * (box_p29[0] + box_p29[2]), box_p29[3]), in_court=True,
            )
        )
        # p14 jumps slightly during the quick finish (1.30..1.50s)
        lift = 18.0 if 1.33 <= t <= 1.50 else 0.0
        b14 = [box_p14[0], box_p14[1] - lift, box_p14[2], box_p14[3] - lift]
        person_tracks[14].append(
            SimpleNamespace(
                track_id=14, frame_idx=f, t=t, bbox=b14,
                conf=0.92, foot_px=(0.5 * (b14[0] + b14[2]), b14[3]), in_court=True,
            )
        )

        if t < 0.80:
            # p29 holds ball on wing
            bx, by = t29
        elif t < 1.30:
            # Pass p29 -> p14
            u = (t - 0.80) / 0.50
            bx, by = _lerp(t29, t14, u)
            by -= 28.0 * math.sin(math.pi * u)
        elif t < 1.40:
            # Quick 0.10s (3 frames: f39, f40, f41) catch-and-gather by p14!
            u = (t - 1.30) / 0.10
            bx = t14[0] + 6.0 * u
            by = t14[1] - 22.0 * u
        elif t < 1.80:
            # Immediate layup flight from p14's raised hands to rim
            u = (t - 1.40) / 0.40
            bx, by = _lerp((t14[0] + 6.0, t14[1] - 32.0), (684.0, 282.0), u)
            by -= 25.0 * math.sin(math.pi * u)
        elif t < 2.25:
            # Drops cleanly through rim/net
            dt = t - 1.80
            bx = 687.0
            by = 286.0 + 195.0 * dt
            if dt <= 0.30:
                net_flow[f] = 0.95
        else:
            bx, by = 690.0, 395.0

        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.80, interpolated=False
        )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.2, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("p29", "29号", "#FF5A36"),
        PlayerInfo("p14", "14号", "#3B82F6"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 3.2, ["p29", "p14"])]

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        tracks, players, {29: "p29", 14: "p14"}, games
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    assists = [e for e in res.events if e.type == "ASSIST"]

    assert len(scores) == 1, res.events
    assert scores[0].player_id == "p14", f"Expected finisher p14 to score, got {scores[0]}"
    assert len(assists) == 1, res.events
    assert assists[0].player_id == "p29", f"Expected passer p29 to get assist, got {assists[0]}"
    assert assists[0].linked_event_id == scores[0].id


def test_backward_window_rapid_multi_pass_chain_credits_last_passer() -> None:
    """Rapid 3-player pass chain p1 -> p2 -> p3 -> immediate score within 2.5s:
    - SCORE goes to p3.
    - ASSIST goes to p2 (the true last passer, NOT stuck on p1!).
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(3.2 * fps)

    box_p1 = [960.0, 385.0, 1020.0, 540.0]  # initiator on far right
    box_p2 = [780.0, 390.0, 835.0, 540.0]   # middle relay passer
    box_p3 = [595.0, 405.0, 645.0, 525.0]   # finisher under basket
    t1, t2, t3 = _torso(box_p1), _torso(box_p2), _torso(box_p3)

    person_tracks: dict[int, list] = {1: [], 2: [], 3: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        for tid, box in ((1, box_p1), (2, box_p2), (3, box_p3)):
            person_tracks[tid].append(
                SimpleNamespace(
                    track_id=tid, frame_idx=f, t=t, bbox=list(box),
                    conf=0.92, foot_px=(0.5 * (box[0] + box[2]), box[3]), in_court=True,
                )
            )

        if t < 0.50:
            # p1 holds ball
            bx, by = t1
        elif t < 0.85:
            # Pass 1: p1 -> p2 (0.35s)
            u = (t - 0.50) / 0.35
            bx, by = _lerp(t1, t2, u)
            by -= 22.0 * math.sin(math.pi * u)
        elif t < 1.15:
            # p2 catches and holds cleanly for 0.30s before swinging the ball
            bx, by = t2
        elif t < 1.50:
            # Pass 2: p2 -> p3 (0.35s)
            u = (t - 1.15) / 0.35
            bx, by = _lerp(t2, t3, u)
            by -= 22.0 * math.sin(math.pi * u)
        elif t < 1.70:
            # p3 catches for 0.20s and rises immediately
            bx, by = t3
        elif t < 2.10:
            # Shot from p3 to rim
            u = (t - 1.70) / 0.40
            bx, by = _lerp((t3[0], t3[1] - 20.0), (685.0, 282.0), u)
            by -= 25.0 * math.sin(math.pi * u)
        elif t < 2.55:
            # Drops through net
            dt = t - 2.10
            bx = 687.0
            by = 286.0 + 195.0 * dt
            if dt <= 0.30:
                net_flow[f] = 0.95
        else:
            bx, by = 690.0, 400.0

        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.80, interpolated=False
        )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.2, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("p1", "球员1", "#FF5A36"),
        PlayerInfo("p2", "球员2", "#3B82F6"),
        PlayerInfo("p3", "球员3", "#10B981"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 3.2, ["p1", "p2", "p3"])]

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        tracks, players, {1: "p1", 2: "p2", 3: "p3"}, games
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    assists = [e for e in res.events if e.type == "ASSIST"]

    assert len(scores) == 1, res.events
    assert scores[0].player_id == "p3", f"Expected p3 to score, got {scores[0]}"
    assert len(assists) == 1, res.events
    assert assists[0].player_id == "p2", f"Expected last passer p2 to get assist, got {assists[0]}"
    assert assists[0].linked_event_id == scores[0].id


def test_dynamic_rim_bbox_tracks_shifted_tripod_shot() -> None:
    """When tripod/zoom shifts the rim by (-50, +32) px mid-clip, per-frame raw_tracks.rim_bboxes
    allows a shot dropping through the shifted hoop to score cleanly (whereas static rim misses).
    """
    calib, _, _, _, _ = _build()
    # Use a realistic ~40px hoop bbox so a (-50, +32) px tripod shift moves completely outside static margin
    calib.rim_bbox = [670.0, 278.0, 710.0, 314.0]
    fps = 30.0
    total_f = int(3.8 * fps)

    static_rim = list(calib.rim_bbox)  # [670, 278, 710, 314]
    shifted_rim = [static_rim[0] - 50.0, static_rim[1] + 32.0, static_rim[2] - 50.0, static_rim[3] + 32.0]
    s_cx = 0.5 * (shifted_rim[0] + shifted_rim[2])  # 640.0

    box_p1 = [400.0, 385.0, 465.0, 545.0]
    t1 = _torso(box_p1)

    person_tracks: dict[int, list] = {1: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}
    rim_bboxes: dict[int, list[float]] = {}

    for f in range(total_f):
        t = f / fps
        rim_bboxes[f] = list(static_rim if t < 1.2 else shifted_rim)
        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )

        if t < 1.8:
            bx, by = t1
        elif t < 2.5:
            # Shot arcs cleanly to top of shifted rim (640, 305)
            u = (t - 1.8) / 0.7
            bx, by = _lerp((t1[0], t1[1] - 25.0), (s_cx, shifted_rim[1] + 2.0), u)
            by -= 95.0 * math.sin(math.pi * u)
        elif t < 3.1:
            # Drops through shifted rim/net (305 -> 405) with strong net flow
            dt = t - 2.5
            bx = s_cx
            by = (shifted_rim[1] + 2.0) + 185.0 * dt
            if dt <= 0.35:
                net_flow[f] = 1.1
        else:
            bx, by = s_cx, 440.0

        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.80, interpolated=False
        )

    players = [PlayerInfo("p1", "射手", "#FF5A36")]
    games = [GameSegment("game_1", 1, 0.0, 3.8, ["p1"])]

    # Without dynamic rim_bboxes, static rim ROI misses the shifted hoop (and measures empty air -> net_flow=0)
    tracks_static = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.8, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores={}, track_crops={},
    )
    res_static = BasketballAnalyticsEngine(calib).analyze(tracks_static, players, {1: "p1"}, games)
    assert len([e for e in res_static.events if e.type == "SCORE"]) == 0

    # With dynamic rim_bboxes tracking the (-50, +32) shift, the shot scores cleanly!
    tracks_dyn = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.8, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow,
        rim_bboxes=rim_bboxes, track_crops={},
    )
    res_dyn = BasketballAnalyticsEngine(calib).analyze(tracks_dyn, players, {1: "p1"}, games)
    scores = [e for e in res_dyn.events if e.type == "SCORE"]
    assert len(scores) == 1, res_dyn.events
    assert scores[0].player_id == "p1"


def test_net_swish_occlusion_confirms_made_shot_when_head_blocks_exit() -> None:
    """Play 1: ball enters rim top then disappears behind a player's head below the net while
    net_flow surges 1.5..2.5 for 6 frames -> confirms MADE (SCORE, no false REBOUND).
    Play 2: ball hits rim top and bounces high UP with low net_flow -> stays MISSED + REBOUND.
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(8.6 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_p1 = [860.0, 385.0, 925.0, 545.0]  # shooter
    box_p2 = [470.0, 395.0, 525.0, 535.0]  # rebounder
    t1, t2 = _torso(box_p1), _torso(box_p2)

    person_tracks: dict[int, list] = {1: [], 2: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )
        person_tracks[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=list(box_p2),
                conf=0.92, foot_px=(0.5 * (box_p2[0] + box_p2[2]), box_p2[3]), in_court=True,
            )
        )

        pos: tuple[float, float] | None
        # --- Play 1 (0.0 .. 3.5s): Head-occluded swish ---
        if t < 0.8:
            pos = t1
        elif t < 1.5:
            u = (t - 0.8) / 0.7
            bx, by = _lerp((t1[0], t1[1] - 25.0), (rim_cx, ry1 + 8.0), u)
            pos = (bx, by - 95.0 * math.sin(math.pi * u))
        elif t < 1.60:
            # Enters top of rim cylinder (3 frames: cy=279..290)
            u = (t - 1.5) / 0.10
            pos = (rim_cx, ry1 + 8.0 + 12.0 * u)
        elif t < 2.25:
            # Disappears behind player's head below net while net_flow surges 1.5..2.5 for 6+ frames
            pos = None
            if 1.60 <= t < 1.84:  # 7 frames @ 30fps
                net_flow[f] = 1.5 + 1.0 * math.sin(math.pi * (t - 1.60) / 0.24)
        elif t < 4.5:
            # Reset to p1 for Play 2
            pos = t1

        # --- Play 2 (4.5 .. 8.6s): Upward rim bounce miss with low flow -> p2 rebounds ---
        elif t < 5.2:
            u = (t - 4.5) / 0.7
            bx, by = _lerp((t1[0], t1[1] - 25.0), (rim_cx - 8.0, ry1 + 6.0), u)
            pos = (bx, by - 95.0 * math.sin(math.pi * u))
        elif t < 5.6:
            # Clanks off rim and bounces HIGH UP above rim with low net flow
            u = (t - 5.2) / 0.4
            pos = (rim_cx - 8.0 - 45.0 * u, ry1 + 6.0 - 65.0 * math.sin(math.pi * u))
            if u < 0.35:
                net_flow[f] = 0.28
        elif t < 6.4:
            # Descends toward rebounder p2
            u = (t - 5.6) / 0.8
            pos = _lerp((rim_cx - 53.0, ry1 + 6.0), t2, u)
        else:
            # p2 secures rebound cleanly (> 0.35s)
            pos = t2

        if pos is not None:
            bx, by = pos
            ball_dets[f] = SimpleNamespace(
                frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.80, interpolated=False
            )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=8.6, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("p1", "射手", "#FF5A36"),
        PlayerInfo("p2", "篮板手", "#3B82F6"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 8.6, ["p1", "p2"])]

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        tracks, players, {1: "p1", 2: "p2"}, games
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    rebounds = [e for e in res.events if e.type == "REBOUND"]

    assert len(scores) == 1, f"Expected exactly 1 head-occluded MADE shot, got {res.events}"
    assert scores[0].player_id == "p1"
    assert 1.5 <= scores[0].t <= 2.2
    assert len(rebounds) == 1, f"Expected 1 rebound from Play 2 miss only, got {res.events}"
    assert rebounds[0].player_id == "p2"
    assert rebounds[0].t >= 6.0


def test_net_exit_drop_confirms_made_shot_after_distractor_detour() -> None:
    """Verify Net-Exit Drop Confirmation:
    (a) Shooter releases, detector detours to a faraway distractor during rim entry, then ball
        emerges directly in the net-exit corridor falling straight down (9 frames, dy=120px,
        conf=0.91, net_flow=0.65) -> confirms MADE (SCORE, no false REBOUND).
    (b) Same drop with net_flow == 0.0 does NOT score.
    (c) Slanted bounce (|dx| > dy) with net_flow=0.65 does NOT score.
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(3.8 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_p1 = [420.0, 385.0, 485.0, 545.0]
    t1 = _torso(box_p1)

    def _run_case(flow_val: float, slanted: bool) -> list:
        person_tracks: dict[int, list] = {1: []}
        ball_dets: dict[int, SimpleNamespace] = {}
        net_flow: dict[int, float] = {}

        for f in range(total_f):
            t = f / fps
            person_tracks[1].append(
                SimpleNamespace(
                    track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                    conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
                )
            )
            if t < 0.70:
                bx, by, conf = t1[0], t1[1], 0.85
            elif t < 1.15:
                # Shot rises toward hoop
                u = (t - 0.70) / 0.45
                bx, by = _lerp((t1[0], t1[1] - 25.0), (rim_cx - 25.0, ry1 - 65.0), u)
                conf = 0.78
            elif t < 1.70:
                # 0.55s distractor detour (>0.45s crossing guard) so primary crossing cannot bridge rim entry
                bx, by, conf = 220.0, 410.0, 0.35
            elif t < 2.00:
                # 9 frames (0.30s @ 30fps) emerging inside net-exit corridor [ry2+6 .. ry2+126]
                u = (t - 1.70) / 0.30
                by = (ry2 + 6.0) + 120.0 * u
                bx = (rim_cx + 145.0 * u) if slanted else (rim_cx + 12.0 * u)
                conf = 0.91
                if u < 0.5 and flow_val > 0.0:
                    net_flow[f] = flow_val
            else:
                # Settled on floor near p1 (must NOT trigger a false REBOUND after MADE!)
                bx, by, conf = t1[0], t1[1], 0.80

            ball_dets[f] = SimpleNamespace(
                frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9],
                conf=conf, interpolated=False,
            )

        tracks = SimpleNamespace(
            fps=fps, width=1280, height=720, duration_sec=3.8, sampled_fps=fps,
            ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
        )
        players = [PlayerInfo("p1", "射手", "#FF5A36")]
        games = [GameSegment("game_1", 1, 0.0, 3.8, ["p1"])]
        return BasketballAnalyticsEngine(calib).analyze(tracks, players, {1: "p1"}, games).events

    # (a) Clean vertical net-exit drop + net_flow=0.65 -> MADE (SCORE p1, 0 REBOUND)
    evs_ok = _run_case(flow_val=0.65, slanted=False)
    scores_ok = [e for e in evs_ok if e.type == "SCORE"]
    rebs_ok = [e for e in evs_ok if e.type == "REBOUND"]
    assert len(scores_ok) == 1 and scores_ok[0].player_id == "p1", evs_ok
    assert 1.65 <= scores_ok[0].t <= 1.85, scores_ok
    assert rebs_ok == [], evs_ok

    # (b) Same drop with net_flow == 0.0 -> does NOT score
    evs_noflow = _run_case(flow_val=0.0, slanted=False)
    assert [e for e in evs_noflow if e.type == "SCORE"] == [], evs_noflow

    # (c) Slanted bounce (|dx|=145 > dy=120) even with net_flow=0.65 -> does NOT score
    evs_slanted = _run_case(flow_val=0.65, slanted=True)
    assert [e for e in evs_slanted if e.type == "SCORE"] == [], evs_slanted


def test_ballistic_flyover_rejected_as_shooter() -> None:
    """Ballistic Anti-Flyover Guard (Plays 2, 4, 5):
    Shooter p1 fires a fast airborne arc directly over bystander p2's head (bcy near y1 - 0.3*ph
    for multiple frames at >= 350 px/s with straight ballistic continuation) into the rim.
    - SCORE must go to true shooter p1 (NOT bystander p2!).
    - ASSIST must be empty (p1 must NOT be demoted to an assist on p2's hijacked score).
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(3.0 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_p1 = [940.0, 395.0, 1005.0, 555.0]  # true shooter on right wing
    box_p2 = [790.0, 380.0, 855.0, 540.0]   # standing bystander along flight line
    t1 = _torso(box_p1)

    person_tracks: dict[int, list] = {1: [], 2: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )
        person_tracks[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=list(box_p2),
                conf=0.92, foot_px=(0.5 * (box_p2[0] + box_p2[2]), box_p2[3]), in_court=True,
            )
        )

        if t < 0.70:
            bx, by = t1
        elif t < 1.50:
            # Fast straight ballistic arc (~400 px/s) flying right over bystander p2's head
            u = (t - 0.70) / 0.80
            bx, by = _lerp((t1[0], t1[1] - 32.0), (rim_cx, ry1 + 5.0), u)
            by -= 20.0 * math.sin(math.pi * u)
        elif t < 1.95:
            dt = t - 1.50
            bx = rim_cx
            by = (ry1 + 9.0) + 195.0 * dt
            if dt <= 0.30:
                net_flow[f] = 0.90
        else:
            bx, by = rim_cx, 405.0

        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
        )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.0, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("p1", "射手", "#FF5A36"),
        PlayerInfo("p2", "路人", "#3B82F6"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 3.0, ["p1", "p2"])]

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        tracks, players, {1: "p1", 2: "p2"}, games
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    assists = [e for e in res.events if e.type == "ASSIST"]

    assert len(scores) == 1, f"Expected 1 score, got {res.events}"
    assert scores[0].player_id == "p1", f"Bystander p2 hijacked SCORE from shooter p1: {res.events}"
    assert assists == [], f"Expected 0 assists (no swapped SCORE/ASSIST), got {res.events}"


def test_putback_after_rim_miss_has_zero_assist() -> None:
    """Putback / Rim-Bounce Zero-Assist Guard (Play 9):
    Player p1 shoots and misses off the rim; ball drops below the rim cylinder for >= 4 frames
    and player p2 rises for an immediate offensive-rebound putback score (~0.65s gap, total
    rim episode > 1.0s).
    - Long rim episode splits cleanly into [MISSED, MADE].
    - Credits REBOUND p2 and SCORE p2.
    - Credits ZERO ASSIST (p1's missed shot is NEVER an assist for p2's putback!).
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(3.8 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_p1 = [900.0, 390.0, 965.0, 550.0]  # initial shooter on right wing
    box_p2 = [625.0, 395.0, 685.0, 545.0]  # putback rebounder under basket
    t1, t2 = _torso(box_p1), _torso(box_p2)

    person_tracks: dict[int, list] = {1: [], 2: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )
        lift = 16.0 if 1.98 <= t <= 2.22 else 0.0
        b2 = [box_p2[0], box_p2[1] - lift, box_p2[2], box_p2[3] - lift]
        person_tracks[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=b2,
                conf=0.92, foot_px=(0.5 * (b2[0] + b2[2]), b2[3]), in_court=True,
            )
        )

        if t < 0.70:
            bx, by = t1
        elif t < 1.30:
            # p1 shoots toward rim
            u = (t - 0.70) / 0.60
            bx, by = _lerp((t1[0], t1[1] - 32.0), (rim_cx + 8.0, ry1 + 6.0), u)
            by -= 85.0 * math.sin(math.pi * u)
        elif t < 1.50:
            # Rim clank / bounce inside tight rim hit zone (MISSED)
            u = (t - 1.30) / 0.20
            bx = (rim_cx + 8.0) - 20.0 * u
            by = (ry1 + 6.0) - 22.0 * math.sin(math.pi * u) + 4.0 * u
            net_flow[f] = 0.30
        elif t < 1.75:
            # Ball drops clearly below rim cylinder (by > ry2 + 0.25*rh) down to p2
            u = (t - 1.50) / 0.25
            bx, by = _lerp((rim_cx - 12.0, ry1 + 10.0), t2, u)
        elif t < 2.00:
            # p2 secures rebound and gathers for putback
            u = (t - 1.75) / 0.25
            bx = t2[0] + 4.0 * u
            by = t2[1] - 12.0 * u
        elif t < 2.22:
            # p2 rises straight up for putback (vy < -40 px/s for >= 5 frames)
            u = (t - 2.00) / 0.22
            bx, by = _lerp((t2[0] + 4.0, t2[1] - 12.0), (rim_cx, ry1 + 6.0), u)
        elif t < 2.65:
            # Putback swishes cleanly through rim/net
            dt = t - 2.22
            bx = rim_cx
            by = (ry1 + 10.0) + 195.0 * dt
            if dt <= 0.30:
                net_flow[f] = 0.92
        else:
            bx, by = rim_cx, 405.0

        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
        )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.8, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("p1", "打铁手", "#FF5A36"),
        PlayerInfo("p2", "补篮手", "#3B82F6"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 3.8, ["p1", "p2"])]

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        tracks, players, {1: "p1", 2: "p2"}, games
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    rebounds = [e for e in res.events if e.type == "REBOUND"]
    assists = [e for e in res.events if e.type == "ASSIST"]

    assert len(scores) == 1 and scores[0].player_id == "p2", f"Expected putback SCORE p2, got {res.events}"
    assert len(rebounds) == 1 and rebounds[0].player_id == "p2", f"Expected offensive REBOUND p2, got {res.events}"
    assert assists == [], f"Putback after missed shot must have 0 ASSIST, got {res.events}"


def test_oblique_pass_beside_rim_preserves_assist() -> None:
    """Tightened MISSED Rim-Anchor Hit Zone (Play 6):
    Passer p1 throws an oblique cross-court pass that lingers 0.64..0.76 * rw to the right
    of a realistic small rim (with low net_flow=0.07) en route to p2, who catches and scores.
    - Pass passing beside the rim must NOT emit a phantom MISSED anchor or clip t_win_start.
    - Credits SCORE p2 + ASSIST p1 (and 0 REBOUND).
    """
    calib, _, _, _, _ = _build()
    # Realistic far-camera rim bbox (18x20px) where _in_rim_core's 14px floor covers 0.78*rw
    calib.rim_bbox = [681.0, 276.0, 699.0, 296.0]
    fps = 30.0
    total_f = int(3.4 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox
    rw = rx2 - rx1  # 18.0
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_p1 = [855.0, 385.0, 920.0, 545.0]  # passer on right wing
    box_p2 = [575.0, 405.0, 635.0, 545.0]  # scorer on left low post
    t1, t2 = _torso(box_p1), _torso(box_p2)

    person_tracks: dict[int, list] = {1: [], 2: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )
        person_tracks[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=list(box_p2),
                conf=0.92, foot_px=(0.5 * (box_p2[0] + box_p2[2]), box_p2[3]), in_court=True,
            )
        )

        if t < 0.70:
            bx, by = t1
        elif t < 0.95:
            # Pass rises from p1 toward right side of rim
            u = (t - 0.70) / 0.25
            bx, by = _lerp(t1, (rx2 + 0.76 * rw, ry1 + 6.0), u)
        elif t < 1.12:
            # Lingers 0.17s at 0.64..0.76 * rw beside rim (inside old rim_core floor, outside tight hit zone)
            u = (t - 0.95) / 0.17
            bx = rx2 + (0.76 - 0.12 * u) * rw
            by = ry1 + 6.0 + 7.0 * u
            net_flow[f] = 0.07
        elif t < 1.38:
            # Pass finishes descending to receiver p2
            u = (t - 1.12) / 0.26
            bx, by = _lerp((rx2 + 0.64 * rw, ry1 + 13.0), t2, u)
        elif t < 1.75:
            # p2 catches and gathers cleanly
            bx, by = t2
        elif t < 2.20:
            # p2 shoots clean jumper to rim
            u = (t - 1.75) / 0.45
            bx, by = _lerp((t2[0], t2[1] - 25.0), (rim_cx, ry1 - 4.0), u)
            by -= 85.0 * math.sin(math.pi * u)
        elif t < 2.55:
            # Swishes cleanly through rim/net
            dt = t - 2.20
            bx = rim_cx
            by = (ry1 - 2.0) + 190.0 * dt
            if dt <= 0.28:
                net_flow[f] = 0.90
        else:
            bx, by = rim_cx, 405.0

        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
        )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.4, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("p1", "传球手", "#FF5A36"),
        PlayerInfo("p2", "终结者", "#3B82F6"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 3.4, ["p1", "p2"])]

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        tracks, players, {1: "p1", 2: "p2"}, games
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    assists = [e for e in res.events if e.type == "ASSIST"]
    rebounds = [e for e in res.events if e.type == "REBOUND"]

    assert len(scores) == 1 and scores[0].player_id == "p2", f"Expected SCORE p2, got {res.events}"
    assert len(assists) == 1 and assists[0].player_id == "p1", f"Expected ASSIST p1 preserved, got {res.events}"
    assert assists[0].linked_event_id == scores[0].id
    assert rebounds == [], f"Expected 0 phantom rebounds from oblique pass, got {res.events}"


def test_horizontal_bullet_pass_across_rim_preserves_assist() -> None:
    """Horizontal Bullet Pass Guard (Play 6):
    A fast cross-court bullet pass (vx ~ -870 px/s, vy ~ +62 px/s, net_flow=1.05 from ball
    crossing the net ROI) flies directly in front of the rim bbox from p1 to p2, who catches
    and scores.
    - Must NOT emit a phantom MISSED anchor or abort assist tracing.
    - Credits SCORE p2 + ASSIST p1 and 0 REBOUND.
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(3.2 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_p1 = [890.0, 375.0, 950.0, 535.0]  # passer on right wing
    box_p2 = [490.0, 385.0, 550.0, 545.0]  # scorer on left wing
    t1, t2 = _torso(box_p1), _torso(box_p2)

    person_tracks: dict[int, list] = {1: [], 2: []}
    ball_dets: dict[int, SimpleNamespace] = {}
    net_flow: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        person_tracks[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )
        person_tracks[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=list(box_p2),
                conf=0.92, foot_px=(0.5 * (box_p2[0] + box_p2[2]), box_p2[3]), in_court=True,
            )
        )

        if t < 0.70:
            bx, by = t1
        elif t < 0.85:
            u = (t - 0.70) / 0.15
            bx, by = _lerp(t1, (880.0, 290.0), u)
        elif t < 1.30:
            # Fast purely horizontal pass (vx=-867 px/s, vy=+62 px/s) directly across rim ROI
            u = (t - 0.85) / 0.45
            bx, by = _lerp((880.0, 290.0), (490.0, 318.0), u)
            if rx1 - 20.0 <= bx <= rx2 + 20.0:
                net_flow[f] = 1.05
        elif t < 1.48:
            u = (t - 1.30) / 0.18
            bx, by = _lerp((490.0, 318.0), t2, u)
        elif t < 1.85:
            bx, by = t2
        elif t < 2.30:
            u = (t - 1.85) / 0.45
            bx, by = _lerp((t2[0], t2[1] - 25.0), (rim_cx, ry1 - 4.0), u)
            by -= 85.0 * math.sin(math.pi * u)
        elif t < 2.65:
            dt = t - 2.30
            bx = rim_cx
            by = (ry1 - 2.0) + 195.0 * dt
            if dt <= 0.28:
                net_flow[f] = 0.90
        else:
            bx, by = rim_cx, 405.0

        ball_dets[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
        )

    tracks = SimpleNamespace(
        fps=fps, width=1280, height=720, duration_sec=3.2, sampled_fps=fps,
        ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
    )
    players = [
        PlayerInfo("p1", "传球手", "#FF5A36"),
        PlayerInfo("p2", "终结者", "#3B82F6"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 3.2, ["p1", "p2"])]

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        tracks, players, {1: "p1", 2: "p2"}, games
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    assists = [e for e in res.events if e.type == "ASSIST"]
    rebounds = [e for e in res.events if e.type == "REBOUND"]

    assert len(scores) == 1 and scores[0].player_id == "p2", f"Expected SCORE p2, got {res.events}"
    assert len(assists) == 1 and assists[0].player_id == "p1", f"Expected ASSIST p1 preserved, got {res.events}"
    assert rebounds == [], f"Expected 0 phantom rebounds from horizontal pass, got {res.events}"


def test_ascending_putback_miss_and_unattached_teleport_distractor() -> None:
    """Verify two real-video edge cases (#139):
    (a) Ascending missed shot flying straight UP past the rim with high net_flow (1.95) before
        dropping to a putback must stay MISSED (NOT promoted to MADE by Net-Swish Occlusion!),
        yielding 1 SCORE (putback p2), 1 REBOUND (p2), 0 ASSIST.
    (b) Brief 2-frame unattached teleport-distractor detour onto bystander p2 (speed_out > 1000 px/s)
        must NOT hijack SCORE from true shooter p1.
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    # --- (a) Ascending first-half miss + high net_flow + putback ---
    total_a = int(3.6 * fps)
    box_p1 = [900.0, 390.0, 965.0, 550.0]
    box_p2 = [625.0, 395.0, 685.0, 545.0]
    t1, t2 = _torso(box_p1), _torso(box_p2)
    pt_a: dict[int, list] = {1: [], 2: []}
    bd_a: dict[int, SimpleNamespace] = {}
    nf_a: dict[int, float] = {}

    for f in range(total_a):
        t = f / fps
        pt_a[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )
        pt_a[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=list(box_p2),
                conf=0.92, foot_px=(0.5 * (box_p2[0] + box_p2[2]), box_p2[3]), in_court=True,
            )
        )
        if t < 0.70:
            bx, by = t1
        elif t < 1.15:
            u = (t - 0.70) / 0.45
            bx, by = _lerp((t1[0], t1[1] - 25.0), (rim_cx, ry2 - 4.0), u)
        elif t < 1.35:
            # Ascending straight UP past rim with huge net_flow surge (must NOT become MADE!)
            u = (t - 1.15) / 0.20
            bx = rim_cx
            by = (ry2 - 4.0) - 115.0 * u
            nf_a[f] = 1.95
        elif t < 1.70:
            u = (t - 1.35) / 0.35
            bx, by = _lerp((rim_cx, ry2 - 119.0), t2, u)
        elif t < 1.95:
            u = (t - 1.70) / 0.25
            bx, by = t2[0] + 4.0 * u, t2[1] - 10.0 * u
        elif t < 2.18:
            u = (t - 1.95) / 0.23
            bx, by = _lerp((t2[0] + 4.0, t2[1] - 10.0), (rim_cx, ry1 + 6.0), u)
        elif t < 2.60:
            dt = t - 2.18
            bx = rim_cx
            by = (ry1 + 10.0) + 195.0 * dt
            if dt <= 0.30:
                nf_a[f] = 0.92
        else:
            bx, by = rim_cx, 405.0
        bd_a[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
        )

    res_a = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        SimpleNamespace(
            fps=fps, width=1280, height=720, duration_sec=3.6, sampled_fps=fps,
            ball_dets=bd_a, person_tracks=pt_a, net_flow_scores=nf_a, track_crops={},
        ),
        [PlayerInfo("p1", "打铁手", "#FF5A36"), PlayerInfo("p2", "补篮手", "#3B82F6")],
        {1: "p1", 2: "p2"},
        [GameSegment("game_1", 1, 0.0, 3.6, ["p1", "p2"])],
    )
    scores_a = [e for e in res_a.events if e.type == "SCORE"]
    rebs_a = [e for e in res_a.events if e.type == "REBOUND"]
    assists_a = [e for e in res_a.events if e.type == "ASSIST"]
    assert len(scores_a) == 1 and scores_a[0].player_id == "p2", f"Expected only putback SCORE p2, got {res_a.events}"
    assert len(rebs_a) == 1 and rebs_a[0].player_id == "p2", f"Expected REBOUND p2, got {res_a.events}"
    assert assists_a == [], f"Expected 0 assists on putback, got {res_a.events}"

    # --- (b) Unattached 2-frame teleport-distractor detour onto bystander p2 ---
    total_b = int(2.8 * fps)
    box_s = [860.0, 390.0, 925.0, 550.0]  # true shooter p1
    box_d = [735.0, 340.0, 795.0, 490.0]  # distractor bystander p2 (clear of f=32)
    ts = _torso(box_s)
    pt_b: dict[int, list] = {1: [], 2: []}
    bd_b: dict[int, SimpleNamespace] = {}
    nf_b: dict[int, float] = {}

    for f in range(total_b):
        t = f / fps
        pt_b[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_s),
                conf=0.92, foot_px=(0.5 * (box_s[0] + box_s[2]), box_s[3]), in_court=True,
            )
        )
        pt_b[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=list(box_d),
                conf=0.92, foot_px=(0.5 * (box_d[0] + box_d[2]), box_d[3]), in_court=True,
            )
        )
        if f < 21:
            bx, by = ts
        elif f < 33:
            u = (f - 21) / 12.0
            bx, by = _lerp((ts[0], ts[1] - 32.0), (865.0, 350.0), u)
        elif f == 33:
            # Strictly 2-frame unattached detour into bystander p2 (~68.7px step, speed_in > 900 px/s)
            bx, by = 798.0, 365.0
        elif f == 34:
            bx, by = 765.0, 384.0
        elif f == 35:
            # Teleports back to real airborne ball (~70.3px step = ~2109 px/s, safely inside 75px gate)
            bx, by = 720.0, 330.0
        elif f < 44:
            u = (f - 35) / 9.0
            bx, by = _lerp((720.0, 330.0), (rim_cx, ry1 + 5.0), u)
        elif f < 57:
            dt = (f - 44) / fps
            bx = rim_cx
            by = (ry1 + 9.0) + 195.0 * dt
            if dt <= 0.28:
                nf_b[f] = 0.90
        else:
            bx, by = rim_cx, 405.0
        bd_b[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
        )

    res_b = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        SimpleNamespace(
            fps=fps, width=1280, height=720, duration_sec=2.8, sampled_fps=fps,
            ball_dets=bd_b, person_tracks=pt_b, net_flow_scores=nf_b, track_crops={},
        ),
        [PlayerInfo("p1", "真射手", "#FF5A36"), PlayerInfo("p2", "干扰路人", "#3B82F6")],
        {1: "p1", 2: "p2"},
        [GameSegment("game_1", 1, 0.0, 2.8, ["p1", "p2"])],
    )
    scores_b = [e for e in res_b.events if e.type == "SCORE"]
    assists_b = [e for e in res_b.events if e.type == "ASSIST"]
    assert len(scores_b) == 1 and scores_b[0].player_id == "p1", f"Teleport distractor hijacked SCORE: {res_b.events}"
    assert assists_b == [], f"Expected 0 assists on unassisted shot, got {res_b.events}"


def test_assist_ignores_shoe_distractor_bridges_gather_and_traces_pass_origin() -> None:
    """Verify Play 8 assist physics guards (#146):
    (a) Shoe-distractor + self-gather bridge: p1 passes to p2 (clean catch, att=1); during p2's
        gather the ball detours 0.33s onto p3's orange shoe at floor level (bcy > y1 + 0.76*ph)
        and teleports >300px back to p2 shooting -> must ignore p3's shoe, bridge p2's self-gather,
        and credit SCORE p2 + ASSIST p1 (NOT ASSIST p3!).
    (b) Mid-pass clip-start origin ray: clip starts mid-pass (0 frames of p1 in raw_owners) with
        a smooth incoming pass flight toward p2 -> must extrapolate backward along the pass ray
        onto p1's upper body and credit SCORE p2 + ASSIST p1 (conf=0.72).
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    # --- (a) Shoe distractor + self-gather bridge ---
    total_a = int(3.4 * fps)
    box_p1 = [960.0, 390.0, 1020.0, 550.0]  # true passer (29号)
    box_p2 = [510.0, 395.0, 570.0, 555.0]   # scorer (白衣20号)
    box_p3 = [830.0, 440.0, 895.0, 600.0]   # bystander with orange shoe at floor level (深蓝0号)
    t1, t2 = _torso(box_p1), _torso(box_p2)

    pt_a: dict[int, list] = {1: [], 2: [], 3: []}
    bd_a: dict[int, SimpleNamespace] = {}
    nf_a: dict[int, float] = {}

    for f in range(total_a):
        t = f / fps
        for tid, b in ((1, box_p1), (2, box_p2), (3, box_p3)):
            pt_a[tid].append(
                SimpleNamespace(
                    track_id=tid, frame_idx=f, t=t, bbox=list(b),
                    conf=0.92, foot_px=(0.5 * (b[0] + b[2]), b[3]), in_court=True,
                )
            )
        if t < 0.60:
            bx, by = t1
        elif t < 1.10:
            u = (t - 0.60) / 0.50
            bx, by = _lerp(t1, t2, u)
            by -= 25.0 * math.sin(math.pi * u)
        elif t < 1.40:
            # p2 catches cleanly (9 frames, att=1)
            bx, by = t2
        elif t < 1.73:
            # Detour 0.33s onto p3's orange shoe at floor level (bcy = y1 + 0.88*ph = 581)
            u = (t - 1.40) / 0.33
            bx = 858.0 + 10.0 * u
            by = 581.0
        elif t < 1.90:
            # Teleports ~340px back to p2 rising to shoot (moving >= 6px so ball cleaner switches back)
            u = (t - 1.73) / 0.17
            bx = t2[0] + 6.0 * u
            by = t2[1] - 28.0 * u
        elif t < 2.45:
            u = (t - 1.90) / 0.55
            bx, by = _lerp((t2[0] + 6.0, t2[1] - 32.0), (rim_cx, ry1 + 4.0), u)
            by -= 90.0 * math.sin(math.pi * u)
        elif t < 2.85:
            dt = t - 2.45
            bx = rim_cx
            by = (ry1 + 8.0) + 195.0 * dt
            if dt <= 0.28:
                nf_a[f] = 0.90
        else:
            bx, by = rim_cx, 405.0
        bd_a[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
        )

    res_a = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        SimpleNamespace(
            fps=fps, width=1280, height=720, duration_sec=3.4, sampled_fps=fps,
            ball_dets=bd_a, person_tracks=pt_a, net_flow_scores=nf_a, track_crops={},
        ),
        [
            PlayerInfo("p1", "29号", "#FF5A36"),
            PlayerInfo("p2", "白衣20号", "#3B82F6"),
            PlayerInfo("p3", "深蓝0号", "#10B981"),
        ],
        {1: "p1", 2: "p2", 3: "p3"},
        [GameSegment("game_1", 1, 0.0, 3.4, ["p1", "p2", "p3"])],
    )
    scores_a = [e for e in res_a.events if e.type == "SCORE"]
    assists_a = [e for e in res_a.events if e.type == "ASSIST"]
    assert len(scores_a) == 1 and scores_a[0].player_id == "p2", f"Expected SCORE p2, got {res_a.events}"
    assert len(assists_a) == 1 and assists_a[0].player_id == "p1", (
        f"Expected ASSIST p1 (ignoring p3 shoe distractor), got {res_a.events}"
    )

    # --- (b) Mid-pass clip-start origin ray back-projection (with pre-cut interpolated bridge & foreground passer) ---
    total_b = int(2.4 * fps)
    box_orig = [960.0, 345.0, 1040.0, 665.0]  # foreground passer p1 (ph=320, 18/320=0.056 >= 0.050, hands~(1000, 441))
    box_recv = [510.0, 395.0, 570.0, 555.0]   # scorer p2 (torso ~ (540, 462))
    box_side = [700.0, 470.0, 760.0, 630.0]   # unrelated player off the pass ray
    t_recv = _torso(box_recv)

    pt_b: dict[int, list] = {1: [], 2: [], 3: []}
    bd_b: dict[int, SimpleNamespace] = {}
    nf_b: dict[int, float] = {}

    for f in range(total_b):
        t = f / fps
        for tid, b in ((1, box_orig), (2, box_recv), (3, box_side)):
            pt_b[tid].append(
                SimpleNamespace(
                    track_id=tid, frame_idx=f, t=t, bbox=list(b),
                    conf=0.92, foot_px=(0.5 * (b[0] + b[2]), b[3]), in_court=True,
                )
            )
        interp_b = False
        if f < 3:
            # Pre-cut backward-going interpolated bridge (going RIGHT) that must be skipped
            bx, by = _lerp((775.0, 455.0), (850.0, 445.0), f / 2.0)
            interp_b = True
        elif t < 0.52:
            # Real pass starts mid-flight already 115px past p1's hands, flying smoothly LEFT to p2
            u = (t - 0.10) / 0.42
            bx, by = _lerp((885.0, 440.0), t_recv, u)
        elif t < 0.92:
            bx, by = t_recv
        elif t < 1.45:
            u = (t - 0.92) / 0.53
            bx, by = _lerp((t_recv[0], t_recv[1] - 25.0), (rim_cx, ry1 + 4.0), u)
            by -= 85.0 * math.sin(math.pi * u)
        elif t < 1.85:
            dt = t - 1.45
            bx = rim_cx
            by = (ry1 + 8.0) + 195.0 * dt
            if dt <= 0.28:
                nf_b[f] = 0.90
        else:
            bx, by = rim_cx, 405.0
        bd_b[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=interp_b
        )

    res_b = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        SimpleNamespace(
            fps=fps, width=1280, height=720, duration_sec=2.4, sampled_fps=fps,
            ball_dets=bd_b, person_tracks=pt_b, net_flow_scores=nf_b, track_crops={},
        ),
        [
            PlayerInfo("p1", "29号", "#FF5A36"),
            PlayerInfo("p2", "白衣20号", "#3B82F6"),
            PlayerInfo("p3", "旁观者", "#10B981"),
        ],
        {1: "p1", 2: "p2", 3: "p3"},
        [GameSegment("game_1", 1, 0.0, 2.4, ["p1", "p2", "p3"])],
    )
    scores_b = [e for e in res_b.events if e.type == "SCORE"]
    assists_b = [e for e in res_b.events if e.type == "ASSIST"]
    assert len(scores_b) == 1 and scores_b[0].player_id == "p2", f"Expected SCORE p2, got {res_b.events}"
    assert len(assists_b) == 1 and assists_b[0].player_id == "p1", (
        f"Expected mid-pass ray ASSIST p1, got {res_b.events}"
    )
    assert abs(assists_b[0].confidence - 0.72) <= 0.01, assists_b[0]


def test_jumping_layup_after_head_distractor_gap_credits_shooter_not_bystander() -> None:
    """Jumping Layup After Head-Distractor Gap (#173):
    Defender p1 stands at (860, 485) with a color-distractor ball stuck on their head for 20 frames,
    followed by 2 missing frames (None), then shooter p2 jumps upward +60px (y1: 450 -> 390) at
    (930, 385) releasing a layup upward cleanly into the rim.
    - _is_ballistic_flyover measures v_in at k_entry and recognizes the pre-gap emergence.
    - jumping_release allows the raised-hand layup release to confirm p2 (NOT walking back to p1!).
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(2.4 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_def = [830.0, 395.0, 890.0, 575.0]  # standing defender at (860, 485)
    pt: dict[int, list] = {1: [], 2: []}
    bd: dict[int, SimpleNamespace] = {}
    nf: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        pt[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_def),
                conf=0.92, foot_px=(860.0, 575.0), in_court=True,
            )
        )
        # Shooter p2 jumps upward +60px (y1: 450 -> 390) across f=19..25, then lands
        if f <= 18:
            jump_lift = 0.0
        elif f <= 22:
            jump_lift = 60.0 * ((f - 18) / 4.0)
        elif f <= 26:
            jump_lift = 60.0
        elif f <= 32:
            jump_lift = 60.0 * max(0.0, 1.0 - (f - 26) / 6.0)
        else:
            jump_lift = 0.0
        b_sh = [900.0, 450.0 - jump_lift, 960.0, 640.0 - jump_lift]
        pt[2].append(
            SimpleNamespace(
                track_id=2, frame_idx=f, t=t, bbox=b_sh,
                conf=0.92, foot_px=(930.0, b_sh[3]), in_court=True,
            )
        )

        pos: tuple[float, float] | None
        if f <= 19:
            # Color-distractor ball stuck on defender p1's head
            pos = (860.0, 405.0)
        elif f in (20, 21):
            # 2-frame cleaned gap before real ball emerges at jumping shooter's raised hand
            pos = None
        elif f == 22:
            pos = (930.0, 350.0)
        elif f == 23:
            pos = (918.0, 332.0)
        elif f == 24:
            pos = (902.0, 314.0)
        elif f == 25:
            pos = (884.0, 298.0)
        elif f < 36:
            u = (f - 25) / 11.0
            bx, by = _lerp((884.0, 298.0), (rim_cx, ry1 + 4.0), u)
            pos = (bx, by - 45.0 * math.sin(math.pi * u))
        elif f < 49:
            dt = (f - 36) / fps
            pos = (rim_cx, (ry1 + 8.0) + 195.0 * dt)
            if dt <= 0.28:
                nf[f] = 0.90
        else:
            pos = (rim_cx, 405.0)

        if pos is not None:
            bx, by = pos
            bd[f] = SimpleNamespace(
                frame_idx=f, t=t, bbox=[bx - 9, by - 9, bx + 9, by + 9], conf=0.85, interpolated=False
            )

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        SimpleNamespace(
            fps=fps, width=1280, height=720, duration_sec=2.4, sampled_fps=fps,
            ball_dets=bd, person_tracks=pt, net_flow_scores=nf, track_crops={},
        ),
        [
            PlayerInfo("p1", "防守人", "#3B82F6"),
            PlayerInfo("p2", "跳投上篮", "#FF5A36"),
        ],
        {1: "p1", 2: "p2"},
        [GameSegment("game_1", 1, 0.0, 2.4, ["p1", "p2"])],
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    assert len(scores) == 1, f"Expected 1 score, got {res.events}"
    assert scores[0].player_id == "p2", f"Defender p1 hijacked jumping layup SCORE from p2: {res.events}"


def test_shot_origin_ray_recovers_jump_shooter_across_shoe_teleport_distractor() -> None:
    """Shot-Origin Ray Back-Projection Across Pre-Shot Shoe Teleport (#179):
    Passer p1 drives & passes at t=2.3..2.6s -> Shooter p2 catches at t=2.60..2.73s ->
    red-shoe color distractor hijacks ball at (1330, 635) during t=2.75..3.30s ->
    ~410 px teleport to clean rising jump shot at (1035.6, 355.2) (conf=0.90, vy=-380)
    0.06s after p2 was last detected at [1003, 375, 1080, 616] -> swishes around t=4.3s.
    - _trace_shot_origin_ray must recover SCORE = p2 across the 410 px teleport.
    - _trace_assist_backward must bridge p2's shoe-distractor gap and credit ASSIST = p1.
    """
    calib, _, _, _, _ = _build()
    fps = 30.0
    total_f = int(5.0 * fps)
    rx1, ry1, rx2, ry2 = calib.rim_bbox  # [658, 271, 722, 339]
    rim_cx = 0.5 * (rx1 + rx2)  # 690.0

    box_p1 = [780.0, 390.0, 845.0, 565.0]    # passer p1
    box_p2 = [1003.0, 375.0, 1080.0, 616.0]  # jump shooter p2 (ph=241)
    box_p3 = [1195.0, 465.0, 1265.0, 650.0]  # bystander wearing red shoe at y=635 (inside 1280w)
    t1, t2 = _torso(box_p1), _torso(box_p2)

    pt: dict[int, list] = {1: [], 2: [], 3: []}
    bd: dict[int, SimpleNamespace] = {}
    nf: dict[int, float] = {}

    for f in range(total_f):
        t = f / fps
        pt[1].append(
            SimpleNamespace(
                track_id=1, frame_idx=f, t=t, bbox=list(box_p1),
                conf=0.92, foot_px=(0.5 * (box_p1[0] + box_p1[2]), box_p1[3]), in_court=True,
            )
        )
        # Shooter p2 last detected at t=3.27s (0.06s before clean shot arc appears at t=3.33s),
        # so p2 is strictly absent during the airborne arc and must be recovered by shot-origin ray.
        if t <= 3.28:
            pt[2].append(
                SimpleNamespace(
                    track_id=2, frame_idx=f, t=t, bbox=list(box_p2),
                    conf=0.92, foot_px=(0.5 * (box_p2[0] + box_p2[2]), box_p2[3]), in_court=True,
                )
            )
        pt[3].append(
            SimpleNamespace(
                track_id=3, frame_idx=f, t=t, bbox=list(box_p3),
                conf=0.92, foot_px=(0.5 * (box_p3[0] + box_p3[2]), box_p3[3]), in_court=True,
            )
        )

        conf = 0.88
        if t < 2.30:
            bx, by = t1
        elif t < 2.60:
            u = (t - 2.30) / 0.30
            bx, by = _lerp(t1, t2, u)
            by -= 22.0 * math.sin(math.pi * u)
        elif t < 2.75:
            # p2 catches cleanly (att=1)
            bx, by = t2
        elif t < 3.33:
            # Red-shoe distractor hijacks ball at floor level (y=635) on p3's shoe (~345px away)
            u = (t - 2.75) / 0.58
            bx = 1228.0 + 11.0 * u
            by = 635.0
            conf = 0.62
        elif t < 4.23:
            # ~410 px teleport to clean rising parabolic jump shot arc (conf=0.90, vy=-380)
            tau = t - 3.33
            bx = 1035.6 - 384.0 * tau
            by = 355.2 - 380.0 * tau + 0.5 * 646.4 * (tau * tau)
            conf = 0.90
        elif t < 4.60:
            dt_s = t - 4.23
            bx = rim_cx
            by = (ry1 + 8.0) + 195.0 * dt_s
            if dt_s <= 0.28:
                nf[f] = 0.90
            conf = 0.90
        else:
            bx, by = rim_cx, 405.0

        bd[f] = SimpleNamespace(
            frame_idx=f, t=t, bbox=[bx - 10.0, by - 10.0, bx + 10.0, by + 10.0],
            conf=conf, interpolated=False,
        )

    res = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup").analyze(
        SimpleNamespace(
            fps=fps, width=1280, height=720, duration_sec=5.0, sampled_fps=fps,
            ball_dets=bd, person_tracks=pt, net_flow_scores=nf, track_crops={},
        ),
        [
            PlayerInfo("p1", "传球手", "#3B82F6"),
            PlayerInfo("p2", "跳投手", "#FF5A36"),
            PlayerInfo("p3", "红鞋路人", "#10B981"),
        ],
        {1: "p1", 2: "p2", 3: "p3"},
        [GameSegment("game_1", 1, 0.0, 5.0, ["p1", "p2", "p3"])],
    )
    scores = [e for e in res.events if e.type == "SCORE"]
    assists = [e for e in res.events if e.type == "ASSIST"]

    assert len(scores) == 1, f"Expected 1 score, got {res.events}"
    assert scores[0].player_id == "p2", f"Expected jump shooter p2 to score, got {res.events}"
    assert len(assists) == 1, f"Expected 1 assist, got {res.events}"
    assert assists[0].player_id == "p1", f"Expected passer p1 to get assist, got {res.events}"
    assert assists[0].linked_event_id == scores[0].id













