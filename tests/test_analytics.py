"""Unit and integration tests for calibration, 2D smoothing, anti-drift ball mapping,
event state machine, scoring rules, and stats aggregation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from basketball_maker.analytics import (
    AnalyticsConfig,
    BasketballAnalyticsEngine,
    OneEuroFilter,
    OneEuroFilter2D,
    aggregate_stats,
    compute_live_stats_at,
    interpolate_ball_pass,
    interpolate_ball_shot,
    is_three_pointer,
    project_ball_loose,
    project_ball_possession,
    score_points_for_shot,
)
from basketball_maker.calibration import (
    FIBA_COURT_SIZE_M,
    FIBA_LANDMARKS_M,
    FIBA_RIM_NORM,
    compute_homography,
    court_to_pixel,
    default_calibration,
    project_point,
    project_point_meters,
)
from basketball_maker.detector_tracker import RawBallDet, RawPersonTrack, RawVideoTracks
from basketball_maker.schema import AnalysisResult, GameEvent, GameSegment, PlayerInfo


def test_court_calibration_homography_roundtrip() -> None:
    calib = default_calibration(1280, 720)
    assert len(calib.homography) == 3 and len(calib.homography[0]) == 3
    assert calib.rim_court_xy == pytest.approx(FIBA_RIM_NORM, abs=1e-4)

    # Every calibration anchor pixel maps back to its exact meter coordinates
    for px, expected_m in zip(calib.court_points_px, calib.court_points_m):
        xm, ym = project_point_meters(calib.homography, px[0], px[1])
        assert xm == pytest.approx(expected_m[0], abs=1e-2)
        assert ym == pytest.approx(expected_m[1], abs=1e-2)

        xn, yn = project_point(calib.homography, px[0], px[1], FIBA_COURT_SIZE_M)
        assert xn == pytest.approx(expected_m[0] / 15.0, abs=1e-3)
        assert yn == pytest.approx(expected_m[1] / 14.0, abs=1e-3)

    # Inverse projection check on free-throw center
    ft_m = FIBA_LANDMARKS_M["ft_center"]
    u, v = court_to_pixel(calib.homography, ft_m[0], ft_m[1])
    xm2, ym2 = project_point_meters(calib.homography, u, v)
    assert xm2 == pytest.approx(ft_m[0], abs=1e-2)
    assert ym2 == pytest.approx(ft_m[1], abs=1e-2)

    # Custom 6-point homography
    pts_m = [
        [0.0, 0.0],
        [15.0, 0.0],
        [9.95, 5.8],
        [5.05, 5.8],
        [5.05, 0.0],
        [9.95, 0.0],
    ]
    pts_px = [list(court_to_pixel(calib.homography, m[0], m[1])) for m in pts_m]
    H2 = compute_homography(pts_px, pts_m)
    for px, m in zip(pts_px, pts_m):
        xm3, ym3 = project_point_meters(H2, px[0], px[1])
        assert xm3 == pytest.approx(m[0], abs=1e-2)
        assert ym3 == pytest.approx(m[1], abs=1e-2)


def test_one_euro_filter_reduces_jitter_and_tracks_motion() -> None:
    rng = np.random.default_rng(42)
    flt = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    raw_vals = 0.5 + rng.normal(0.0, 0.04, size=60)
    filtered = [flt(val, i / 15.0) for i, val in enumerate(raw_vals)]

    raw_std = float(np.std(raw_vals[10:]))
    flt_std = float(np.std(filtered[10:]))
    assert flt_std < raw_std * 0.65

    # Reset and verify 2D filter tracks linear motion smoothly
    f2d = OneEuroFilter2D(min_cutoff=1.5, beta=0.2, d_cutoff=1.0)
    last_xy = (0.0, 0.0)
    for i in range(30):
        t = i / 15.0
        last_xy = f2d(0.2 + 0.015 * i, 0.3 + 0.01 * i, t)
    assert last_xy[0] == pytest.approx(0.2 + 0.015 * 29, abs=0.06)
    assert last_xy[1] == pytest.approx(0.3 + 0.01 * 29, abs=0.06)


def test_airborne_ball_anti_drift_interpolation() -> None:
    rim = (0.5, 0.1125)

    # Possession: stays near owner with low h in [0.05, 0.25]
    bx, by, bh = project_ball_possession((0.35, 0.50), rim, t=1.25)
    assert math.hypot(bx - 0.35, by - 0.50) <= 0.03
    assert 0.05 <= bh <= 0.25

    # Pass: linear 2D interpolation with parabolic height peaking at u=0.5
    p_start = (0.20, 0.55)
    p_end = (0.80, 0.45)
    x0, y0, h0 = interpolate_ball_pass(p_start, p_end, 0.0)
    xm, ym, hm = interpolate_ball_pass(p_start, p_end, 0.5, peak_h=0.48)
    x1, y1, h1 = interpolate_ball_pass(p_start, p_end, 1.0)
    assert (x0, y0) == pytest.approx(p_start, abs=1e-4)
    assert (x1, y1) == pytest.approx(p_end, abs=1e-4)
    assert (xm, ym) == pytest.approx((0.50, 0.50), abs=1e-4)
    assert hm > h0 and hm > h1 and hm == pytest.approx(0.48, abs=1e-3)

    # Shot: linear 2D toward rim_court_xy with high parabolic h up to 1.0 (no baseline overshoot!)
    shooter = (0.75, 0.62)
    samples = [interpolate_ball_shot(shooter, rim, u / 10.0, peak_h=1.0) for u in range(11)]
    for u_idx, (sx, sy, sh) in enumerate(samples):
        u = u_idx / 10.0
        assert sx == pytest.approx(shooter[0] + (rim[0] - shooter[0]) * u, abs=1e-4)
        assert sy == pytest.approx(shooter[1] + (rim[1] - shooter[1]) * u, abs=1e-4)
        assert sy >= rim[1] - 1e-4  # never drifts behind baseline
        assert 0.0 <= sh <= 1.0
    assert samples[5][2] > 0.85

    # Loose/Rim fallback clamps cleanly
    lx, ly, lh = project_ball_loose(None, (0.4, 0.3), rim, near_rim=True)
    assert 0.02 <= lx <= 0.98 and 0.02 <= ly <= 0.98 and lh > 0.3


def test_scoring_rules_pickup_and_fiba() -> None:
    rim = FIBA_RIM_NORM  # [0.5, 0.1125] -> (7.5m, 1.575m)
    # Paint shot: (7.5m, 3.0m) -> 1.425m from rim (inside arc)
    inside_xy = [7.5 / 15.0, 3.0 / 14.0]
    # Top-of-key 3pt shot: (7.5m, 9.0m) -> 7.425m from rim (beyond 6.75m arc)
    outside_xy = [7.5 / 15.0, 9.0 / 14.0]
    # Corner 3pt shot: (0.7m, 2.0m) -> |x - 7.5| = 6.8m >= 6.60m, y <= 2.99m
    corner_3_xy = [0.7 / 15.0, 2.0 / 14.0]

    assert not is_three_pointer(inside_xy, rim)
    assert is_three_pointer(outside_xy, rim)
    assert is_three_pointer(corner_3_xy, rim)

    assert score_points_for_shot(inside_xy, rim, "1_2_pickup") == (1, False)
    assert score_points_for_shot(outside_xy, rim, "1_2_pickup") == (2, True)
    assert score_points_for_shot(corner_3_xy, rim, "1_2_pickup") == (2, True)

    assert score_points_for_shot(inside_xy, rim, "2_3_fiba") == (2, False)
    assert score_points_for_shot(outside_xy, rim, "2_3_fiba") == (3, True)
    assert score_points_for_shot(corner_3_xy, rim, "2_3_fiba") == (3, True)


def _build_state_machine_raw_tracks(calib) -> tuple[RawVideoTracks, list[PlayerInfo], dict[int, str], list[GameSegment]]:
    """Build synthetic RawVideoTracks containing:
    1) Game 1 (0..10s): p1 passes to p2 outside 3pt arc -> p2 shoots & makes (SCORE + ASSIST)
    2) Game 2 (10..20s): p2 shoots & misses off rim -> p3 secures rebound >= 0.35s (REBOUND)
    """
    fps = 15.0
    total_frames = 300  # 20 seconds @ 15Hz
    rx1, ry1, rx2, ry2 = calib.rim_bbox
    rim_cx = 0.5 * (rx1 + rx2)
    rim_cy = 0.5 * (ry1 + ry2)

    # Fixed player ground positions in meters
    p1_m = (4.0, 8.5)
    p2_m = (10.5, 8.5)  # ~7.55m from rim -> outside 3pt arc
    p3_m = (7.2, 3.2)   # near paint for rebound

    p1_foot = court_to_pixel(calib.homography, *p1_m)
    p2_foot = court_to_pixel(calib.homography, *p2_m)
    p3_foot = court_to_pixel(calib.homography, *p3_m)

    def _pbox(foot: tuple[float, float], w: float = 54.0, h: float = 140.0) -> list[float]:
        fx, fy = foot
        return [fx - 0.5 * w, fy - h, fx + 0.5 * w, fy]

    def _torso(foot: tuple[float, float], h: float = 140.0) -> tuple[float, float]:
        return (foot[0], foot[1] - 0.58 * h)

    def _bbox_around(cx: float, cy: float, r: float = 10.0) -> list[float]:
        return [cx - r, cy - r, cx + r, cy + r]

    p1_t = _torso(p1_foot)
    p2_t = _torso(p2_foot)
    p3_t = _torso(p3_foot)

    person_tracks: dict[int, list[RawPersonTrack]] = {1: [], 2: [], 3: []}
    ball_dets: dict[int, RawBallDet] = {}
    net_flow_scores: dict[int, float] = {}

    for f in range(total_frames):
        t = f / fps
        person_tracks[1].append(RawPersonTrack(1, f, t, _pbox(p1_foot), 0.95, p1_foot, True))
        person_tracks[2].append(RawPersonTrack(2, f, t, _pbox(p2_foot), 0.95, p2_foot, True))
        person_tracks[3].append(RawPersonTrack(3, f, t, _pbox(p3_foot), 0.95, p3_foot, True))

        # --- Sequence 1 (Game 1): Pass p1 -> p2, then p2 makes 3pt shot ---
        if 0.0 <= t < 1.2:
            # p1 holds ball
            bx, by = p1_t
        elif 1.2 <= t < 2.0:
            # Pass in flight p1 -> p2
            u = (t - 1.2) / 0.8
            bx = p1_t[0] + (p2_t[0] - p1_t[0]) * u
            by = p1_t[1] + (p2_t[1] - p1_t[1]) * u - 35.0 * math.sin(math.pi * u)
        elif 2.0 <= t < 3.0:
            # p2 catches and holds (< 3.0s)
            bx, by = p2_t
        elif 3.0 <= t < 4.0:
            # Shot flight from p2 toward above rim
            u = (t - 3.0) / 1.0
            start_x, start_y = p2_t[0], p2_t[1] - 35.0
            end_x, end_y = rim_cx, ry1 - 12.0
            bx = start_x + (end_x - start_x) * u
            by = start_y + (end_y - start_y) * u - 140.0 * math.sin(math.pi * u)
        elif 4.0 <= t < 4.45:
            # Crosses upper-to-lower rim plane inside rim X-bounds + high net flow
            u = (t - 4.0) / 0.45
            bx = rim_cx
            by = (ry1 - 10.0) + u * ((ry2 - ry1) + 55.0)
            net_flow_scores[f] = 0.85
        elif 4.45 <= t < 10.5:
            # Dead ball / idle
            bx, by = rim_cx, ry2 + 95.0

        # --- Sequence 2 (Game 2): p2 shoots, misses off rim, p3 rebounds ---
        elif 10.5 <= t < 11.8:
            # p2 establishes possession
            bx, by = p2_t
        elif 11.8 <= t < 12.8:
            # Shot flight toward rim edge
            u = (t - 11.8) / 1.0
            start_x, start_y = p2_t[0], p2_t[1] - 35.0
            end_x, end_y = rx2 + 12.0, ry1 - 4.0
            bx = start_x + (end_x - start_x) * u
            by = start_y + (end_y - start_y) * u - 130.0 * math.sin(math.pi * u)
        elif 12.8 <= t < 13.3:
            # Clanks off rim & bounces UP/away (never crosses down inside rim)
            u = (t - 12.8) / 0.5
            bx = rx2 + 12.0 + 35.0 * u
            by = ry1 - 4.0 - 40.0 * math.sin(math.pi * u)
        elif 13.3 <= t < 14.1:
            # Ball descends to p3 in the paint
            u = (t - 13.3) / 0.8
            bx = (rx2 + 47.0) + (p3_t[0] - (rx2 + 47.0)) * u
            by = (ry1 - 4.0) + (p3_t[1] - (ry1 - 4.0)) * u
        else:
            # p3 holds rebound cleanly for > 0.35s
            bx, by = p3_t

        ball_dets[f] = RawBallDet(frame_idx=f, t=t, bbox=_bbox_around(bx, by), conf=0.92)

    tracks = RawVideoTracks(
        fps=fps,
        width=calib.image_width,
        height=calib.image_height,
        duration_sec=20.0,
        sampled_fps=fps,
        ball_dets=ball_dets,
        person_tracks=person_tracks,
        net_flow_scores=net_flow_scores,
        track_crops={},
    )
    players = [
        PlayerInfo(id="p1", name="小王", color="#FF5252"),
        PlayerInfo(id="p2", name="老张", color="#29B6F6"),
        PlayerInfo(id="p3", name="阿杰", color="#66BB6A"),
    ]
    track_to_player = {1: "p1", 2: "p2", 3: "p3"}
    games = [
        GameSegment(game_id="game_1", index=1, start_sec=0.0, end_sec=10.0, roster=["p1", "p2", "p3"]),
        GameSegment(game_id="game_2", index=2, start_sec=10.0, end_sec=20.0, roster=["p1", "p2", "p3"]),
    ]
    return tracks, players, track_to_player, games


@pytest.mark.parametrize("rule,expected_pts", [("1_2_pickup", 2), ("2_3_fiba", 3)])
def test_state_machine_score_assist_rebound_and_rules(rule: str, expected_pts: int) -> None:
    calib = default_calibration(1280, 720)
    tracks, players, track_to_player, games = _build_state_machine_raw_tracks(calib)

    engine = BasketballAnalyticsEngine(calibration=calib, scoring_rule=rule, config=AnalyticsConfig())
    result = engine.analyze(tracks, players, track_to_player, games, video_path="synthetic.mp4")

    assert isinstance(result, AnalysisResult)
    assert len(result.frames) == 300

    scores = [e for e in result.events if e.type == "SCORE"]
    assists = [e for e in result.events if e.type == "ASSIST"]
    rebounds = [e for e in result.events if e.type == "REBOUND"]

    assert len(scores) == 1
    assert scores[0].player_id == "p2"
    assert scores[0].game_id == "game_1"
    assert scores[0].points == expected_pts

    assert len(assists) == 1
    assert assists[0].player_id == "p1"
    assert assists[0].linked_event_id == scores[0].id
    assert 0.65 <= assists[0].confidence <= 0.95

    assert len(rebounds) == 1
    assert rebounds[0].player_id == "p3"
    assert rebounds[0].game_id == "game_2"

    # Anti-drift check: SHOT frames never drift above rim_court_xy[1] toward negative y
    shot_frames = [fr for fr in result.frames if fr.ball and fr.ball.state == "SHOT"]
    assert len(shot_frames) > 0
    for fr in shot_frames:
        assert 0.01 <= fr.ball.x <= 0.99
        assert fr.ball.y >= calib.rim_court_xy[1] - 0.02

    # Check per-game & total stats
    assert result.game_stats["game_1"]["p2"].points == expected_pts
    assert result.game_stats["game_1"]["p1"].assists == 1
    assert result.game_stats["game_1"]["p3"].rebounds == 0
    assert result.game_stats["game_2"]["p3"].rebounds == 1
    assert result.total_stats["p2"].points == expected_pts
    assert result.total_stats["p1"].assists == 1
    assert result.total_stats["p3"].rebounds == 1

    # Serialization roundtrip check
    roundtripped = AnalysisResult.from_dict(result.to_dict())
    assert roundtripped.total_stats["p2"].points == expected_pts
    assert len(roundtripped.events) == len(result.events)


def test_aggregate_and_live_stats_at() -> None:
    players = [
        PlayerInfo("p1", "小王", "#FF5252"),
        PlayerInfo("p2", "老张", "#29B6F6"),
        PlayerInfo("p3", "陈哥", "#66BB6A"),
    ]
    games = [
        GameSegment("game_1", 1, 0.0, 12.0, ["p1", "p2"]),
        GameSegment("game_2", 2, 12.0, 24.0, ["p1", "p3"]),
    ]
    events = [
        GameEvent("e1", "game_1", 4.0, "SCORE", "p1", points=2),
        GameEvent("e2", "game_1", 4.0, "ASSIST", "p2", linked_event_id="e1"),
        GameEvent("e3", "game_2", 16.0, "REBOUND", "p3"),
        GameEvent("e4", "game_2", 18.0, "SCORE", "p1", points=1),
    ]

    game_stats, total_stats = aggregate_stats(games, players, events)
    assert game_stats["game_1"]["p1"].points == 2
    assert game_stats["game_1"]["p2"].assists == 1
    assert game_stats["game_2"]["p1"].points == 1
    assert game_stats["game_2"]["p3"].rebounds == 1
    assert total_stats["p1"].points == 3
    assert total_stats["p2"].assists == 1
    assert total_stats["p3"].rebounds == 1

    # Live stats at t=5.0s should only reflect game_1 events
    g_live, t_live = compute_live_stats_at(events, games, players, t=5.0, current_game_id="game_1")
    assert g_live["p1"].points == 2
    assert t_live["p1"].points == 2
    assert t_live["p3"].rebounds == 0

    # Live stats at t=17.0s should reflect e1, e2, e3 but not e4
    g_live2, t_live2 = compute_live_stats_at(events, games, players, t=17.0, current_game_id="game_2")
    assert g_live2["p3"].rebounds == 1
    assert g_live2["p1"].points == 0
    assert t_live2["p1"].points == 2


def test_occlusion_interpolation_blocks_scene_jump_cut_ghosts() -> None:
    """Scene jump-cut where all raw track_ids replace must reset filters/last_seen and
    split occlusion segments so a player who has not entered the new scene yet NEVER
    glides across the empty court as an interpolated ghost."""
    calib = default_calibration(1280, 720)
    fps = 15.0
    total_f = 75  # 5.0s; scene cut at f=30 (t=2.0s)

    def _pbox(foot: tuple[float, float], w: float = 54.0, h: float = 140.0) -> list[float]:
        return [foot[0] - 0.5 * w, foot[1] - h, foot[0] + 0.5 * w, foot[1]]

    f1_pre = court_to_pixel(calib.homography, 10.0, 6.5)
    f2_pre = court_to_pixel(calib.homography, 5.5, 5.5)
    f3_pre = court_to_pixel(calib.homography, 8.0, 8.0)

    # Even if p1 reappears nearby in Scene 2 (small displacement, dt_gap=1.67s <= 2.5s),
    # the scene jump-cut at f=30 MUST prevent any ghost interpolation during f=30..53!
    f1_post = court_to_pixel(calib.homography, 9.0, 6.5)
    f2_post = court_to_pixel(calib.homography, 6.5, 6.0)
    f3_post = court_to_pixel(calib.homography, 7.5, 4.5)

    person_tracks: dict[int, list[RawPersonTrack]] = {
        1: [], 2: [], 3: [],
        101: [], 102: [], 103: [],
    }
    for f in range(total_f):
        t = f / fps
        if f < 30:
            person_tracks[1].append(RawPersonTrack(1, f, t, _pbox(f1_pre), 0.94, f1_pre, True))
            person_tracks[2].append(RawPersonTrack(2, f, t, _pbox(f2_pre), 0.94, f2_pre, True))
            person_tracks[3].append(RawPersonTrack(3, f, t, _pbox(f3_pre), 0.94, f3_pre, True))
        else:
            # New scene track IDs (100% replaced at f=30); p1 doesn't enter until f=54 (t=3.6s)
            if f >= 54:
                person_tracks[101].append(RawPersonTrack(101, f, t, _pbox(f1_post), 0.94, f1_post, True))
            person_tracks[102].append(RawPersonTrack(102, f, t, _pbox(f2_post), 0.94, f2_post, True))
            person_tracks[103].append(RawPersonTrack(103, f, t, _pbox(f3_post), 0.94, f3_post, True))

    tracks = RawVideoTracks(
        fps=fps,
        width=1280,
        height=720,
        duration_sec=5.0,
        sampled_fps=fps,
        ball_dets={},
        person_tracks=person_tracks,
        net_flow_scores={},
        track_crops={},
    )
    players = [
        PlayerInfo("p1", "29号", "#FF5252"),
        PlayerInfo("p2", "队友A", "#29B6F6"),
        PlayerInfo("p3", "队友B", "#66BB6A"),
    ]
    t2p = {1: "p1", 2: "p2", 3: "p3", 101: "p1", 102: "p2", 103: "p3"}
    games = [GameSegment("game_1", 1, 0.0, 5.0, ["p1", "p2", "p3"])]

    res = BasketballAnalyticsEngine(calib).analyze(tracks, players, t2p, games)
    assert len(res.frames) == total_f

    for f_idx, fr in enumerate(res.frames):
        ids = {p.id for p in fr.players}
        if f_idx < 30:
            assert "p1" in ids, f"p1 missing before cut at f={f_idx}"
        elif 30 <= f_idx <= 53:
            assert "p1" not in ids, f"Ghost p1 bridged across scene jump-cut at f={f_idx} (t={fr.t:.2f}s)"
        else:
            assert "p1" in ids, f"p1 missing after entering new scene at f={f_idx}"


def test_occlusion_interpolation_blocks_screen_edge_and_cross_court_teleport() -> None:
    """Off-camera screen-edge exit/re-entry and physically impossible cross-court teleports
    must NOT be bridged into gliding ghosts within the same scene."""
    calib = default_calibration(1280, 720)
    fps = 15.0
    total_f = 75  # 5.0s continuous scene

    def _pbox(foot: tuple[float, float], w: float = 54.0, h: float = 140.0) -> list[float]:
        return [foot[0] - 0.5 * w, foot[1] - h, foot[0] + 0.5 * w, foot[1]]

    anchor_f = court_to_pixel(calib.homography, 7.5, 7.0)
    tp_left = court_to_pixel(calib.homography, 2.5, 6.0)
    tp_right = court_to_pixel(calib.homography, 12.5, 6.0)

    person_tracks: dict[int, list[RawPersonTrack]] = {1: [], 2: [], 4: []}
    for f in range(total_f):
        t = f / fps
        person_tracks[2].append(RawPersonTrack(2, f, t, _pbox(anchor_f), 0.94, anchor_f, True))

        # p1 exits via left screen edge (x1=0.0) at f=19, off-camera f=20..40 (1.4s), re-enters at f=41
        if f <= 19:
            x1 = max(0.0, (19 - f) * 4.0)
            person_tracks[1].append(RawPersonTrack(1, f, t, [x1, 360.0, x1 + 56.0, 500.0], 0.92, (x1 + 28.0, 500.0), True))
        elif f >= 41:
            x1 = max(0.0, (f - 41) * 4.0)
            person_tracks[1].append(RawPersonTrack(1, f, t, [x1, 360.0, x1 + 56.0, 500.0], 0.92, (x1 + 28.0, 500.0), True))

        # p4 has interior endpoints yet teleports cross-court (court_dist=0.67 > 0.42, img_dist > 0.45)
        if f <= 19:
            person_tracks[4].append(RawPersonTrack(4, f, t, _pbox(tp_left), 0.92, tp_left, True))
        elif f >= 41:
            person_tracks[4].append(RawPersonTrack(4, f, t, _pbox(tp_right), 0.92, tp_right, True))

    tracks = RawVideoTracks(
        fps=fps,
        width=1280,
        height=720,
        duration_sec=5.0,
        sampled_fps=fps,
        ball_dets={},
        person_tracks=person_tracks,
        net_flow_scores={},
        track_crops={},
    )
    players = [
        PlayerInfo("p1", "边线进出", "#FF5252"),
        PlayerInfo("p2", "锚点队友", "#29B6F6"),
        PlayerInfo("p4", "瞬移测试", "#FFA726"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 5.0, ["p1", "p2", "p4"])]
    res = BasketballAnalyticsEngine(calib).analyze(tracks, players, {1: "p1", 2: "p2", 4: "p4"}, games)

    for f_idx in range(20, 41):
        ids = {p.id for p in res.frames[f_idx].players}
        assert "p1" not in ids, f"Screen-edge off-camera p1 falsely bridged at f={f_idx}"
        assert "p4" not in ids, f"Cross-court teleport p4 falsely bridged at f={f_idx}"


def test_occlusion_interpolation_bridges_genuine_interior_occlusion() -> None:
    """Genuine interior in-court occlusion (1.2s gap, interior endpoints, img_dist ~ 0.12)
    must still be smoothly bridged with 0 missing frames."""
    calib = default_calibration(1280, 720)
    fps = 15.0
    total_f = 75  # 5.0s continuous scene

    def _pbox(foot: tuple[float, float], w: float = 54.0, h: float = 140.0) -> list[float]:
        return [foot[0] - 0.5 * w, foot[1] - h, foot[0] + 0.5 * w, foot[1]]

    anchor_f = court_to_pixel(calib.homography, 11.0, 7.0)
    p1_start = court_to_pixel(calib.homography, 6.0, 6.0)
    p1_end = court_to_pixel(calib.homography, 8.5, 6.0)  # ~155px => img_dist ~ 0.12, court_dist ~ 0.17

    person_tracks: dict[int, list[RawPersonTrack]] = {1: [], 2: []}
    for f in range(total_f):
        t = f / fps
        person_tracks[2].append(RawPersonTrack(2, f, t, _pbox(anchor_f), 0.94, anchor_f, True))

        # Interior occlusion gap f=22..39 (1.2s gap between f=21 and f=40)
        if f <= 21:
            person_tracks[1].append(RawPersonTrack(1, f, t, _pbox(p1_start), 0.94, p1_start, True))
        elif f >= 40:
            person_tracks[1].append(RawPersonTrack(1, f, t, _pbox(p1_end), 0.94, p1_end, True))

    tracks = RawVideoTracks(
        fps=fps,
        width=1280,
        height=720,
        duration_sec=5.0,
        sampled_fps=fps,
        ball_dets={},
        person_tracks=person_tracks,
        net_flow_scores={},
        track_crops={},
    )
    players = [
        PlayerInfo("p1", "内线遮挡", "#FF5252"),
        PlayerInfo("p2", "锚点队友", "#29B6F6"),
    ]
    games = [GameSegment("game_1", 1, 0.0, 5.0, ["p1", "p2"])]
    res = BasketballAnalyticsEngine(calib).analyze(tracks, players, {1: "p1", 2: "p2"}, games)

    assert len(res.frames) == total_f
    xs = []
    for f_idx, fr in enumerate(res.frames):
        pmap = {p.id: p for p in fr.players}
        assert "p1" in pmap, f"Genuine interior occlusion gap was not bridged at f={f_idx}"
        if 21 <= f_idx <= 40:
            xs.append(pmap["p1"].x)
    assert len(xs) == 20
    for a, b in zip(xs, xs[1:]):
        assert b >= a - 1e-4, f"Non-monotonic glide during genuine interior occlusion: {a} -> {b}"


def test_takeoff_foot_three_pointer_and_two_pointer_precision() -> None:
    """Verify default 2_3_fiba scoring and pre-jump takeoff-foot 3PT precision (#194):
    1) Shooter plants behind 6.75m arc (6.85m), leaps forward into the arc (6.55m) at i_release
       -> classified as 3PT (points=3, '三分命中').
    2) Shooter takes off inside arc (6.30m) -> classified as 2PT (points=2, '两分命中').
    3) Rim-adjacent putback (ball within 2.0 * rim_w of rim) -> ALWAYS 2PT (points=2) even if
       a foreground tracking glitch places the shooter's bbox > 8m away!
    """
    calib = default_calibration(1280, 720)
    fps = 15.0
    rx1, ry1, rx2, ry2 = calib.rim_bbox
    rim_cx = 0.5 * (rx1 + rx2)
    rim_cy = 0.5 * (ry1 + ry2)

    def _pbox(foot: tuple[float, float], w: float = 54.0, h: float = 140.0, lift: float = 0.0) -> list[float]:
        fx, fy = foot
        return [fx - 0.5 * w, fy - h - lift, fx + 0.5 * w, fy - lift]

    def _run_jump_shot(takeoff_dist_m: float, release_dist_m: float, jump_lift_px: float) -> list[GameEvent]:
        total_f = 55  # ~3.67s @ 15fps
        f_takeoff = court_to_pixel(calib.homography, 7.5, 1.575 + takeoff_dist_m)
        f_release = court_to_pixel(calib.homography, 7.5, 1.575 + release_dist_m)

        person_tracks: dict[int, list[RawPersonTrack]] = {1: []}
        ball_dets: dict[int, RawBallDet] = {}
        net_flow: dict[int, float] = {}

        for f in range(total_f):
            t = f / fps
            if f <= 14:
                foot = f_takeoff
                lift = 0.0
            elif f <= 19:
                u = (f - 14) / 5.0
                foot = (
                    f_takeoff[0] + (f_release[0] - f_takeoff[0]) * u,
                    f_takeoff[1] + (f_release[1] - f_takeoff[1]) * u,
                )
                lift = jump_lift_px * u
            elif f <= 25:
                u = (f - 19) / 6.0
                foot = f_release
                lift = jump_lift_px * (1.0 - u)
            else:
                foot = f_release
                lift = 0.0

            pbox = _pbox(foot, lift=lift)
            person_tracks[1].append(RawPersonTrack(1, f, t, pbox, 0.95, (foot[0], pbox[3]), True))

            cx = 0.5 * (pbox[0] + pbox[2])
            torso_y = pbox[1] + 0.42 * (pbox[3] - pbox[1])
            if f <= 19:
                bx, by = cx, torso_y - (20.0 if f >= 18 else 0.0)
            elif f <= 31:
                u = (f - 19) / 12.0
                sx, sy = f_release[0], pbox[1] - 10.0
                bx = sx + (rim_cx - sx) * u
                by = sy + ((ry1 - 10.0) - sy) * u - 110.0 * math.sin(math.pi * u)
            elif f <= 38:
                u = (f - 31) / 7.0
                bx = rim_cx
                by = (ry1 - 10.0) + u * ((ry2 - ry1) + 55.0)
                net_flow[f] = 0.85
            else:
                bx, by = rim_cx, ry2 + 95.0
            ball_dets[f] = RawBallDet(f, t, [bx - 10.0, by - 10.0, bx + 10.0, by + 10.0], 0.92)

        tracks = RawVideoTracks(
            fps=fps, width=1280, height=720, duration_sec=total_f / fps, sampled_fps=fps,
            ball_dets=ball_dets, person_tracks=person_tracks, net_flow_scores=net_flow, track_crops={},
        )
        players = [PlayerInfo("p1", "射手", "#FF5252")]
        games = [GameSegment("game_1", 1, 0.0, total_f / fps, ["p1"])]
        # Uses DEFAULT scoring_rule ("2_3_fiba")!
        res = BasketballAnalyticsEngine(calib).analyze(tracks, players, {1: "p1"}, games)
        assert res.meta.scoring_rule == "2_3_fiba"
        return [e for e in res.events if e.type == "SCORE"]

    # 1) Takeoff behind 6.75m arc (6.85m), leaps forward inside arc (6.55m) at release -> 3PT!
    scores_3pt = _run_jump_shot(takeoff_dist_m=6.85, release_dist_m=6.55, jump_lift_px=45.0)
    assert len(scores_3pt) == 1, scores_3pt
    assert scores_3pt[0].points == 3, f"Expected 3PT from 6.85m takeoff, got {scores_3pt[0]}"
    assert "三分命中" in scores_3pt[0].description, scores_3pt[0].description

    # 2) Inside-arc 2-pointer (6.30m takeoff -> 6.20m release) -> 2PT!
    scores_2pt = _run_jump_shot(takeoff_dist_m=6.30, release_dist_m=6.20, jump_lift_px=35.0)
    assert len(scores_2pt) == 1, scores_2pt
    assert scores_2pt[0].points == 2, f"Expected 2PT from 6.30m takeoff, got {scores_2pt[0]}"
    assert "两分命中" in scores_2pt[0].description, scores_2pt[0].description

    # 3) Rim-adjacent putback (ball within 2.0 * rim_w of rim) -> ALWAYS 2PT even if bbox projects > 8m away!
    engine = BasketballAnalyticsEngine(calib)
    far_foot = court_to_pixel(calib.homography, 7.5, 10.5)  # ~8.9m from rim (> 6.75m!)
    far_box = _pbox(far_foot)
    from basketball_maker.analytics import _FrameSample
    from basketball_maker.schema import FramePlayerState

    far_norm = FramePlayerState("p1", 7.5 / 15.0, 10.5 / 14.0, [far_box[0] / 1280.0, far_box[1] / 720.0, far_box[2] / 1280.0, far_box[3] / 720.0])
    rim_samples = [
        _FrameSample(
            frame_idx=idx,
            t=idx / fps,
            game_id="game_1",
            players_px={"p1": list(far_box)},
            players_norm={"p1": far_norm},
            ball_px=[rim_cx - 10.0, rim_cy - 10.0, rim_cx + 10.0, rim_cy + 10.0],
            ball_center_px=(rim_cx, rim_cy),
            rim_bbox=list(calib.rim_bbox),
        )
        for idx in range(5)
    ]
    resolved_rim_xy = engine._resolve_shot_takeoff_xy(rim_samples, "p1", i_release=4, is_putback=False)
    pts_rim, outside_rim = score_points_for_shot(resolved_rim_xy, calib.rim_court_xy)
    assert pts_rim == 2 and not outside_rim, f"Rim-adjacent shot misclassified as 3PT: xy={resolved_rim_xy}"
    resolved_pb_xy = engine._resolve_shot_takeoff_xy(rim_samples, "p1", i_release=4, is_putback=True)
    pts_pb, outside_pb = score_points_for_shot(resolved_pb_xy, calib.rim_court_xy)
    assert pts_pb == 2 and not outside_pb, f"Putback misclassified as 3PT: xy={resolved_pb_xy}"


