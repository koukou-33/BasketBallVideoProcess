"""Fast unit tests for the score-segmented divider progress bar, bouncing playhead, and 2PT/3PT visuals."""

from __future__ import annotations

import numpy as np

from basketball_maker.calibration import default_calibration
from basketball_maker.renderer_9x16 import (
    HEADER_Y,
    OUT_H,
    OUT_W,
    SEM_SCORE,
    Renderer9x16,
    SplitScreenCompositor,
    _event_style,
    _scoring_rule_label,
)
from basketball_maker.schema import (
    AnalysisResult,
    FrameBallState,
    FramePlayerState,
    GameEvent,
    GameSegment,
    PlayerInfo,
    PlayerStats,
    ProjectMeta,
    TelemetryFrame,
)


def _make_sample_result(
    events: list[GameEvent],
    duration_sec: float = 30.0,
    scoring_rule: str = "2_3_fiba",
) -> AnalysisResult:
    calib = default_calibration(1280, 720)
    players = [
        PlayerInfo(id="p1", name="29号", color="#FB923C"),
        PlayerInfo(id="p2", name="白衣20号", color="#38BDF8"),
    ]
    games = [GameSegment(game_id="game_1", index=1, start_sec=0.0, end_sec=duration_sec, roster=["p1", "p2"])]
    frames = [
        TelemetryFrame(
            t=float(i),
            game_id="game_1",
            ball=FrameBallState(x=0.5, y=0.35, h=0.1, state="POSSESSION", owner="p1"),
            players=[
                FramePlayerState(id="p1", x=0.48, y=0.36, bbox=[0.42, 0.45, 0.50, 0.72]),
                FramePlayerState(id="p2", x=0.60, y=0.30, bbox=[0.55, 0.42, 0.62, 0.68]),
            ],
        )
        for i in range(int(duration_sec) + 1)
    ]
    meta = ProjectMeta(
        video_path="synthetic.mp4",
        fps=30.0,
        telemetry_hz=1.0,
        duration_sec=duration_sec,
        scoring_rule=scoring_rule,
    )
    return AnalysisResult(
        meta=meta,
        calibration=calib,
        players=players,
        games=games,
        events=events,
        frames=frames,
        game_stats={"game_1": {"p1": PlayerStats("p1", 3, 0, 1), "p2": PlayerStats("p2", 2, 0, 0)}},
        total_stats={"p1": PlayerStats("p1", 3, 0, 1), "p2": PlayerStats("p2", 2, 0, 0)},
    )


def _orange_pixel_ys(arr: np.ndarray, cx: int, y_min: int, y_max: int) -> np.ndarray:
    """Return y coordinates of bright hardwood-orange pixels in a vertical strip around cx."""
    x0 = max(0, cx - 6)
    x1 = min(arr.shape[1], cx + 7)
    patch = arr[y_min:y_max, x0:x1]
    mask = (patch[..., 0].astype(int) >= 180) & ((patch[..., 0].astype(int) - patch[..., 2].astype(int)) >= 90)
    ys, _ = np.nonzero(mask)
    return ys + y_min


def test_event_style_and_scoring_rule_labels_2pt_vs_3pt() -> None:
    assert _scoring_rule_label("2_3_fiba") == "2/3分制"
    assert _scoring_rule_label("1_2_pickup") == "1/2分制"

    ev_3pt = GameEvent(id="s3", game_id="g1", t=5.0, type="SCORE", player_id="p1", points=3, description="29号 三分命中 (+3分)")
    ev_2pt = GameEvent(id="s2", game_id="g1", t=10.0, type="SCORE", player_id="p1", points=2, description="29号 两分命中 (+2分)")
    ev_2pt_pickup = GameEvent(id="s2p", game_id="g1", t=12.0, type="SCORE", player_id="p1", points=2, description="29号 右翼远投命中 (+2分)")
    ev_1pt = GameEvent(id="s1", game_id="g1", t=14.0, type="SCORE", player_id="p1", points=1, description="29号 篮下命中 (+1分)")

    assert _event_style(ev_3pt) == ("+3 三分", (251, 191, 36))
    assert _event_style(ev_2pt) == ("+2 两分", SEM_SCORE)
    assert _event_style(ev_2pt_pickup) == ("+2 远投", SEM_SCORE)
    assert _event_style(ev_1pt) == ("+1 得分", SEM_SCORE)


def test_score_milestones_dedup_focus_and_three_pt_flags() -> None:
    events = [
        GameEvent(id="e1", game_id="game_1", t=6.0, type="SCORE", player_id="p1", points=2, description="29号 两分命中 (+2分)"),
        # Duplicate within 0.15s should merge cleanly
        GameEvent(id="e1b", game_id="game_1", t=6.08, type="SCORE", player_id="p1", points=2),
        # Non-focus 3PT score assisted by focus player p1 within 0.25s -> focus_involved=True, is_three_pt=True
        GameEvent(id="e2", game_id="game_1", t=15.0, type="SCORE", player_id="p2", points=3, description="白衣20号 三分命中 (+3分)"),
        GameEvent(id="e2a", game_id="game_1", t=15.10, type="ASSIST", player_id="p1", description="29号 助攻"),
        # Non-focus unassisted 3PT score -> focus_involved=False, is_three_pt=True
        GameEvent(id="e3", game_id="game_1", t=24.0, type="SCORE", player_id="p2", points=3),
        # Non-score event should not create a progress cut
        GameEvent(id="e4", game_id="game_1", t=20.0, type="REBOUND", player_id="p1"),
    ]
    res = _make_sample_result(events, duration_sec=30.0)
    comp = Renderer9x16(res, focus_player_id="p1")
    assert comp is not None and isinstance(comp, SplitScreenCompositor)

    assert len(comp._score_milestones) == 3
    assert [ts for ts, _, _ in comp._score_milestones] == [6.0, 15.0, 24.0]
    assert [foc for _, foc, _ in comp._score_milestones] == [True, True, False]
    assert [is3 for _, _, is3 in comp._score_milestones] == [False, True, True]
    assert comp._score_segments == [(0.0, 6.0), (6.0, 15.0), (15.0, 24.0), (24.0, 30.0)]


def test_divider_progress_bar_multi_scores_bouncing_ball_and_3pt_markers() -> None:
    events = [
        GameEvent(
            id="e1",
            game_id="game_1",
            t=8.0,
            type="SCORE",
            player_id="p1",
            points=3,
            shot_xy=[0.18, 0.56],
            description="29号 三分命中 (+3分)",
        ),
        GameEvent(
            id="e2",
            game_id="game_1",
            t=18.0,
            type="SCORE",
            player_id="p2",
            points=2,
            shot_xy=[0.50, 0.25],
            description="白衣20号 两分命中 (+2分)",
        ),
        GameEvent(id="e2a", game_id="game_1", t=18.05, type="ASSIST", player_id="p1"),
    ]
    res = _make_sample_result(events, duration_sec=30.0, scoring_rule="2_3_fiba")
    comp = Renderer9x16(res, focus_player_id="p1")

    bgr = np.full((720, 1280, 3), 24, dtype=np.uint8)

    # Impact phase: u = (t * 1.65) % 1.0 == 0 -> t = 20 / 1.65 ≈ 12.1212s
    t_impact = 20.0 / 1.65
    # Apex phase: u == 0.5 -> t = 20.5 / 1.65 ≈ 12.4242s
    t_apex = 20.5 / 1.65

    img_impact = comp.render_main_frame(bgr, t_impact)
    img_apex = comp.render_main_frame(bgr, t_apex)

    assert img_impact.size == (OUT_W, OUT_H)
    assert img_apex.size == (OUT_W, OUT_H)

    arr_impact = np.asarray(img_impact)
    arr_apex = np.asarray(img_apex)

    bar_x0, bar_w = 24.0, float(OUT_W - 48)
    cx_impact = int(round(bar_x0 + (t_impact / 30.0) * bar_w))
    cx_apex = int(round(bar_x0 + (t_apex / 30.0) * bar_w))

    # Played rail to the left of cur_x should be orange; unplayed rail to the right should be cool slate
    played_px = arr_impact[HEADER_Y, int(bar_x0 + 40)]
    unplayed_px = arr_impact[HEADER_Y, int(bar_x0 + bar_w - 40)]
    assert int(played_px[0]) - int(played_px[2]) > 100
    assert abs(int(unplayed_px[0]) - int(unplayed_px[2])) < 40

    # 3PT milestone diamond at t=8.0s should have gold pixels at y = HEADER_Y - 3
    x_3pt = int(round(bar_x0 + (8.0 / 30.0) * bar_w))
    dia_px = arr_impact[HEADER_Y - 3, x_3pt]
    assert int(dia_px[0]) >= 200 and int(dia_px[1]) >= 150 and int(dia_px[2]) < 100

    # 3PT made shot marker on 2D court at (0.18, 0.56) should render bright gold pixels
    sx3, sy3 = comp.court.norm_to_px(0.18, 0.56)
    court_3pt_px = arr_impact[int(round(sy3)), int(round(sx3))]
    assert int(court_3pt_px[0]) >= 200 and int(court_3pt_px[1]) >= 150 and int(court_3pt_px[2]) < 100

    # Bouncing basketball orange pixels appear above HEADER_Y and rise noticeably from impact -> apex
    ys_impact = _orange_pixel_ys(arr_impact, cx_impact, HEADER_Y - 70, HEADER_Y - 4)
    ys_apex = _orange_pixel_ys(arr_apex, cx_apex, HEADER_Y - 70, HEADER_Y - 4)
    assert len(ys_impact) >= 40
    assert len(ys_apex) >= 40
    assert float(np.mean(ys_apex)) < float(np.mean(ys_impact)) - 14.0

    # Celebration pulse & hop right after 3PT score at t=8.0s
    img_celeb = comp.render_main_frame(bgr, 8.20)
    assert img_celeb.size == (OUT_W, OUT_H)


def test_divider_progress_bar_zero_scores_no_crash() -> None:
    res = _make_sample_result(events=[], duration_sec=20.0)
    comp = Renderer9x16(res, focus_player_id=None)

    assert comp._score_milestones == []
    assert comp._score_segments == [(0.0, 20.0)]

    bgr = np.full((720, 1280, 3), 20, dtype=np.uint8)
    for t in (0.0, 5.0, 10.0, 20.0):
        img = comp.render_main_frame(bgr, t)
        assert img.size == (OUT_W, OUT_H)

    arr_mid = np.asarray(comp.render_main_frame(bgr, 10.0))
    cx_mid = int(round(24.0 + 0.5 * (OUT_W - 48)))
    ys_ball = _orange_pixel_ys(arr_mid, cx_mid, HEADER_Y - 70, HEADER_Y - 4)
    assert len(ys_ball) >= 40
