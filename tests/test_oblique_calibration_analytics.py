"""Phase 2 tests for oblique-angle court calibration, scale-adaptive proximity,
oblique rim-pass vs true-swish discrimination, and oblique demo E2E rendering.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pytest

from basketball_maker.analytics import (
    AnalyticsConfig,
    BasketballAnalyticsEngine,
    compute_rim_crossing_kinematics,
    compute_scale_adaptive_proximity,
)
from basketball_maker.calibration import (
    FIBA_LANDMARKS_M,
    build_calibration_from_landmarks,
    court_to_pixel,
    estimate_camera_view_angle,
    get_landmark_catalog,
)
from basketball_maker.detector_tracker import RawBallDet, RawPersonTrack, RawVideoTracks
from basketball_maker.renderer_9x16 import render_split_screen_video
from basketball_maker.schema import AnalysisResult, CourtCalibration, GameSegment, PlayerInfo
from basketball_maker.synthetic_demo import SyntheticCourtCamera, generate_oblique_demo_dataset

OUT_OBLIQUE_LEFT = Path(r"D:\Project\BasketballVideoMaker\output\demo_oblique_left")


def test_landmark_catalog_and_schema_backward_compat() -> None:
    catalog = get_landmark_catalog()
    assert len(catalog) >= 16
    ids = {item["id"] for item in catalog}
    for required in (
        "baseline_left",
        "baseline_right",
        "paint_baseline_left",
        "paint_baseline_right",
        "ft_elbow_left",
        "ft_elbow_right",
        "ft_center",
        "rim_ground",
        "three_pt_left_corner",
        "three_pt_right_corner",
        "three_pt_left_wing",
        "three_pt_right_wing",
        "three_pt_top",
        "halfcourt_left",
        "halfcourt_center",
        "halfcourt_right",
    ):
        assert required in ids

    # Backward compatibility when camera_angle is absent in legacy JSON
    cam = SyntheticCourtCamera(1280, 720, camera_angle="center")
    calib = cam.build_calibration()
    raw = calib.to_dict()
    raw.pop("camera_angle", None)
    restored = CourtCalibration.from_dict(raw)
    assert restored.camera_angle == "center"


@pytest.mark.parametrize("angle", ["left", "center", "right"])
def test_oblique_calibration_arbitrary_landmarks_and_view_angle(angle: str) -> None:
    cam = SyntheticCourtCamera(1280, 720, camera_angle=angle)

    # Deliberately omit BOTH baseline corners (simulating cropped corners on oblique camera)
    chosen_ids = [
        "paint_baseline_left",
        "paint_baseline_right",
        "ft_elbow_left",
        "ft_elbow_right",
        "three_pt_top",
    ]
    lm_pts_px = {}
    for lid in chosen_ids:
        xm, ym = FIBA_LANDMARKS_M[lid]
        u, v, _ = cam.project(xm, ym, 0.0)
        lm_pts_px[lid] = [u, v]

    ref_calib = cam.build_calibration()
    calib, reproj_err_m = build_calibration_from_landmarks(
        image_width=1280,
        image_height=720,
        landmark_points_px=lm_pts_px,
        rim_bbox=ref_calib.rim_bbox,
        backboard_bbox=ref_calib.backboard_bbox,
    )

    assert reproj_err_m < 0.15
    assert calib.camera_angle == angle
    assert estimate_camera_view_angle(calib.homography, 1280, 720) == angle

    # Rejects fewer than 4 landmarks
    with pytest.raises(ValueError):
        build_calibration_from_landmarks(
            1280,
            720,
            {k: lm_pts_px[k] for k in chosen_ids[:3]},
            ref_calib.rim_bbox,
            ref_calib.backboard_bbox,
        )


def test_scale_adaptive_proximity_near_vs_far_players() -> None:
    # Far-side player (smaller bbox h=80px), ball is 28px from torso (0.35x height) and 0.4m away in 2D
    far_bbox = [500.0, 220.0, 536.0, 300.0]
    far_ball = (500.0 + 18.0 + 28.0, 220.0 + 0.42 * 80.0)

    # Near-side player (taller bbox h=220px), ball is 95px from torso (0.43x height) and 1.6m away in 2D
    near_bbox = [200.0, 350.0, 290.0, 570.0]
    near_ball = (200.0 + 45.0 + 95.0, 350.0 + 0.42 * 220.0)

    far_score = compute_scale_adaptive_proximity(
        far_ball, far_bbox, ball_court_xy=(0.52, 0.25), player_court_xy=(0.50, 0.25)
    )
    near_score = compute_scale_adaptive_proximity(
        near_ball, near_bbox, ball_court_xy=(0.25, 0.75), player_court_xy=(0.15, 0.72)
    )
    assert far_score < near_score

    # Verify height normalization directly: same fractional offset on 80px vs 240px player yields identical img score
    s_small = compute_scale_adaptive_proximity((518.0 + 20.0, 220.0 + 0.42 * 80.0), far_bbox)
    s_large = compute_scale_adaptive_proximity((245.0 + 60.0, 350.0 + 0.42 * 240.0), [200.0, 350.0, 290.0, 590.0])
    assert s_small == pytest.approx(s_large, abs=1e-4)


def _run_oblique_shot_scenario(
    camera_angle: str,
    with_net_flow: bool,
    with_deceleration: bool,
) -> AnalysisResult:
    cam = SyntheticCourtCamera(1280, 720, camera_angle=camera_angle)
    calib = cam.build_calibration()
    fps = 15.0
    rx1, ry1, rx2, ry2 = calib.rim_bbox
    rim_cx = 0.5 * (rx1 + rx2)
    rim_mid_y = 0.5 * (ry1 + ry2)
    rh = max(ry2 - ry1, 8.0)

    p1_foot = court_to_pixel(calib.homography, 7.5, 6.0)
    p1_box = [p1_foot[0] - 28.0, p1_foot[1] - 135.0, p1_foot[0] + 28.0, p1_foot[1]]
    p1_torso = (p1_foot[0], p1_foot[1] - 0.58 * 135.0)

    person_tracks = {1: []}
    ball_dets = {}
    net_flow_scores = {}

    for f in range(90):  # 6 seconds
        t = f / fps
        person_tracks[1].append(RawPersonTrack(1, f, t, p1_box, 0.95, p1_foot, True))

        if f < 22:
            # Player holds ball (0.0 .. 1.47s)
            bx, by = p1_torso
        elif f < 34:
            # Shot ascending & arcing high above rim
            u = (f - 22) / 12.0
            sx, sy = p1_torso[0], p1_torso[1] - 30.0
            ex, ey = rim_cx - 10.0, ry1 - 65.0
            bx = sx + (ex - sx) * u
            by = sy + (ey - sy) * u - 110.0 * math.sin(math.pi * u)
        elif f == 34:
            bx, by = rim_cx - 3.0, ry1 - 45.0
        elif f == 35:
            bx, by = rim_cx - 1.0, ry1 - 15.0
        elif f == 36:
            # Crosses upper-to-lower rim plane cleanly downward (dy = +30px from f35)
            bx, by = rim_cx, rim_mid_y + 0.45 * rh + 12.0
            if with_net_flow:
                net_flow_scores[f] = 0.78
        elif f == 37:
            # Post-crossing frame 1: either decelerated by net drag OR smooth accelerating free-fall
            if with_deceleration:
                bx, by = rim_cx, rim_mid_y + 0.45 * rh + 24.0  # dy=+12px (strong drag vs +30px)
            else:
                bx, by = rim_cx + 2.0, rim_mid_y + 0.45 * rh + 48.0  # dy=+36px (smooth free-fall!)
            if with_net_flow:
                net_flow_scores[f] = 0.65
        elif f == 38:
            if with_deceleration:
                bx, by = rim_cx, rim_mid_y + 0.45 * rh + 40.0
            else:
                bx, by = rim_cx + 4.0, rim_mid_y + 0.45 * rh + 90.0
        else:
            bx, by = rim_cx + 5.0, min(680.0, ry2 + 120.0 + (f - 38) * 3.0)

        ball_dets[f] = RawBallDet(f, t, [bx - 9.0, by - 9.0, bx + 9.0, by + 9.0], 0.92)

    tracks = RawVideoTracks(
        fps=fps,
        width=1280,
        height=720,
        duration_sec=6.0,
        sampled_fps=fps,
        ball_dets=ball_dets,
        person_tracks=person_tracks,
        net_flow_scores=net_flow_scores,
        track_crops={},
    )
    players = [PlayerInfo("p1", "小王", "#FF5252")]
    games = [GameSegment("game_1", 1, 0.0, 6.0, ["p1"])]
    engine = BasketballAnalyticsEngine(calib, scoring_rule="1_2_pickup", config=AnalyticsConfig())
    return engine.analyze(tracks, players, {1: "p1"}, games, video_path="oblique_test.mp4")


def test_oblique_false_swish_rejection_and_true_swish_acceptance() -> None:
    # Kinematics helper check
    kin_drag = compute_rim_crossing_kinematics(
        [(100.0, 100.0, 0.0), (100.0, 130.0, 0.1), (100.0, 160.0, 0.2), (100.0, 172.0, 0.3)],
        cross_idx=2,
    )
    assert kin_drag["vy_ratio"] < 0.6

    # 1. Oblique left camera: smooth free-fall pass-by + ZERO net flow -> MUST reject false swish
    res_false = _run_oblique_shot_scenario("left", with_net_flow=False, with_deceleration=False)
    assert len([e for e in res_false.events if e.type == "SCORE"]) == 0

    # 2. Oblique left camera: corroborating net optical flow -> MUST accept made shot
    res_flow = _run_oblique_shot_scenario("left", with_net_flow=True, with_deceleration=False)
    assert len([e for e in res_flow.events if e.type == "SCORE"]) == 1

    # 3. Oblique left camera: corroborating vertical net-drag deceleration -> MUST accept made shot
    res_decel = _run_oblique_shot_scenario("left", with_net_flow=False, with_deceleration=True)
    assert len([e for e in res_decel.events if e.type == "SCORE"]) == 1


def test_oblique_demo_e2e_and_9x16_render() -> None:
    OUT_OBLIQUE_LEFT.mkdir(parents=True, exist_ok=True)
    video_path, result = generate_oblique_demo_dataset(
        output_dir=str(OUT_OBLIQUE_LEFT),
        camera_angle="left",
        scoring_rule="1_2_pickup",
    )
    assert Path(video_path).is_file()
    assert result.calibration.camera_angle == "left"
    assert estimate_camera_view_angle(result.calibration.homography, 1280, 720) == "left"
    assert len(result.games) == 2
    assert len(result.events) >= 5

    out_mp4 = OUT_OBLIQUE_LEFT / "demo_oblique_left_9x16.mp4"
    render_split_screen_video(
        video_path=video_path,
        result=result,
        output_path=str(out_mp4),
        focus_player_id="p1",
        outro_sec=7.0,
        prefer_nvenc=True,
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 100_000

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(out_mp4),
    ]
    info = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    assert info["streams"][0]["codec_name"] == "h264"
    assert int(info["streams"][0]["width"]) == 1080
    assert int(info["streams"][0]["height"]) == 1920
    assert float(info["format"]["duration"]) > 28.0
