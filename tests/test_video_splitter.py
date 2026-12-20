"""CPU-only unit tests for jersey color clustering, camera-cut detection, and multi-clip merge."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from basketball_maker.calibration import default_calibration
from basketball_maker.detector_tracker import RawPersonTrack, RawVideoTracks
from basketball_maker.roster_checkpoint import (
    CandidatePlayer,
    build_roster_draft,
    extract_jersey_appearance,
)
from basketball_maker.schema import (
    AnalysisResult,
    GameEvent,
    GameSegment,
    PlayerInfo,
    PlayerStats,
    ProjectMeta,
)
from basketball_maker.video_splitter import (
    build_segments_from_cuts,
    detect_video_segments,
    merge_project_telemetry,
)


def _save_jersey_avatar(path: Path, torso_rgb: tuple[int, int, int], shorts_rgb=(40, 40, 40)) -> str:
    img = np.full((120, 60, 3), (90, 95, 100), dtype=np.uint8)
    # Head
    img[0:22, 16:44] = (210, 175, 145)
    # Torso (y: 22%..55% -> 26..66, x: 25%..75% -> 15..45)
    img[22:70, 8:52] = torso_rgb
    # Shorts
    img[70:102, 10:50] = shorts_rgb
    Image.fromarray(img, mode="RGB").save(path)
    return str(path)


def test_extract_jersey_appearance_buckets_and_sorting(tmp_path: Path) -> None:
    samples = [
        ("white", (240, 242, 245), "浅色/白衣"),
        ("black", (28, 30, 34), "深色/黑灰"),
        ("red", (225, 38, 32), "红橙系"),
        ("orange", (235, 128, 25), "红橙系"),
        ("green", (45, 195, 65), "绿黄系"),
        ("blue", (35, 110, 230), "蓝色系"),
        ("purple", (165, 50, 210), "紫粉系"),
    ]
    results = {}
    for label, rgb, expected_group in samples:
        av_path = _save_jersey_avatar(tmp_path / f"{label}.png", rgb)
        jhex, group, sort_key = extract_jersey_appearance(av_path)
        assert jhex.startswith("#") and len(jhex) == 7
        assert group == expected_group, f"{label}: expected {expected_group}, got {group} ({jhex})"
        results[label] = (jhex, group, sort_key)

    # Missing avatar returns safe empty fallback
    assert extract_jersey_appearance(None) == ("", "", 9999.0)
    assert extract_jersey_appearance(tmp_path / "does_not_exist.png") == ("", "", 9999.0)

    # Sorting by color_sort_key places red and orange adjacent in 红橙系
    ordered_labels = [k for k, _ in sorted(results.items(), key=lambda kv: kv[1][2])]
    assert abs(ordered_labels.index("red") - ordered_labels.index("orange")) == 1

    # Verify build_roster_draft auto-populates jersey fields and preserves backward-compat from_dict
    av_w = _save_jersey_avatar(tmp_path / "p1.png", (245, 245, 245))
    av_b = _save_jersey_avatar(tmp_path / "p2.png", (30, 105, 225))
    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=2.0,
        sampled_fps=15.0,
        person_tracks={
            1: [RawPersonTrack(1, f, f / 15.0, [100, 100, 160, 240], 0.9, (130, 240), True) for f in range(10)],
            2: [RawPersonTrack(2, f, f / 15.0, [300, 100, 360, 240], 0.9, (330, 240), True) for f in range(8)],
        },
    )
    players = [
        PlayerInfo("p1", "球员1", "#FF5252", av_w),
        PlayerInfo("p2", "球员2", "#29B6F6", av_b),
    ]
    draft = build_roster_draft(tracks, players, {1: "p1", 2: "p2"}, "v.mp4", "c.json")
    by_id = {c.id: c for c in draft.candidates}
    assert by_id["p1"].color_group == "浅色/白衣"
    assert by_id["p2"].color_group == "蓝色系"
    assert by_id["p1"].color_sort_key < by_id["p2"].color_sort_key

    # Backward-compatible from_dict without jersey fields
    legacy = CandidatePlayer.from_dict(
        {"id": "p9", "name": "旧草稿", "color": "#FFFFFF", "track_ids": [9], "frame_count": 5, "duration_sec": 0.5}
    )
    assert legacy.jersey_hex == "" and legacy.color_group == "" and legacy.color_sort_key == 0.0


def _write_synthetic_video(path: Path, fps: int, total_sec: int, cut_sec: int | None = None, fade: bool = False) -> str:
    w, h = 320, 180
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    assert writer.isOpened(), "Failed to open OpenCV VideoWriter"
    total_frames = fps * total_sec
    for f in range(total_frames):
        t = f / float(fps)
        in_scene2 = cut_sec is not None and t >= cut_sec
        if fade and cut_sec is not None and (cut_sec - 0.5) <= t <= (cut_sec + 0.5):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        elif not in_scene2:
            # Scene 1: mint-green gym wall + dark wood floor + moving player blob
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[: h // 2, :] = (165, 195, 145)
            frame[h // 2 :, :] = (60, 85, 125)
            px = int(40 + (f * 3) % (w - 80))
            cv2.rectangle(frame, (px, 75), (px + 14, 130), (240, 240, 240), -1)
        else:
            # Scene 2: totally different outdoor blue sky + bright terracotta court
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[: h // 3, :] = (230, 165, 70)
            frame[h // 3 :, :] = (50, 90, 210)
            px = int(30 + (f * 4) % (w - 60))
            cv2.rectangle(frame, (px, 70), (px + 16, 135), (30, 30, 30), -1)
        writer.write(frame)
    writer.release()
    return str(path)


def test_detect_video_segments_two_scenes_and_motion_stability(tmp_path: Path) -> None:
    # 1. Two-scene video with hard camera cut at 12.0s (default scene_threshold=0.23)
    vid_cut = _write_synthetic_video(tmp_path / "two_scene.mp4", fps=10, total_sec=24, cut_sec=12)
    segs = detect_video_segments(vid_cut, min_segment_sec=6.0, sample_fps=2.0)
    assert len(segs) == 2
    assert segs[0]["index"] == 1 and segs[0]["reason"] == "initial" and segs[0]["start_sec"] == 0.0
    assert segs[1]["index"] == 2 and segs[1]["reason"] == "camera_cut"
    assert abs(segs[0]["end_sec"] - 12.0) <= 1.0
    assert segs[1]["start_sec"] == segs[0]["end_sec"]
    assert abs(segs[1]["end_sec"] - 24.0) <= 0.5

    # 2. Single-scene video with continuous player motion -> must stay 1 segment
    vid_one = _write_synthetic_video(tmp_path / "one_scene.mp4", fps=10, total_sec=16, cut_sec=None)
    segs_one = detect_video_segments(vid_one, min_segment_sec=6.0, sample_fps=2.0)
    assert len(segs_one) == 1
    assert segs_one[0]["reason"] == "initial"
    assert abs(segs_one[0]["duration_sec"] - 16.0) <= 0.5

    # 3. Black-fade transition at 10.0s
    vid_fade = _write_synthetic_video(tmp_path / "fade_scene.mp4", fps=10, total_sec=20, cut_sec=10, fade=True)
    segs_fade = detect_video_segments(vid_fade, min_segment_sec=6.0, sample_fps=2.0)
    assert len(segs_fade) == 2
    assert abs(segs_fade[0]["end_sec"] - 10.0) <= 1.5

    # 4. Explicit cut helper
    manual = build_segments_from_cuts(180.0, [63.5, 140.0])
    assert [(s["start_sec"], s["end_sec"]) for s in manual] == [(0.0, 63.5), (63.5, 140.0), (140.0, 180.0)]


def test_merge_project_telemetry_across_clips_with_aliases() -> None:
    calib = default_calibration(1280, 720)

    # Clip 1: 2 games, players 小王 (p1), 老张 (p2), 陈哥 (p3)
    res1 = AnalysisResult(
        meta=ProjectMeta("clip1.mp4", fps=30.0, telemetry_hz=15.0, duration_sec=60.0),
        calibration=calib,
        players=[
            PlayerInfo("p1", "小王", "#FF5252"),
            PlayerInfo("p2", "老张", "#29B6F6"),
            PlayerInfo("p3", "陈哥", "#66BB6A"),
        ],
        games=[
            GameSegment("game_1", 1, 0.0, 30.0, ["p1", "p2"]),
            GameSegment("game_2", 2, 30.0, 60.0, ["p1", "p3"]),
        ],
        events=[
            GameEvent("e1", "game_1", 5.0, "SCORE", "p1", points=2),
            GameEvent("e2", "game_1", 5.0, "ASSIST", "p2"),
            GameEvent("e3", "game_2", 40.0, "REBOUND", "p3"),
        ],
        game_stats={
            "game_1": {
                "p1": PlayerStats("p1", points=2, rebounds=1, assists=0),
                "p2": PlayerStats("p2", points=1, rebounds=0, assists=3),
            },
            "game_2": {
                "p1": PlayerStats("p1", points=3, rebounds=0, assists=1),
                "p3": PlayerStats("p3", points=1, rebounds=4, assists=0),
            },
        },
        total_stats={
            "p1": PlayerStats("p1", points=5, rebounds=1, assists=1),
            "p2": PlayerStats("p2", points=1, rebounds=0, assists=3),
            "p3": PlayerStats("p3", points=1, rebounds=4, assists=0),
        },
    )

    # Clip 2: 1 game, same player named "王哥" (aliased -> "小王") + 老张
    res2 = AnalysisResult(
        meta=ProjectMeta("clip2.mp4", fps=30.0, telemetry_hz=15.0, duration_sec=45.0),
        calibration=calib,
        players=[
            PlayerInfo("p1", "王哥", "#FFA726"),
            PlayerInfo("p2", "老张", "#29B6F6"),
        ],
        games=[GameSegment("game_1", 1, 0.0, 45.0, ["p1", "p2"])],
        events=[GameEvent("e4", "game_1", 10.0, "SCORE", "p1", points=4)],
        game_stats={
            "game_1": {
                "p1": PlayerStats("p1", points=4, rebounds=2, assists=1),
                "p2": PlayerStats("p2", points=2, rebounds=1, assists=2),
            }
        },
        total_stats={
            "p1": PlayerStats("p1", points=4, rebounds=2, assists=1),
            "p2": PlayerStats("p2", points=2, rebounds=1, assists=2),
        },
    )

    merged = merge_project_telemetry(
        [
            {"project_id": "proj_a", "name": "上半场", "telemetry": res1},
            {"project_id": "proj_b", "name": "下半场", "telemetry": res2},
        ],
        title="周末球局汇总",
        name_aliases={"王哥": "小王"},
    )

    assert merged["title"] == "周末球局汇总"
    assert merged["clip_count"] == 2
    assert merged["game_count"] == 3
    assert merged["player_count"] == 3
    assert abs(merged["total_duration_sec"] - 105.0) < 1e-6

    # Sequential game numbering across clips
    assert [g["index"] for g in merged["games"]] == [1, 2, 3]
    assert [g["label"] for g in merged["games"]] == ["第 1 场", "第 2 场", "第 3 场"]

    # Merged totals for 小王 (p1 in clip1 + 王哥 in clip2)
    xw = merged["total_stats"]["小王"]
    assert xw["points"] == 9 and xw["rebounds"] == 3 and xw["assists"] == 2
    assert xw["games_played"] == 3 and xw["clips_played"] == 2

    # Leaders & MVP
    assert merged["leaders"]["mvp"]["name"] == "小王"
    assert merged["leaders"]["top_scorer"]["name"] == "小王"
    assert merged["leaders"]["top_rebounder"]["name"] == "陈哥"
    assert merged["leaders"]["top_assister"]["name"] == "老张"
    assert merged["leaderboard"][0]["name"] == "小王"
    assert "MVP" in merged["leaderboard"][0]["tags"] and "得分王" in merged["leaderboard"][0]["tags"]
