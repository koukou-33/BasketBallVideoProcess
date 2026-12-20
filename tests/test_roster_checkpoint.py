"""CPU-only unit tests for two-stage post-scan roster confirmation & checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from basketball_maker.calibration import default_calibration
from basketball_maker.detector_tracker import RawBallDet, RawPersonTrack, RawVideoTracks
from basketball_maker.reid_segmentation import GameSegmenter
from basketball_maker.roster_checkpoint import (
    CandidatePlayer,
    RosterDraft,
    apply_confirmed_roster,
    build_roster_draft,
    compute_candidate_overlaps,
    load_scan_checkpoint,
    render_roster_review_sheet,
    save_scan_checkpoint,
)
from basketball_maker.schema import PlayerInfo


def _make_pts(tid: int, frames: list[int], fps: float = 15.0) -> list[RawPersonTrack]:
    return [
        RawPersonTrack(
            track_id=tid,
            frame_idx=f,
            t=f / fps,
            bbox=[100.0 + 4.0 * i, 200.0, 160.0 + 4.0 * i, 340.0],
            conf=0.9,
            foot_px=(130.0 + 4.0 * i, 340.0),
            in_court=True,
        )
        for i, f in enumerate(frames)
    ]


def _make_sample_tracks_and_players(tmp_path: Path) -> tuple[RawVideoTracks, list[PlayerInfo], dict[int, str]]:
    av1 = tmp_path / "p1.png"
    av2 = tmp_path / "p2.png"
    Image.new("RGB", (64, 128), (220, 60, 40)).save(av1)
    Image.new("RGB", (64, 128), (40, 140, 230)).save(av2)

    tracks = RawVideoTracks(
        fps=30.0,
        width=1280,
        height=720,
        duration_sec=10.0,
        sampled_fps=15.0,
        ball_dets={0: RawBallDet(0, 0.0, [600.0, 300.0, 620.0, 320.0], 0.85, False)},
        person_tracks={
            1: _make_pts(1, list(range(0, 30))),       # p1: 30 frames
            2: _make_pts(2, list(range(0, 60))),       # p2: 60 frames
            3: _make_pts(3, list(range(30, 50))),      # p3: 20 frames (duplicate of p1)
            4: _make_pts(4, [5, 6, 7]),                # p4: 3 frames (< min_active_frames=5 -> auto-excluded)
            5: _make_pts(5, list(range(0, 15))),       # p5: 15 frames (sideline spectator to exclude)
        },
        net_flow_scores={0: 0.42},
        track_crops={
            1: [np.zeros((100, 50, 3), dtype=np.uint8)],
            2: [np.zeros((100, 50, 3), dtype=np.uint8)],
        },
    )
    players = [
        PlayerInfo(id="p1", name="球员1", color="#FF5252", avatar_path=str(av1)),
        PlayerInfo(id="p2", name="球员2", color="#29B6F6", avatar_path=str(av2)),
        PlayerInfo(id="p3", name="球员3", color="#66BB6A", avatar_path=None),
        PlayerInfo(id="p4", name="球员4", color="#FFA726", avatar_path=None),
        PlayerInfo(id="p5", name="球员5", color="#AB47BC", avatar_path=None),
    ]
    track_to_player = {1: "p1", 2: "p2", 3: "p3", 4: "p4", 5: "p5"}
    return tracks, players, track_to_player


def test_build_roster_draft_and_json_roundtrip(tmp_path: Path) -> None:
    tracks, players, t2p = _make_sample_tracks_and_players(tmp_path)
    draft = build_roster_draft(
        tracks,
        players,
        t2p,
        video_path="data/test.mp4",
        calibration_path="calib.json",
        scoring_rule="2_3_fiba",
        min_active_frames=5,
    )

    # Active players sorted by frame_count desc: p2 (60), p1 (30), p3 (20), p5 (15); noise p4 (3) excluded last.
    assert [c.id for c in draft.candidates] == ["p2", "p1", "p3", "p5", "p4"]
    assert [c.order for c in draft.candidates] == [0, 1, 2, 3, 4]
    by_id = {c.id: c for c in draft.candidates}
    assert by_id["p2"].included is True and by_id["p2"].frame_count == 60
    assert by_id["p4"].included is False and by_id["p4"].frame_count == 3
    assert abs(by_id["p2"].duration_sec - 4.0) < 1e-6  # 60 / 15fps = 4.0s

    json_path = tmp_path / "draft.json"
    draft.to_json(json_path)
    loaded = RosterDraft.from_json(json_path)
    assert loaded.to_dict() == draft.to_dict()


def test_checkpoint_save_load_strips_crops_and_renders_sheet(tmp_path: Path) -> None:
    tracks, players, t2p = _make_sample_tracks_and_players(tmp_path)
    calib = default_calibration(1280, 720)
    draft = build_roster_draft(tracks, players, t2p, "data/test.mp4", "calib.json")

    scan_dir = tmp_path / "scan"
    paths = save_scan_checkpoint(scan_dir, tracks, calib, draft)

    assert Path(paths["tracks_path"]).is_file()
    assert Path(paths["calibration_path"]).is_file()
    assert Path(paths["roster_draft_path"]).is_file()
    assert Path(paths["roster_sheet_path"]).is_file()
    # Original tracks retain crops; pickled checkpoint stripped them.
    assert len(tracks.track_crops) == 2

    loaded_tracks, loaded_calib, loaded_draft = load_scan_checkpoint(scan_dir)
    assert loaded_tracks.track_crops == {}
    assert set(loaded_tracks.person_tracks.keys()) == {1, 2, 3, 4, 5}
    assert loaded_calib.image_width == 1280
    assert len(loaded_draft.candidates) == 5

    # Verify review sheet PNG is a valid non-empty image.
    with Image.open(paths["roster_sheet_path"]) as img:
        assert img.width >= 720 and img.height >= 400

    # When roster_confirmed.json exists, load_scan_checkpoint prefers it automatically.
    loaded_draft.candidates[0].name = "队长老张"
    loaded_draft.to_json(scan_dir / "roster_confirmed.json")
    _, _, confirmed = load_scan_checkpoint(scan_dir)
    assert confirmed.candidates[0].name == "队长老张"


def test_render_roster_review_sheet_empty_draft(tmp_path: Path) -> None:
    empty = RosterDraft("v.mp4", "c.json", "1_2_pickup", 30.0, 0.0, candidates=[])
    out = Path(render_roster_review_sheet(empty, tmp_path / "empty_sheet.png"))
    assert out.is_file() and out.stat().st_size > 0


def test_apply_confirmed_roster_excludes_merges_reorders_and_protects_cycles(tmp_path: Path) -> None:
    tracks, players, t2p = _make_sample_tracks_and_players(tmp_path)
    draft = build_roster_draft(tracks, players, t2p, "data/test.mp4", "calib.json", min_active_frames=5)
    by_id = {c.id: c for c in draft.candidates}

    # User edits:
    # - Rename p1 -> "小王" and place FIRST (order=0)
    # - Rename p2 -> "老张" and place SECOND (order=1)
    # - Merge p3 -> p1 (duplicate track)
    # - Exclude p5 (spectator)
    # - p4 is already included=False (noise)
    by_id["p1"].name = "小王"
    by_id["p1"].order = 0
    by_id["p2"].name = "老张"
    by_id["p2"].order = 1
    by_id["p3"].merge_into = "p1"
    by_id["p5"].included = False

    filtered, final_players, final_t2p = apply_confirmed_roster(tracks, draft)

    # Strict user order preserved!
    assert [(p.id, p.name) for p in final_players] == [("p1", "小王"), ("p2", "老张")]
    # Merged track 3 maps to p1; excluded tracks 4 and 5 are dropped completely!
    assert final_t2p == {1: "p1", 2: "p2", 3: "p1"}
    assert set(filtered.person_tracks.keys()) == {1, 2, 3}
    assert filtered.ball_dets == tracks.ball_dets
    assert filtered.net_flow_scores == tracks.net_flow_scores

    # GameSegmenter sees ONLY confirmed players (no excluded spectators!).
    games = GameSegmenter(window_sec=4.0, step_sec=1.0, min_game_sec=2.0).segment(filtered, final_t2p)
    assert len(games) >= 1
    assert all(set(g.roster) <= {"p1", "p2"} for g in games)


def test_apply_confirmed_roster_chains_cycles_and_excluded_merge_target() -> None:
    tracks = RawVideoTracks(
        fps=30.0,
        width=1280,
        height=720,
        duration_sec=5.0,
        sampled_fps=15.0,
        person_tracks={
            1: _make_pts(1, [0, 1, 2]),
            2: _make_pts(2, [3, 4, 5]),
            3: _make_pts(3, [6, 7, 8]),
            4: _make_pts(4, [9, 10, 11]),
            5: _make_pts(5, [12, 13, 14]),
            6: _make_pts(6, [15, 16, 17]),
        },
    )
    draft = RosterDraft(
        video_path="v.mp4",
        calibration_path="c.json",
        scoring_rule="1_2_pickup",
        fps=30.0,
        duration_sec=5.0,
        candidates=[
            # Chain: p3 -> p2 -> p1
            CandidatePlayer("p1", "A", "#FF0000", None, [1], 3, 0.2, included=True, merge_into=None, order=2),
            CandidatePlayer("p2", "B", "#00FF00", None, [2], 3, 0.2, included=True, merge_into="p1", order=3),
            CandidatePlayer("p3", "C", "#0000FF", None, [3], 3, 0.2, included=True, merge_into="p2", order=4),
            # Cycle: p4 <-> p5 (p4 has lower order=0, so both resolve cleanly to p4)
            CandidatePlayer("p4", "D", "#FFFF00", None, [4], 3, 0.2, included=True, merge_into="p5", order=0),
            CandidatePlayer("p5", "E", "#00FFFF", None, [5], 3, 0.2, included=True, merge_into="p4", order=1),
            # Merge into excluded target p7 -> merge ignored, p6 survives on its own!
            CandidatePlayer("p6", "F", "#FF00FF", None, [6], 3, 0.2, included=True, merge_into="p7", order=5),
            CandidatePlayer("p7", "G", "#888888", None, [], 0, 0.0, included=False, merge_into=None, order=6),
        ],
    )

    filtered, final_players, final_t2p = apply_confirmed_roster(tracks, draft)
    assert [p.id for p in final_players] == ["p4", "p1", "p6"]
    assert final_t2p == {1: "p1", 2: "p1", 3: "p1", 4: "p4", 5: "p4", 6: "p6"}
    assert set(filtered.person_tracks.keys()) == {1, 2, 3, 4, 5, 6}


def test_compute_candidate_overlaps(tmp_path: Path) -> None:
    tracks, players, t2p = _make_sample_tracks_and_players(tmp_path)
    draft = build_roster_draft(tracks, players, t2p, "data/test.mp4", "calib.json", min_active_frames=5)

    overlaps = compute_candidate_overlaps(tracks, draft)
    # p1 (frames 0..29) and p2 (frames 0..59) overlap for 30 frames at 15fps = 2.0s
    assert abs(overlaps["p1"]["p2"] - 2.0) < 1e-6
    assert abs(overlaps["p2"]["p1"] - 2.0) < 1e-6
    # p3 (frames 30..49) overlaps p2 for 20 frames = 1.33s, but has 0.0s overlap with sequential fragment p1!
    assert abs(overlaps["p2"]["p3"] - 1.33) < 0.02
    assert overlaps["p1"].get("p3", 0.0) == 0.0
    assert overlaps["p3"].get("p1", 0.0) == 0.0
    # p1 and p5 (frames 0..14) overlap for 15 frames = 1.0s
    assert abs(overlaps["p1"]["p5"] - 1.0) < 1e-6
    # p4 (frames 5,6,7 = 0.2s < 0.5s threshold) is omitted to keep dict compact
    assert "p4" not in overlaps["p1"]
    assert overlaps["p4"] == {}
