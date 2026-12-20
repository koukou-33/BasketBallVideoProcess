"""Tests for multi-region appearance Re-ID clustering (with temporal cannot-link)
and substitution-based GameSegmenter.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from basketball_maker.detector_tracker import RawPersonTrack, RawVideoTracks
from basketball_maker.roster_checkpoint import build_roster_draft
from basketball_maker.schema import CourtCalibration, PlayerInfo
from basketball_maker.reid_segmentation import (
    GameSegmenter,
    PlayerReIDClusterer,
    _detect_track_turnover_cut_times,
    _extract_jersey_shorts_lab,
    extract_crop_feature,
    jaccard_similarity,
    split_tracks_on_cuts_and_appearance,
    tracks_overlap_in_time,
)


def _make_person_crop(
    upper_bgr: tuple[int, int, int],
    lower_bgr: tuple[int, int, int],
    shoes_bgr: tuple[int, int, int],
    brightness_scale: float = 1.0,
    size: tuple[int, int] = (128, 64),
) -> np.ndarray:
    """Create a synthetic BGR person crop with distinct jersey, shorts, and shoes regions."""
    h, w = size
    crop = np.full((h, w, 3), (120, 120, 120), dtype=np.uint8)
    # Head (0..15%)
    crop[0 : int(h * 0.15), :] = (160, 185, 210)
    # Upper jersey (15%..50%)
    crop[int(h * 0.15) : int(h * 0.50), :] = upper_bgr
    # Lower shorts (50%..78%)
    crop[int(h * 0.50) : int(h * 0.78), :] = lower_bgr
    # Shoes / lower legs (78%..100%)
    crop[int(h * 0.78) :, :] = shoes_bgr

    if brightness_scale != 1.0:
        crop = np.clip(crop.astype(np.float32) * brightness_scale, 0, 255).astype(np.uint8)
    return crop


def _make_track_points(
    track_id: int,
    start_frame: int,
    end_frame: int,
    fps: float = 15.0,
    in_court: bool = True,
) -> list[RawPersonTrack]:
    return [
        RawPersonTrack(
            track_id=track_id,
            frame_idx=f,
            t=f / fps,
            bbox=[100.0, 200.0, 164.0, 328.0],
            conf=0.92,
            foot_px=(132.0, 328.0),
            in_court=in_court,
        )
        for f in range(start_frame, end_frame + 1)
    ]


def test_extract_crop_feature_separates_jerseys_and_handles_shadow() -> None:
    red_bright = _make_person_crop((20, 30, 230), (30, 30, 30), (240, 240, 240), brightness_scale=1.0)
    red_shadow = _make_person_crop((20, 30, 230), (30, 30, 30), (240, 240, 240), brightness_scale=0.65)
    blue_jersey = _make_person_crop((235, 130, 20), (240, 240, 240), (30, 30, 30), brightness_scale=1.0)

    f_rb = extract_crop_feature(red_bright)
    f_rs = extract_crop_feature(red_shadow)
    f_bl = extract_crop_feature(blue_jersey)

    sim_same = float(np.dot(f_rb, f_rs))
    sim_diff = float(np.dot(f_rb, f_bl))
    assert sim_same > 0.70
    assert sim_same > sim_diff + 0.25


def test_reid_merges_fragmented_tracks_and_enforces_cannot_link(tmp_path: Path) -> None:
    # Player A: Red jersey / black shorts, fragmented into track 1 (frames 0..40) and track 2 (frames 60..100)
    crop_a1 = _make_person_crop((20, 30, 235), (25, 25, 25), (245, 245, 245), brightness_scale=1.0)
    crop_a2 = _make_person_crop((20, 30, 235), (25, 25, 25), (245, 245, 245), brightness_scale=0.80)
    # Player B: IDENTICAL red jersey / black shorts, BUT overlaps in time with track 1 (frames 10..50) -> CANNOT-LINK!
    crop_b = _make_person_crop((20, 30, 235), (25, 25, 25), (245, 245, 245), brightness_scale=1.0)
    # Player C: Bright green jersey / white shorts, track 4 (frames 0..100)
    crop_c = _make_person_crop((40, 220, 40), (240, 240, 240), (40, 40, 200))
    # Off-court spectator track 5 (should be filtered out)
    crop_spec = _make_person_crop((180, 180, 40), (50, 50, 50), (50, 50, 50))

    pts_1 = _make_track_points(1, 0, 40)
    pts_2 = _make_track_points(2, 60, 100)
    pts_3 = _make_track_points(3, 10, 50)
    pts_4 = _make_track_points(4, 0, 100)
    pts_5 = _make_track_points(5, 0, 100, in_court=False)

    assert tracks_overlap_in_time(pts_1, pts_3)
    assert not tracks_overlap_in_time(pts_1, pts_2)

    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=7.0,
        sampled_fps=15.0,
        person_tracks={1: pts_1, 2: pts_2, 3: pts_3, 4: pts_4, 5: pts_5},
        track_crops={
            1: [crop_a1, crop_a1],
            2: [crop_a2, crop_a2],
            3: [crop_b, crop_b],
            4: [crop_c, crop_c],
            5: [crop_spec],
        },
    )

    avatars_dir = tmp_path / "avatars"
    clusterer = PlayerReIDClusterer(distance_threshold=0.35, use_deep_embedding=False)
    players, track_to_player = clusterer.cluster(tracks, avatars_dir=avatars_dir)

    # Spectator track 5 excluded
    assert 5 not in track_to_player
    # Overlapping identical-looking tracks 1 & 3 MUST NOT share a player ID
    assert track_to_player[1] != track_to_player[3]
    # Track 4 (green) must be distinct from red tracks
    assert track_to_player[4] not in (track_to_player[1], track_to_player[3])
    # Non-overlapping fragment track 2 MUST merge with one of the matching red tracks (1 or 3)
    assert track_to_player[2] in (track_to_player[1], track_to_player[3])
    # Total unique players = 3 (not 4!)
    assert len(players) == 3

    # Verify avatar PNGs were written
    for p in players:
        assert p.avatar_path is not None
        assert Path(p.avatar_path).is_file()


def test_game_segmenter_splits_substitution_cleanly() -> None:
    # 60s video: Game 1 (0..30s) has {p1, p2, p3, p4}; at t=30s p4 leaves & p5 enters -> Game 2 (30..60s)
    # Jaccard({p1,p2,p3,p4}, {p1,p2,p3,p5}) = 3/5 = 0.60 < 0.75
    assert jaccard_similarity({"p1", "p2", "p3", "p4"}, {"p1", "p2", "p3", "p5"}) == 0.6

    presence: list[tuple[float, set[str]]] = []
    for sec in range(0, 61):
        t = float(sec)
        roster = {"p1", "p2", "p3", "p4"} if t < 30.0 else {"p1", "p2", "p3", "p5"}
        presence.append((t, roster))

    seg = GameSegmenter(
        window_sec=10.0,
        step_sec=2.0,
        min_game_sec=15.0,
        jaccard_threshold=0.75,
        sustain_sec=6.0,
    )
    games = seg.segment_from_presence(presence, duration_sec=60.0)

    assert len(games) == 2
    assert games[0].game_id == "game_1"
    assert games[1].game_id == "game_2"
    assert games[0].start_sec == 0.0
    assert 27.0 <= games[0].end_sec <= 33.0
    assert games[1].start_sec == games[0].end_sec
    assert games[1].end_sec == 60.0
    assert set(games[0].roster) == {"p1", "p2", "p3", "p4"}
    assert set(games[1].roster) == {"p1", "p2", "p3", "p5"}


def test_game_segmenter_handles_no_substitution_and_rest_gap() -> None:
    # Case 1: constant roster -> single game segment
    presence_single = [(float(s), {"p1", "p2", "p3", "p4"}) for s in range(0, 41)]
    seg = GameSegmenter(window_sec=10.0, step_sec=2.0, min_game_sec=15.0)
    games_single = seg.segment_from_presence(presence_single, duration_sec=40.0)
    assert len(games_single) == 1
    assert set(games_single[0].roster) == {"p1", "p2", "p3", "p4"}

    # Case 2: 20s rest gap between t=25s and t=45s followed by lineup change
    presence_gap: list[tuple[float, set[str]]] = []
    for s in range(0, 26):
        presence_gap.append((float(s), {"p1", "p2", "p3", "p4"}))
    for s in range(45, 76):
        presence_gap.append((float(s), {"p1", "p2", "p5", "p6"}))

    games_gap = seg.segment_from_presence(presence_gap, duration_sec=75.0)
    assert len(games_gap) == 2
    assert 25.0 <= games_gap[0].end_sec <= 45.0
    assert set(games_gap[0].roster) == {"p1", "p2", "p3", "p4"}
    assert set(games_gap[1].roster) == {"p1", "p2", "p5", "p6"}


def _make_linear_calibration(px_per_m: float = 100.0) -> CourtCalibration:
    """Calibration with exact linear homography: 100 px = 1.0 m."""
    s = 1.0 / px_per_m
    return CourtCalibration(
        image_width=1500,
        image_height=1400,
        court_points_px=[[0.0, 0.0], [1500.0, 0.0], [1500.0, 1400.0], [0.0, 1400.0]],
        court_points_m=[[0.0, 0.0], [15.0, 0.0], [15.0, 14.0], [0.0, 14.0]],
        homography=[[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]],
        rim_bbox=[720.0, 140.0, 780.0, 180.0],
        backboard_bbox=[660.0, 110.0, 840.0, 180.0],
        rim_court_xy=[0.5, 0.1125],
        court_polygon_px=[[0.0, 0.0], [1500.0, 0.0], [1500.0, 1400.0], [0.0, 1400.0]],
    )


def _make_moving_track(
    track_id: int,
    start_frame: int,
    end_frame: int,
    start_xy_px: tuple[float, float],
    vel_px_per_s: tuple[float, float],
    fps: float = 15.0,
) -> list[RawPersonTrack]:
    pts: list[RawPersonTrack] = []
    t0 = start_frame / fps
    for f in range(start_frame, end_frame + 1):
        t = f / fps
        dt = t - t0
        fx = start_xy_px[0] + vel_px_per_s[0] * dt
        fy = start_xy_px[1] + vel_px_per_s[1] * dt
        pts.append(
            RawPersonTrack(
                track_id=track_id,
                frame_idx=f,
                t=t,
                bbox=[fx - 32.0, fy - 128.0, fx + 32.0, fy],
                conf=0.92,
                foot_px=(fx, fy),
                in_court=True,
            )
        )
    return pts


def test_kinematic_speed_gate_blocks_cross_court_teleport() -> None:
    calib = _make_linear_calibration(px_per_m=100.0)
    red_crop = _make_person_crop((20, 30, 235), (25, 25, 25), (245, 245, 245))

    # Track 1 ends at t=1.0s at x=0.5m (50px); Track 2 starts at t=1.5s at x=14.5m (1450px).
    # 14.0m in 0.5s exceeds max_human_speed_mps (10.5) * 0.5 + pos_slack_m (1.8) = 7.05m.
    pts_1 = _make_moving_track(1, 0, 15, (50.0, 700.0), (0.0, 0.0), fps=15.0)
    pts_2 = _make_moving_track(2, 23, 38, (1450.0, 700.0), (0.0, 0.0), fps=15.0)

    tracks = RawVideoTracks(
        fps=15.0,
        width=1500,
        height=1400,
        duration_sec=3.0,
        sampled_fps=15.0,
        person_tracks={1: pts_1, 2: pts_2},
        track_crops={1: [red_crop], 2: [red_crop]},
    )

    clusterer = PlayerReIDClusterer(distance_threshold=0.32, enable_kinematic_gate=True)
    players_cal, t2p_cal = clusterer.cluster(tracks, calibration=calib)
    assert len(players_cal) == 2
    assert t2p_cal[1] != t2p_cal[2]

    # Also blocks teleportation cleanly when calibration is omitted (image-space fallback).
    players_nocal, t2p_nocal = clusterer.cluster(tracks, calibration=None)
    assert len(players_nocal) == 2
    assert t2p_nocal[1] != t2p_nocal[2]


def test_occlusion_spatial_continuity_relinks_under_appearance_shift() -> None:
    calib = _make_linear_calibration(px_per_m=100.0)

    # Same player (red jersey, dark shorts) emerges after 0.8s occlusion in harsh shadow
    # so combined appearance+kit distance sits just above distance_threshold=0.26 (within <= 0.46 guard).
    crop_before = _make_person_crop((20, 30, 235), (40, 40, 40), (245, 245, 245), brightness_scale=1.0)
    crop_after = _make_person_crop((16, 25, 160), (62, 54, 46), (205, 205, 205), brightness_scale=1.0)
    # Blatantly opposite-jersey player (green jersey) must NOT merge even if spatially adjacent.
    crop_other = _make_person_crop((40, 220, 40), (220, 180, 40), (30, 30, 30), brightness_scale=1.0)

    # Track 1 moves right at 3.0 m/s (300 px/s) from x=2.0m (t=0.0) to x=5.0m (t=1.0).
    # After 0.8s occlusion (t=1.8s), Track 2 continues right from x=7.4m (= 5.0 + 3.0*0.8).
    pts_1 = _make_moving_track(1, 0, 15, (200.0, 600.0), (300.0, 0.0), fps=15.0)
    pts_2 = _make_moving_track(2, 27, 42, (740.0, 600.0), (300.0, 0.0), fps=15.0)

    tracks = RawVideoTracks(
        fps=15.0,
        width=1500,
        height=1400,
        duration_sec=3.0,
        sampled_fps=15.0,
        person_tracks={1: pts_1, 2: pts_2},
        track_crops={1: [crop_before], 2: [crop_after]},
    )

    # Without kinematic continuity bonus, shadowed appearance+kit distance > 0.26 keeps them split.
    no_gate = PlayerReIDClusterer(distance_threshold=0.26, enable_kinematic_gate=False)
    _, t2p_off = no_gate.cluster(tracks, calibration=calib)
    assert t2p_off[1] != t2p_off[2]

    # With kinematic continuity bonus, consistent 0.8s trajectory re-links them cleanly.
    with_gate = PlayerReIDClusterer(distance_threshold=0.26, enable_kinematic_gate=True)
    players_on, t2p_on = with_gate.cluster(tracks, calibration=calib)
    assert len(players_on) == 1
    assert t2p_on[1] == t2p_on[2]

    # Opposite-jersey track at the exact same continuation point still stays distinct (hard kit-mismatch guard).
    tracks_opp = RawVideoTracks(
        fps=15.0,
        width=1500,
        height=1400,
        duration_sec=3.0,
        sampled_fps=15.0,
        person_tracks={1: pts_1, 2: pts_2},
        track_crops={1: [crop_before], 2: [crop_other]},
    )
    players_opp, t2p_opp = with_gate.cluster(tracks_opp, calibration=calib)
    assert len(players_opp) == 2
    assert t2p_opp[1] != t2p_opp[2]


def test_deep_reid_handles_partial_missing_crops_and_blends_similarity(monkeypatch) -> None:
    crop_a = _make_person_crop((20, 30, 235), (25, 25, 25), (245, 245, 245), brightness_scale=1.0)
    crop_b = _make_person_crop((20, 30, 235), (45, 45, 45), (245, 245, 245), brightness_scale=0.65)

    pts_1 = _make_track_points(1, 0, 15)
    pts_2 = _make_track_points(2, 30, 45)
    pts_3 = _make_track_points(3, 60, 75)  # occluded track with NO crops

    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=6.0,
        sampled_fps=15.0,
        person_tracks={1: pts_1, 2: pts_2, 3: pts_3},
        track_crops={1: [crop_a], 2: [crop_b]},  # track 3 intentionally missing crops
    )

    emb_same = np.zeros(512, dtype=np.float32)
    emb_same[0] = 1.0

    clusterer = PlayerReIDClusterer(
        distance_threshold=0.28,
        enable_kinematic_gate=False,
        use_deep_embedding=True,
        deep_weight=0.40,
    )
    monkeypatch.setattr(
        clusterer,
        "_extract_deep_embeddings",
        lambda tids, crops: {1: emb_same, 2: emb_same},  # partial: tid 3 omitted
    )

    players, t2p = clusterer.cluster(tracks)
    # Tracks 1 & 2 merge via blended deep similarity; tid 3 (missing crops) does not crash.
    assert t2p[1] == t2p[2]
    assert t2p[3] != t2p[1]
    assert len(players) == 2

    # Edge case: only 1 track has a deep embedding while others lack crops -> no crash.
    monkeypatch.setattr(
        clusterer,
        "_extract_deep_embeddings",
        lambda tids, crops: {1: emb_same},
    )
    players_single, t2p_single = clusterer.cluster(tracks)
    assert set(t2p_single.keys()) == {1, 2, 3}
    assert len(players_single) >= 2


def test_jersey_shorts_lab_purity_gate_separates_kits_and_merges_shadow(monkeypatch) -> None:
    # Non-overlapping tracklets (so temporal cannot-link does NOT protect them — purity gate must!).
    crop_wb_bright = _make_person_crop((235, 235, 235), (30, 30, 30), (240, 240, 240), brightness_scale=1.0)
    crop_wb_shadow = _make_person_crop((235, 235, 235), (30, 30, 30), (240, 240, 240), brightness_scale=0.65)
    crop_bw = _make_person_crop((30, 30, 30), (235, 235, 235), (40, 40, 40), brightness_scale=1.0)
    crop_blue_w = _make_person_crop((225, 110, 25), (235, 235, 235), (240, 240, 240), brightness_scale=1.0)

    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=10.0,
        sampled_fps=15.0,
        person_tracks={
            1: _make_track_points(1, 0, 15),
            2: _make_track_points(2, 30, 45),
            3: _make_track_points(3, 60, 75),
            4: _make_track_points(4, 90, 105),
        },
        track_crops={
            1: [crop_wb_bright],
            2: [crop_wb_shadow],
            3: [crop_bw],
            4: [crop_blue_w],
        },
    )

    # 1. Color + LAB purity gate (default distance_threshold=0.26)
    clusterer = PlayerReIDClusterer()
    players, t2p = clusterer.cluster(tracks)
    assert t2p[1] == t2p[2], "White/black bright + 0.65x shadow must merge"
    assert len({t2p[1], t2p[3], t2p[4]}) == 3, f"Distinct kits must never merge: {t2p}"
    assert len(players) == 3

    # 2. Even with compressed human-cone ResNet18 embeddings (cos_sim > 0.90 across all 4 tracks),
    # video-mean-centering + LAB purity gate keeps all 3 distinct kits cleanly separated!
    base = np.zeros(512, dtype=np.float32)
    base[0] = 1.0
    e_wb1 = base.copy(); e_wb1[1] = 0.25
    e_wb2 = base.copy(); e_wb2[1] = 0.24
    e_bw = base.copy(); e_bw[2] = 0.25
    e_bl = base.copy(); e_bl[3] = 0.25
    deep_clusterer = PlayerReIDClusterer(use_deep_embedding=True, deep_weight=0.40)
    monkeypatch.setattr(
        deep_clusterer,
        "_extract_deep_embeddings",
        lambda tids, crops: {1: e_wb1, 2: e_wb2, 3: e_bw, 4: e_bl},
    )
    players_d, t2p_d = deep_clusterer.cluster(tracks)
    assert t2p_d[1] == t2p_d[2]
    assert len({t2p_d[1], t2p_d[3], t2p_d[4]}) == 3
    assert len(players_d) == 3


def test_split_tracks_on_jump_cut_mad_and_teleport(tmp_path: Path) -> None:
    # 1. Synthetic MP4 with a hard jump-cut at frame 20 where tid=1 jumps from White #29 -> Blue #35.
    vid_path = tmp_path / "jump_cut.mp4"
    w, h = 640, 360
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    assert writer.isOpened()

    crop_white = _make_person_crop((240, 240, 240), (25, 25, 25), (235, 235, 235), size=(140, 64))
    crop_blue = _make_person_crop((225, 105, 25), (240, 240, 240), (35, 35, 35), size=(140, 64))

    pts_1: list[RawPersonTrack] = []
    for f in range(40):
        if f < 20:
            frame = np.full((h, w, 3), (120, 140, 130), dtype=np.uint8)
            frame[120:260, 200:264] = crop_white
            bbox = [200.0, 120.0, 264.0, 260.0]
        else:
            # Distinct post-jump-cut scene lighting/background (MAD >> 9.5)
            frame = np.full((h, w, 3), (75, 90, 110), dtype=np.uint8)
            frame[120:260, 206:270] = crop_blue
            bbox = [206.0, 120.0, 270.0, 260.0]
        writer.write(frame)
        pts_1.append(
            RawPersonTrack(
                track_id=1,
                frame_idx=f,
                t=f / 15.0,
                bbox=bbox,
                conf=0.92,
                foot_px=(0.5 * (bbox[0] + bbox[2]), bbox[3]),
                in_court=True,
            )
        )
    writer.release()

    tracks_mad = RawVideoTracks(
        fps=15.0,
        width=w,
        height=h,
        duration_sec=40.0 / 15.0,
        sampled_fps=15.0,
        person_tracks={1: pts_1},
    )
    split_mad = split_tracks_on_cuts_and_appearance(tracks_mad, video_path=vid_path)
    assert len(split_mad.person_tracks) == 2
    tids = sorted(split_mad.person_tracks.keys())
    assert split_mad.person_tracks[tids[0]][-1].frame_idx == 19
    assert split_mad.person_tracks[tids[1]][0].frame_idx == 20
    # Clean crops re-populated for both halves; Re-ID keeps White #29 and Blue #35 separate.
    assert len(split_mad.track_crops[tids[0]]) >= 1 and len(split_mad.track_crops[tids[1]]) >= 1
    players, t2p = PlayerReIDClusterer().cluster(split_mad)
    assert len(players) == 2 and t2p[tids[0]] != t2p[tids[1]]

    # 2. Multi-track simultaneous teleportation (>= 3 tracks jump > 90px in 1 frame, no video needed).
    def _tele_track(tid: int, x0: float, x1: float) -> list[RawPersonTrack]:
        out: list[RawPersonTrack] = []
        for f in range(30):
            x = x0 if f < 15 else x1
            out.append(RawPersonTrack(tid, f, f / 15.0, [x, 100.0, x + 60.0, 240.0], 0.9, (x + 30.0, 240.0), True))
        return out

    tracks_tele = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=2.0,
        sampled_fps=15.0,
        person_tracks={
            1: _tele_track(1, 100.0, 350.0),
            2: _tele_track(2, 400.0, 680.0),
            3: _tele_track(3, 800.0, 1050.0),
        },
    )
    split_tele = split_tracks_on_cuts_and_appearance(tracks_tele, video_path=None)
    assert len(split_tele.person_tracks) == 6
    assert all(len(pts) == 15 for pts in split_tele.person_tracks.values())


def test_split_tracks_on_intra_track_kit_switch_and_upright_lab() -> None:
    crop_white = _make_person_crop((240, 240, 240), (25, 25, 25), (235, 235, 235), size=(140, 64))
    crop_blue = _make_person_crop((225, 105, 25), (240, 240, 240), (35, 35, 35), size=(140, 64))

    # 1. Persistent intra-track kit switch at frame 20 (no jump-cut, smooth box position).
    pts = _make_track_points(10, 0, 39)
    per_frame_switch = {(10, f): (crop_white if f < 20 else crop_blue) for f in range(40)}
    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=40.0 / 15.0,
        sampled_fps=15.0,
        person_tracks={10: pts},
    )
    split_res = split_tracks_on_cuts_and_appearance(tracks, per_frame_crops=per_frame_switch)
    assert len(split_res.person_tracks) == 2
    tids = sorted(split_res.person_tracks.keys())
    split_boundary = split_res.person_tracks[tids[1]][0].frame_idx
    assert 18 <= split_boundary <= 22, f"Expected kit switch near frame 20, got {split_boundary}"
    players, t2p = PlayerReIDClusterer().cluster(split_res)
    assert len(players) == 2 and t2p[tids[0]] != t2p[tids[1]]

    # 2. Transient 2-frame occluder does NOT trigger a false split.
    per_frame_transient = {
        (10, f): (crop_blue if f in (18, 19) else crop_white) for f in range(40)
    }
    no_split = split_tracks_on_cuts_and_appearance(tracks, per_frame_crops=per_frame_transient)
    assert len(no_split.person_tracks) == 1

    # 3. Upright-crop preference ignores bent-over dark crops when upright white crops exist.
    bent_dark = _make_person_crop((25, 25, 35), (25, 25, 35), (25, 25, 35), size=(60, 80))  # aspect 0.75 < 1.35
    sig = _extract_jersey_shorts_lab([bent_dark, bent_dark, bent_dark, crop_white, crop_white])
    assert sig is not None and sig.shape == (9,)
    top_lab, bot_lab = sig[:3], sig[3:6]
    assert top_lab[0] > 200.0, f"Expected upright white jersey L>200, got {top_lab[0]:.1f}"
    assert bot_lab[0] < 50.0, f"Expected upright black shorts L<50, got {bot_lab[0]:.1f}"


def test_lower_leg_knee_sleeves_separate_identical_jersey_teammates() -> None:
    # Two striding teammates wearing IDENTICAL White jersey + Black shorts (shorts end ~67% height),
    # with bright wood floor between their legs (>50% of knee band!), differing ONLY in knee gear:
    # Player A (e.g. #29): black compression knee sleeves; Player B (e.g. #20): bare knees / white socks.
    def _make_striding_crop(knee_bgr: tuple[int, int, int], brightness_scale: float = 1.0) -> np.ndarray:
        crop = _make_person_crop((235, 235, 235), (30, 30, 30), (235, 235, 235), brightness_scale=1.0)
        # Bright court floor background across knee band (y: 86..112), with 2 leg columns (~40% width)
        crop[86:112, :] = (165, 195, 215)
        crop[86:112, 16:25] = knee_bgr
        crop[86:112, 39:48] = knee_bgr
        if brightness_scale != 1.0:
            crop = np.clip(crop.astype(np.float32) * brightness_scale, 0, 255).astype(np.uint8)
        return crop

    crop_sleeves_bright = _make_striding_crop((25, 25, 25), brightness_scale=1.0)
    crop_sleeves_shadow = _make_striding_crop((25, 25, 25), brightness_scale=0.65)
    crop_bare_bright = _make_striding_crop((135, 155, 180), brightness_scale=1.0)
    crop_bare_shadow = _make_striding_crop((135, 155, 180), brightness_scale=0.65)

    # All 4 tracklets are strictly non-overlapping in time (temporal cannot-link does not apply).
    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=10.0,
        sampled_fps=15.0,
        person_tracks={
            1: _make_track_points(1, 0, 15),
            2: _make_track_points(2, 30, 45),
            3: _make_track_points(3, 60, 75),
            4: _make_track_points(4, 90, 105),
        },
        track_crops={
            1: [crop_sleeves_bright],
            2: [crop_sleeves_shadow],
            3: [crop_bare_bright],
            4: [crop_bare_shadow],
        },
    )

    clusterer = PlayerReIDClusterer()
    players, t2p = clusterer.cluster(tracks)

    # Same player in bright + 0.65x shadow merges cleanly for BOTH teammates.
    assert t2p[1] == t2p[2], f"Black-sleeves bright+shadow should merge: {t2p}"
    assert t2p[3] == t2p[4], f"Bare-legs bright+shadow should merge: {t2p}"
    # Identical-jersey teammates with different lower-leg gear MUST stay strictly separate!
    assert t2p[1] != t2p[3], f"Black knee sleeves and bare legs must NOT merge: {t2p}"
    assert len(players) == 2


def test_kinematic_gate_skips_cannot_link_across_scene_jump_cut() -> None:
    calib = _make_linear_calibration(px_per_m=100.0)
    crop_red = _make_person_crop((20, 30, 235), (30, 30, 30), (240, 240, 240))
    crop_blue = _make_person_crop((230, 110, 25), (235, 235, 235), (35, 35, 35))
    crop_green = _make_person_crop((40, 215, 45), (30, 30, 30), (240, 240, 240))

    # Play 1 (frames 0..14): 3 tracks on court; Jump-cut at frame 15 (dt=0.067s) turns over all IDs
    # and teleports the same 3 players 8-13m across the court!
    tracks = RawVideoTracks(
        fps=15.0,
        width=1500,
        height=1400,
        duration_sec=2.0,
        sampled_fps=15.0,
        person_tracks={
            1: _make_moving_track(1, 0, 14, (100.0, 600.0), (0.0, 0.0), fps=15.0),
            2: _make_moving_track(2, 0, 14, (500.0, 600.0), (0.0, 0.0), fps=15.0),
            3: _make_moving_track(3, 0, 14, (900.0, 600.0), (0.0, 0.0), fps=15.0),
            10: _make_moving_track(10, 15, 29, (1400.0, 600.0), (0.0, 0.0), fps=15.0),  # same red, +13m!
            11: _make_moving_track(11, 15, 29, (1100.0, 600.0), (0.0, 0.0), fps=15.0),  # same blue, +6m!
            12: _make_moving_track(12, 15, 29, (200.0, 600.0), (0.0, 0.0), fps=15.0),   # same green, -7m!
        },
        track_crops={
            1: [crop_red],
            2: [crop_blue],
            3: [crop_green],
            10: [crop_red],
            11: [crop_blue],
            12: [crop_green],
        },
    )

    cut_times = _detect_track_turnover_cut_times(tracks)
    assert len(cut_times) == 1 and abs(cut_times[0] - 1.0) < 0.08

    clusterer = PlayerReIDClusterer(enable_kinematic_gate=True)
    players, t2p = clusterer.cluster(tracks, calibration=calib)
    assert len(players) == 3, f"Jump-cut must not over-split same players: {t2p}"
    assert t2p[1] == t2p[10]
    assert t2p[2] == t2p[11]
    assert t2p[3] == t2p[12]


def test_stage2_prototype_consolidation_merges_poses_and_respects_guards() -> None:
    def _striding(knee_bgr: tuple[int, int, int], scale: float = 1.0) -> np.ndarray:
        crop = _make_person_crop((235, 235, 235), (30, 30, 30), (235, 235, 235), brightness_scale=1.0)
        crop[86:112, :] = (165, 195, 215)
        crop[86:112, 16:25] = knee_bgr
        crop[86:112, 39:48] = knee_bgr
        if scale != 1.0:
            crop = np.clip(crop.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        return crop

    crop_p1_a = _striding((25, 25, 25), scale=1.0)   # Player A (#29 black knee sleeves)
    crop_p1_b = _striding((25, 25, 25), scale=0.78)  # Player A (#29 slightly shadowed, 1-frame BoT-SORT overlap!)
    crop_co = _striding((25, 25, 25), scale=1.0)     # Co-occurring identical teammate (must NOT merge)
    crop_bare = _striding((135, 155, 180), scale=1.0)  # Non-overlapping bare-knees teammate (must NOT merge)

    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=10.0,
        sampled_fps=15.0,
        person_tracks={
            1: _make_track_points(1, 0, 20),   # Player A part 1
            2: _make_track_points(2, 20, 45),  # Player A part 2 (1-frame overlap at f=20 -> Stage-1 splits!)
            3: _make_track_points(3, 0, 24),   # Co-occurring teammate (21f w/ tid1, 5f w/ tid2 -> Guard a blocks!)
            4: _make_track_points(4, 60, 85),  # Bare-knees teammate (Guard b blocks!)
        },
        track_crops={
            1: [crop_p1_a],
            2: [crop_p1_b],
            3: [crop_co],
            4: [crop_bare],
        },
    )

    # Without Stage-2 consolidation, 1-frame overlap at f=20 forces tid 1 & tid 2 into separate clusters.
    stage1_only = PlayerReIDClusterer(enable_prototype_consolidation=False)
    _, t2p_s1 = stage1_only.cluster(tracks)
    assert t2p_s1[1] != t2p_s1[2]

    # With Stage-2 consolidation, tid 1 & tid 2 merge cleanly, while co-occurring tid 3 & bare-knees tid 4 stay separate!
    full = PlayerReIDClusterer(enable_prototype_consolidation=True)
    players_s2, t2p_s2 = full.cluster(tracks)
    assert t2p_s2[1] == t2p_s2[2], f"1-frame flicker split should consolidate: {t2p_s2}"
    assert t2p_s2[3] != t2p_s2[1], f"Co-occurring teammate must NOT merge: {t2p_s2}"
    assert t2p_s2[4] != t2p_s2[1], f"Bare-knees teammate must NOT merge: {t2p_s2}"
    assert len(players_s2) == 3


def test_build_roster_draft_auto_excludes_stationary_bench_spectator() -> None:
    # Moving on-court player (45 frames moving 270px horizontally -> dx_span ~ 0.19 >= 0.045)
    moving_pts = [
        RawPersonTrack(1, f, f / 15.0, [200.0 + 6.0 * f, 300.0, 260.0 + 6.0 * f, 440.0], 0.9, (230.0 + 6.0 * f, 440.0), True)
        for f in range(45)
    ]
    # Stationary bench spectator (60 frames sitting at same spot with tiny +-2px jitter -> dx_span < 0.004)
    bench_pts = [
        RawPersonTrack(2, f, f / 15.0, [40.0 + (f % 3), 500.0, 100.0 + (f % 3), 620.0], 0.88, (70.0, 620.0), True)
        for f in range(60)
    ]
    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=4.0,
        sampled_fps=15.0,
        person_tracks={1: moving_pts, 2: bench_pts},
    )
    players = [
        PlayerInfo("p1", "球员1", "#FF5252"),
        PlayerInfo("p2", "球员2", "#29B6F6"),
    ]
    draft = build_roster_draft(tracks, players, {1: "p1", 2: "p2"}, "v.mp4", "c.json", min_active_frames=5)
    by_id = {c.id: c for c in draft.candidates}
    assert by_id["p1"].included is True
    assert by_id["p2"].included is False
    # Moving active player sorts ahead of auto-excluded bench spectator
    assert [c.id for c in draft.candidates] == ["p1", "p2"]


def test_stage2_anti_chaining_blocks_dark_to_light_bridge_and_keeps_shadow_merge() -> None:
    # Dark-on-dark player (L_top~68, L_bot~36) + 0.65x shadow
    crop_dark = _make_person_crop((62, 62, 62), (36, 36, 36), (40, 40, 40), brightness_scale=1.0)
    crop_dark_sh = _make_person_crop((62, 62, 62), (36, 36, 36), (40, 40, 40), brightness_scale=0.65)
    # Intermediate mid-tone bridge track (L_top~130, L_bot~85)
    crop_mid = _make_person_crop((122, 122, 122), (80, 80, 80), (90, 90, 90), brightness_scale=1.0)
    # Light-on-light player (L_top~187, L_bot~132) + 0.65x shadow
    crop_light = _make_person_crop((180, 185, 175), (125, 125, 125), (150, 150, 150), brightness_scale=1.0)
    crop_light_sh = _make_person_crop((180, 185, 175), (125, 125, 125), (150, 150, 150), brightness_scale=0.65)

    # All tracks strictly non-overlapping so only kit purity + anti-chaining guards separate them!
    tracks = RawVideoTracks(
        fps=15.0,
        width=1280,
        height=720,
        duration_sec=15.0,
        sampled_fps=15.0,
        person_tracks={
            1: _make_track_points(1, 0, 15),
            2: _make_track_points(2, 30, 45),
            3: _make_track_points(3, 60, 75),
            4: _make_track_points(4, 90, 105),
            5: _make_track_points(5, 120, 135),
            6: _make_track_points(6, 150, 165),  # no crops (kit_sig=None) must never bridge!
        },
        track_crops={
            1: [crop_dark],
            2: [crop_dark_sh],
            3: [crop_mid],
            4: [crop_light],
            5: [crop_light_sh],
        },
    )

    clusterer = PlayerReIDClusterer(enable_prototype_consolidation=True)
    players, t2p = clusterer.cluster(tracks)

    # Dark bright + 0.65x shadow merge cleanly; Light bright + 0.65x shadow merge cleanly.
    assert t2p[1] == t2p[2], f"Dark bright+shadow should merge: {t2p}"
    assert t2p[4] == t2p[5], f"Light bright+shadow should merge: {t2p}"
    # Anti-chaining guard prevents Dark -> Mid -> Light chaining!
    assert t2p[1] != t2p[4], f"Dark and Light players MUST NEVER chain together: {t2p}"
    # No-crop track does not bridge into either Dark or Light.
    assert t2p[6] not in (t2p[1], t2p[4])
    assert len(players) >= 3
