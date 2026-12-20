"""Phase 2 integration tests for FastAPI LAN server (TestClient) and Flutter/Web Preview
schema & endpoint consistency verification.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from basketball_maker.calibration import FIBA_LANDMARKS_M, court_to_pixel, get_landmark_catalog
from basketball_maker.detector_tracker import RawBallDet, RawPersonTrack, RawVideoTracks
from basketball_maker.roster_checkpoint import build_roster_draft, save_scan_checkpoint
from basketball_maker.schema import AnalysisResult, PlayerInfo
from basketball_maker.server import create_app
from basketball_maker.synthetic_demo import SyntheticCourtCamera

PROJECT_ROOT = Path(r"D:\Project\BasketballVideoMaker")
MOBILE_DIR = PROJECT_ROOT / "mobile_app"
REAL_DEMO_DIR = PROJECT_ROOT / "output" / "demo_focus_p1"


def _make_isolated_workspace(tmp_path: Path) -> Path:
    """Create an isolated workspace copy with real demo files + web_preview mounted."""
    ws = tmp_path / "ws"
    demo_dst = ws / "output" / "demo_focus_p1"
    demo_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("demo_halfcourt.mp4", "demo_telemetry.json", "demo_9x16.mp4"):
        src = REAL_DEMO_DIR / fname
        if src.is_file():
            shutil.copy2(src, demo_dst / fname)

    web_src = MOBILE_DIR / "web_preview"
    if web_src.is_dir():
        shutil.copytree(web_src, ws / "mobile_app" / "web_preview")
    return ws


def test_fastapi_server_full_integration(tmp_path: Path) -> None:
    ws = _make_isolated_workspace(tmp_path)
    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    # 1. GET /api/health
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    hdata = r_health.json()
    assert hdata["status"] == "ok"
    assert hdata["cuda_available"] is True
    assert "3060" in hdata["gpu_name"]
    assert isinstance(hdata["lan_ips"], list)

    # 2. GET /api/landmarks
    r_lm = client.get("/api/landmarks")
    assert r_lm.status_code == 200
    lm_payload = r_lm.json()
    lm_list = lm_payload["landmarks"] if isinstance(lm_payload, dict) else lm_payload
    assert len(lm_list) >= 16
    assert {x["id"] for x in lm_list} == {x["id"] for x in get_landmark_catalog()}

    # 3. GET /api/projects
    r_proj = client.get("/api/projects")
    assert r_proj.status_code == 200
    proj_payload = r_proj.json()
    projects = proj_payload["projects"] if isinstance(proj_payload, dict) else proj_payload
    demo_entries = [p for p in projects if p["project_id"] == "demo"]
    assert len(demo_entries) == 1
    assert demo_entries[0]["has_video"] is True
    assert demo_entries[0]["has_telemetry"] is True

    # 4. GET /api/projects/demo/frame0
    r_f0 = client.get("/api/projects/demo/frame0")
    assert r_f0.status_code == 200
    assert r_f0.headers["content-type"].startswith("image/jpeg")
    assert len(r_f0.content) > 5_000

    # 5. GET /api/projects/demo/telemetry
    r_tel = client.get("/api/projects/demo/telemetry")
    assert r_tel.status_code == 200
    tel_obj = AnalysisResult.from_dict(r_tel.json())
    assert len(tel_obj.players) == 5
    assert len(tel_obj.games) == 2
    orig_event_count = len(tel_obj.events)
    assert orig_event_count >= 5

    # 6. POST /api/projects/upload + oblique POST /calibrate
    demo_video_bytes = (ws / "output" / "demo_focus_p1" / "demo_halfcourt.mp4").read_bytes()
    r_up = client.post(
        "/api/projects/upload",
        data={"name": "斜角测试视频"},
        files={"file": ("oblique_clip.mp4", demo_video_bytes, "video/mp4")},
    )
    assert r_up.status_code == 200
    up_proj = r_up.json()
    pid = up_proj["project_id"]
    assert up_proj["has_video"] is True

    # Calibrate with 5 interior landmarks from a left oblique pinhole camera
    cam_left = SyntheticCourtCamera(1280, 720, camera_angle="left")
    ref_left = cam_left.build_calibration()
    chosen = [
        "paint_baseline_left",
        "paint_baseline_right",
        "ft_elbow_left",
        "ft_elbow_right",
        "three_pt_top",
    ]
    pts_payload = []
    for lid in chosen:
        u, v, _ = cam_left.project(*FIBA_LANDMARKS_M[lid], 0.0)
        pts_payload.append({"landmark_id": lid, "x_px": u, "y_px": v})

    r_cal = client.post(
        f"/api/projects/{pid}/calibrate",
        json={
            "points": pts_payload,
            "rim_bbox": ref_left.rim_bbox,
            "backboard_bbox": ref_left.backboard_bbox,
            "image_width": 1280,
            "image_height": 720,
        },
    )
    assert r_cal.status_code == 200
    cal_res = r_cal.json()
    assert cal_res["camera_angle"] == "left"
    assert cal_res["reprojection_error_m"] < 0.15

    # Reject < 4 calibration points
    r_cal_bad = client.post(
        f"/api/projects/{pid}/calibrate",
        json={
            "points": pts_payload[:3],
            "rim_bbox": ref_left.rim_bbox,
            "backboard_bbox": ref_left.backboard_bbox,
            "image_width": 1280,
            "image_height": 720,
        },
    )
    assert r_cal_bad.status_code == 400

    # 7. PATCH /api/projects/demo/players (rename p1 + merge p5 -> p2)
    orig_p2_pts = tel_obj.total_stats["p2"].points
    orig_p5_pts = tel_obj.total_stats["p5"].points
    orig_p5_reb = tel_obj.total_stats["p5"].rebounds
    r_patch_p = client.patch(
        "/api/projects/demo/players",
        json={
            "rename": {"p1": "王队长"},
            "merge": [{"source_id": "p5", "target_id": "p2"}],
        },
    )
    assert r_patch_p.status_code == 200
    pdata = r_patch_p.json()
    player_map = {p["id"]: p["name"] for p in pdata["players"]}
    assert player_map["p1"] == "王队长"
    assert "p5" not in player_map
    assert pdata["total_stats"]["p2"]["points"] == orig_p2_pts + orig_p5_pts
    assert pdata["total_stats"]["p2"]["rebounds"] >= orig_p5_reb

    # Confirm persisted on GET /telemetry
    tel_after_p = AnalysisResult.from_dict(client.get("/api/projects/demo/telemetry").json())
    assert {p.id: p.name for p in tel_after_p.players}["p1"] == "王队长"
    assert all(ev.player_id != "p5" for ev in tel_after_p.events)

    # 8. PATCH /api/projects/demo/events/{event_id} (edit + delete)
    score_ev = next(e for e in tel_after_p.events if e.type == "SCORE")
    r_ev_edit = client.patch(
        f"/api/projects/demo/events/{score_ev.id}",
        json={"points": 3, "description": "修正为远投三分"},
    )
    assert r_ev_edit.status_code == 200
    assert r_ev_edit.json()["event"]["points"] == 3

    r_ev_del = client.patch(
        f"/api/projects/demo/events/{score_ev.id}",
        json={"deleted": True},
    )
    assert r_ev_del.status_code == 200
    assert r_ev_del.json()["deleted"] is True
    assert r_ev_del.json()["event_count"] == orig_event_count - 1

    # 9. Video HTTP Range (206 Partial Content) support
    for endpoint in ("/api/projects/demo/video/source", "/api/projects/demo/video/export"):
        r_vid = client.get(endpoint, headers={"Range": "bytes=0-1023"})
        assert r_vid.status_code == 206
        assert len(r_vid.content) == 1024
        assert r_vid.headers["content-range"].startswith("bytes 0-1023/")

    # 10. Static mount /preview
    r_prev = client.get("/preview/")
    assert r_prev.status_code == 200
    assert "text/html" in r_prev.headers["content-type"]
    assert "<canvas" in r_prev.text


def test_fastapi_two_stage_roster_confirmation_flow(tmp_path: Path) -> None:
    ws = _make_isolated_workspace(tmp_path)
    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    project_id = "proj_scan_test"
    proj_dir = ws / "output" / "projects" / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "meta.json").write_text(
        json.dumps(
            {
                "project_id": project_id,
                "name": "两阶段确认测试",
                "camera_angle": "center",
                "created_at": "2026-12-17T00:00:00+00:00",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cam = SyntheticCourtCamera(1280, 720, camera_angle="center")
    calib = cam.build_calibration()
    fps = 15.0

    def _pobs(tid: int, f: int, x_m: float, y_m: float) -> RawPersonTrack:
        fx, fy = court_to_pixel(calib.homography, x_m, y_m)
        return RawPersonTrack(
            track_id=tid,
            frame_idx=f,
            t=f / fps,
            bbox=[fx - 26.0, fy - 130.0, fx + 26.0, fy],
            conf=0.92,
            foot_px=(fx, fy),
            in_court=True,
        )

    # Track 1 (p1: frames 0..29), Track 2 (p2: frames 0..44),
    # Track 3 (p3: duplicate fragment of p1 on frames 30..44),
    # Track 4 (p4: bystander/spectator to exclude on frames 0..29).
    person_tracks: dict[int, list[RawPersonTrack]] = {
        1: [_pobs(1, f, 5.2, 6.2) for f in range(0, 30)],
        2: [_pobs(2, f, 9.8, 6.2) for f in range(0, 45)],
        3: [_pobs(3, f, 5.4, 6.0) for f in range(30, 45)],
        4: [_pobs(4, f, 1.0, 12.5) for f in range(0, 30)],
    }

    p2_fx, p2_fy = court_to_pixel(calib.homography, 9.8, 6.2)
    ball_dets: dict[int, RawBallDet] = {
        f: RawBallDet(
            frame_idx=f,
            t=f / fps,
            bbox=[p2_fx - 10.0, p2_fy - 85.0, p2_fx + 10.0, p2_fy - 65.0],
            conf=0.90,
        )
        for f in range(45)
    }

    raw_tracks = RawVideoTracks(
        fps=fps,
        width=1280,
        height=720,
        duration_sec=3.0,
        sampled_fps=fps,
        ball_dets=ball_dets,
        person_tracks=person_tracks,
        net_flow_scores={},
        track_crops={},
    )
    players = [
        PlayerInfo(id="p1", name="球员1", color="#FF5252"),
        PlayerInfo(id="p2", name="球员2", color="#29B6F6"),
        PlayerInfo(id="p3", name="球员3", color="#66BB6A"),
        PlayerInfo(id="p4", name="路人4", color="#FFA726"),
    ]
    track_to_player = {1: "p1", 2: "p2", 3: "p3", 4: "p4"}
    draft = build_roster_draft(
        raw_tracks=raw_tracks,
        players=players,
        track_to_player=track_to_player,
        video_path=str(proj_dir / "source.mp4"),
        calibration_path=str(proj_dir / "calib.json"),
        scoring_rule="1_2_pickup",
    )
    save_scan_checkpoint(proj_dir, raw_tracks, calib, draft)

    # 1. GET /api/projects/{id}/roster
    r_roster = client.get(f"/api/projects/{project_id}/roster")
    assert r_roster.status_code == 200
    roster_data = r_roster.json()
    assert roster_data["has_scan_checkpoint"] is True
    assert roster_data["roster_sheet_url"] == f"/api/projects/{project_id}/roster/sheet"
    assert len(roster_data["candidates"]) == 4

    # 2. GET /api/projects/{id}/roster/sheet
    r_sheet = client.get(f"/api/projects/{project_id}/roster/sheet")
    assert r_sheet.status_code == 200
    assert r_sheet.headers["content-type"].startswith("image/png")
    assert r_sheet.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 3. POST /api/projects/{id}/process:
    #    - reorder p2 first ("核心控卫") and p1 second ("大前锋")
    #    - merge duplicate p3 into p1
    #    - exclude spectator p4
    r_proc = client.post(
        f"/api/projects/{project_id}/process",
        json={
            "scoring_rule": "2_3_fiba",
            "auto_render": False,
            "candidates": [
                {
                    "id": "p2",
                    "name": "核心控卫",
                    "color": "#29B6F6",
                    "included": True,
                    "merge_into": None,
                    "order": 0,
                },
                {
                    "id": "p1",
                    "name": "大前锋",
                    "color": "#FF5252",
                    "included": True,
                    "merge_into": None,
                    "order": 1,
                },
                {
                    "id": "p3",
                    "name": "球员3",
                    "color": "#66BB6A",
                    "included": True,
                    "merge_into": "p1",
                    "order": 2,
                },
                {
                    "id": "p4",
                    "name": "路人4",
                    "color": "#FFA726",
                    "included": False,
                    "merge_into": None,
                    "order": 3,
                },
            ],
        },
    )
    assert r_proc.status_code == 200
    proc_body = r_proc.json()
    job_id = proc_body["job_id"]
    assert job_id

    # Poll background job until completion
    final_job = None
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        r_job = client.get(f"/api/jobs/{job_id}")
        assert r_job.status_code == 200
        final_job = r_job.json()
        if final_job["status"] in ("completed", "done", "failed"):
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] in ("completed", "done"), f"Process job failed: {final_job}"
    assert final_job["error"] is None

    # 4. Verify updated telemetry.json & strict player ordering / merge / exclusion
    r_tel = client.get(f"/api/projects/{project_id}/telemetry")
    assert r_tel.status_code == 200
    result = AnalysisResult.from_dict(r_tel.json())
    assert [p.id for p in result.players] == ["p2", "p1"]
    assert [p.name for p in result.players] == ["核心控卫", "大前锋"]
    assert result.meta.scoring_rule == "2_3_fiba"
    assert len(result.frames) == 45

    all_frame_pids = {fp.id for fr in result.frames for fp in fr.players}
    assert all_frame_pids == {"p1", "p2"}
    # Late frames (originally track 3 / p3) must now be mapped to merged target p1
    late_frame_pids = {fp.id for fp in result.frames[-1].players}
    assert "p1" in late_frame_pids
    assert "p3" not in late_frame_pids
    assert "p4" not in late_frame_pids


def test_mobile_app_and_web_preview_contract_consistency() -> None:
    expected_files = [
        MOBILE_DIR / "pubspec.yaml",
        MOBILE_DIR / "README.md",
        MOBILE_DIR / "assets" / "demo_telemetry.json",
        MOBILE_DIR / "lib" / "main.dart",
        MOBILE_DIR / "lib" / "models" / "telemetry.dart",
        MOBILE_DIR / "lib" / "services" / "api_client.dart",
        MOBILE_DIR / "lib" / "widgets" / "court_2d_painter.dart",
        MOBILE_DIR / "lib" / "widgets" / "stats_panel.dart",
        MOBILE_DIR / "lib" / "screens" / "home_screen.dart",
        MOBILE_DIR / "lib" / "screens" / "calibration_screen.dart",
        MOBILE_DIR / "lib" / "screens" / "player_review_screen.dart",
        MOBILE_DIR / "lib" / "screens" / "split_preview_screen.dart",
        MOBILE_DIR / "test" / "telemetry_test.dart",
        MOBILE_DIR / "web_preview" / "index.html",
    ]
    for fpath in expected_files:
        assert fpath.is_file(), f"Missing mobile app artifact: {fpath}"

    # Verify bundled offline demo telemetry asset matches Python AnalysisResult schema
    asset_result = AnalysisResult.from_json(MOBILE_DIR / "assets" / "demo_telemetry.json")
    assert len(asset_result.players) >= 5
    assert len(asset_result.games) == 2
    assert len(asset_result.events) >= 5
    assert len(asset_result.frames) >= 300

    # Verify all 16 FIBA landmark IDs match across calibration.py, Dart model, and Web preview
    dart_model_src = (MOBILE_DIR / "lib" / "models" / "telemetry.dart").read_text(encoding="utf-8")
    web_html_src = (MOBILE_DIR / "web_preview" / "index.html").read_text(encoding="utf-8")
    for lm in get_landmark_catalog():
        lid = lm["id"]
        assert lid in dart_model_src, f"Landmark {lid} missing from Dart telemetry.dart"
        assert lid in web_html_src, f"Landmark {lid} missing from web_preview/index.html"

    # Verify key API endpoint paths match FastAPI server routes
    dart_api_src = (MOBILE_DIR / "lib" / "services" / "api_client.dart").read_text(encoding="utf-8")
    for ep_fragment in (
        "/api/health",
        "/api/landmarks",
        "/api/projects",
        "/api/projects/upload",
        "/calibrate",
        "/analyze",
        "/scan",
        "/roster",
        "/process",
        "/export",
        "/api/jobs/",
        "/telemetry",
        "/players",
        "/events/",
        "/video/source",
        "/video/export",
        "/frame0",
    ):
        assert ep_fragment in dart_api_src, f"Endpoint {ep_fragment} missing from api_client.dart"

    for web_ep in (
        "/api/projects/",
        "/calibrate",
        "/scan",
        "/roster",
        "/process",
        "/export",
        "/telemetry",
    ):
        assert web_ep in web_html_src, f"Endpoint {web_ep} missing from web_preview/index.html"

    # Verify camera_angle field is supported in Dart model
    assert "camera_angle" in dart_model_src
