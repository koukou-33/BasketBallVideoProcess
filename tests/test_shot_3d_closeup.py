"""Unit tests for 3D court shot close-up ballistics, bank detection, rigged models, and CLI."""

from __future__ import annotations

import numpy as np
import pytest

from basketball_maker.cli import build_parser
from basketball_maker.rigged_athlete import DEFAULT_GLB_PATH, RiggedGLBModel, evaluate_basketball_bones
from basketball_maker.shot_3d_closeup import (
    BACKBOARD_Y,
    BALL_RADIUS,
    GRAVITY,
    RIM_X,
    RIM_Y,
    RIM_Z,
    ShotTrajectory3D,
    _detect_bank_shot_from_telemetry,
)
from basketball_maker.smpl_reconstructor import SMPLPlayerSequence


def test_shot_trajectory_direct_and_bank_endpoints() -> None:
    rel = np.array([12.8, 5.2, 2.48], dtype=np.float32)
    bank = np.array([7.95, BACKBOARD_Y + BALL_RADIUS, 3.45], dtype=np.float32)
    rim = np.array([RIM_X, RIM_Y, RIM_Z], dtype=np.float32)
    t_rel, t_bank, t_swish = 6.50, 7.65, 7.83

    dt1 = t_bank - t_rel
    dt2 = t_swish - t_bank
    vel0 = np.array(
        [
            (bank[0] - rel[0]) / dt1,
            (bank[1] - rel[1]) / dt1,
            (bank[2] - rel[2] + 0.5 * GRAVITY * dt1 * dt1) / dt1,
        ],
        dtype=np.float32,
    )
    vel_reb = np.array(
        [
            (rim[0] - bank[0]) / dt2,
            (rim[1] - bank[1]) / dt2,
            (rim[2] - bank[2] + 0.5 * GRAVITY * dt2 * dt2) / dt2,
        ],
        dtype=np.float32,
    )

    traj = ShotTrajectory3D(
        release_pos=rel,
        rim_pos=rim,
        vel0=vel0,
        t_release=t_rel,
        t_swish=t_swish,
        apex_z=4.6,
        distance_m=6.8,
        launch_deg=48.0,
        entry_deg=46.0,
        points=3,
        shooter_id="p4",
        shooter_name="29号",
        bank_pos=bank,
        t_bank=t_bank,
        vel_rebound=vel_reb,
    )

    assert traj.is_bank_shot is True
    assert np.allclose(traj.ball_pos(t_rel), rel, atol=1e-4)
    assert np.allclose(traj.ball_pos(t_bank), bank, atol=1e-4)
    assert np.allclose(traj.ball_pos(t_swish), rim, atol=1e-4)
    # Post-swish ball drops below rim height
    assert float(traj.ball_pos(t_swish + 0.15)[2]) < RIM_Z


def test_detect_bank_shot_descending_3pt_and_rising_layup() -> None:
    cal = {
        "image_width": 1920.0,
        "image_height": 1080.0,
        "backboard_bbox": [760.0, 200.0, 920.0, 336.0],
        "rim_bbox": [824.0, 308.0, 888.0, 372.0],
    }

    def _mk_frame(t: float, cx: float, cy: float) -> dict:
        return {
            "t": t,
            "ball": {
                "bbox": [
                    (cx - 12.0) / 1920.0,
                    (cy - 12.0) / 1080.0,
                    (cx + 12.0) / 1920.0,
                    (cy + 12.0) / 1080.0,
                ]
            },
        }

    # Case A: Descending 3PT bank shot hitting upper-left glass and rebounding right into rim
    frames_3pt = [
        _mk_frame(7.57, 780.0, 210.0),
        _mk_frame(7.60, 784.0, 228.0),
        _mk_frame(7.63, 788.0, 246.0),
        _mk_frame(7.67, 795.0, 263.0),
        _mk_frame(7.70, 807.0, 274.0),
        _mk_frame(7.73, 822.0, 289.0),
        _mk_frame(7.77, 840.0, 308.0),
        _mk_frame(7.80, 852.0, 342.0),
        _mk_frame(7.83, 850.0, 372.0),
    ]
    res_3pt = _detect_bank_shot_from_telemetry({"calibration": cal, "frames": frames_3pt}, 6.50, 7.80)
    assert res_3pt is not None
    t_bank, bpos, t_sw = res_3pt
    assert 7.60 <= t_bank <= 7.74
    assert bpos[1] == pytest.approx(BACKBOARD_Y + BALL_RADIUS, abs=1e-4)
    assert t_sw > t_bank

    # Case B: Rising soft bank layup kissing glass near apex & dropping into rim
    frames_layup = [
        _mk_frame(22.40, 886.0, 290.0),
        _mk_frame(22.47, 868.0, 274.0),
        _mk_frame(22.53, 856.0, 263.0),
        _mk_frame(22.60, 848.0, 258.0),
        _mk_frame(22.67, 846.0, 266.0),
        _mk_frame(22.73, 850.0, 286.0),
        _mk_frame(22.80, 855.0, 325.0),
        _mk_frame(22.87, 858.0, 368.0),
    ]
    res_layup = _detect_bank_shot_from_telemetry({"calibration": cal, "frames": frames_layup}, 22.25, 22.84)
    assert res_layup is not None
    assert 22.50 <= res_layup[0] <= 22.70


def test_smpl_sequence_interpolation() -> None:
    v0 = np.zeros((10, 3), dtype=np.float32)
    v1 = np.ones((10, 3), dtype=np.float32)
    seq = SMPLPlayerSequence(
        player_id="p4",
        times=np.array([1.0, 2.0], dtype=np.float32),
        verts_local=np.stack([v0, v1], axis=0),
        head_local=np.array([[0, 0, 1.7], [0, 0, 1.9]], dtype=np.float32),
        lhand_local=np.array([[0, 0, 1.2], [0, 0, 2.2]], dtype=np.float32),
        rhand_local=np.array([[0, 0, 1.1], [0, 0, 1.3]], dtype=np.float32),
        jump_z=np.array([0.0, 0.5], dtype=np.float32),
    )
    vm, hm, lhm, rhm, jzm = seq.sample(1.5)
    assert np.allclose(vm, 0.5)
    assert hm[2] == pytest.approx(1.8)
    assert lhm[2] == pytest.approx(1.7)
    assert rhm[2] == pytest.approx(1.2)
    assert jzm == pytest.approx(0.25)


@pytest.mark.skipif(not DEFAULT_GLB_PATH.is_file(), reason="Xbot.glb asset not present")
def test_rigged_glb_model_loads_and_evaluates_bones() -> None:
    model = RiggedGLBModel(DEFAULT_GLB_PATH)
    assert model.num_joints == 67
    assert model.positions.shape[0] > 20000
    assert "run" in model.clips and "idle" in model.clips
    for mode in ("layup", "shooter", "contest", "other"):
        mats, keys = evaluate_basketball_bones(model, mode, phase=0.1, jump_z=0.35, speed_mps=2.5, sim_t=1.2)
        assert mats.shape == (67, 4, 4)
        assert np.all(np.isfinite(mats))
        assert "Head" in keys and "RightHand" in keys


def test_cli_parser_accepts_shot3d_subcommand() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "shot3d",
            "--video",
            "in.mp4",
            "--telemetry",
            "tel.json",
            "--output",
            "out.mp4",
            "--layout",
            "split_9x16",
            "--body-model",
            "smpl",
        ]
    )
    assert args.command == "shot3d"
    assert args.layout == "split_9x16"
    assert args.body_model == "smpl"


def test_patch_android_manifest_script(tmp_path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "patch_android_manifest",
        "D:/Project/BasketballVideoMaker/scripts/patch_android_manifest.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    manifest = tmp_path / "android" / "app" / "src" / "main" / "AndroidManifest.xml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android">\n'
        '    <application android:label="old_name">\n'
        '    </application>\n'
        '</manifest>\n',
        encoding="utf-8",
    )
    mod.patch_android_project(tmp_path)
    patched = manifest.read_text(encoding="utf-8")
    assert 'android:usesCleartextTraffic="true"' in patched
    assert 'android.permission.INTERNET' in patched
    assert 'android.permission.READ_MEDIA_VIDEO' in patched
    assert 'android:label="篮球AI剪辑"' in patched


def test_server_shot3d_endpoint_validation(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from basketball_maker.server import create_app

    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    r_bad = client.post("/api/projects/demo/shot3d", json={"layout": "invalid"})
    assert r_bad.status_code == 400
    r_bad2 = client.post("/api/projects/demo/shot3d", json={"body_model": "invalid"})
    assert r_bad2.status_code == 400
    r_missing = client.get("/api/projects/demo/shot3d/not_found.mp4")
    assert r_missing.status_code == 404
