"""End-to-end demo CLI verification (global & focused modes), FFprobe validation,
and RTX 3060 GPU YOLO11 smoke test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from basketball_maker.calibration import default_calibration
from basketball_maker.detector_tracker import HalfCourtDetectorTracker
from basketball_maker.schema import AnalysisResult

PROJECT_ROOT = Path(r"D:\Project\BasketballVideoMaker")
SRC_DIR = PROJECT_ROOT / "src"
OUT_GLOBAL = PROJECT_ROOT / "output" / "demo_global"
OUT_FOCUS = PROJECT_ROOT / "output" / "demo_focus_p1"


def _ffprobe_video(mp4_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_frames",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def _run_cli_demo(output_dir: Path, focus_player: str | None = None) -> Path:
    env = dict(os.environ)
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{prev_py}" if prev_py else str(SRC_DIR)

    cmd = [
        sys.executable,
        "-m",
        "basketball_maker.cli",
        "demo",
        "--output-dir",
        str(output_dir),
    ]
    if focus_player is not None:
        cmd.extend(["--focus-player", focus_player])

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode == 0, f"CLI demo failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    mp4 = output_dir / "demo_9x16.mp4"
    assert mp4.is_file(), f"Expected rendered MP4 at {mp4}"
    return mp4


def test_e2e_demo_global_mode() -> None:
    mp4 = _run_cli_demo(OUT_GLOBAL, focus_player=None)
    assert mp4.stat().st_size > 100_000

    info = _ffprobe_video(mp4)
    stream = info["streams"][0]
    fmt = info["format"]
    assert stream["codec_name"] == "h264"
    assert int(stream["width"]) == 1080
    assert int(stream["height"]) == 1920
    assert float(fmt["duration"]) > 28.0

    # Verify telemetry JSON schema & 2-game structure
    telemetry_path = OUT_GLOBAL / "demo_telemetry.json"
    assert telemetry_path.is_file()
    res = AnalysisResult.from_json(telemetry_path)
    assert len(res.games) == 2
    assert len(res.players) >= 5
    assert len(res.events) >= 5
    assert len(res.frames) >= 300


def test_e2e_demo_focus_player_mode() -> None:
    mp4 = _run_cli_demo(OUT_FOCUS, focus_player="p1")
    assert mp4.stat().st_size > 100_000

    info = _ffprobe_video(mp4)
    stream = info["streams"][0]
    fmt = info["format"]
    assert stream["codec_name"] == "h264"
    assert int(stream["width"]) == 1080
    assert int(stream["height"]) == 1920
    assert float(fmt["duration"]) > 28.0


def test_gpu_yolo11_detector_tracker_smoke_5_frames() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for smoke test"

    demo_src = OUT_FOCUS / "demo_halfcourt.mp4"
    if not demo_src.is_file():
        demo_src = OUT_GLOBAL / "demo_halfcourt.mp4"
    if not demo_src.is_file():
        _run_cli_demo(OUT_FOCUS, focus_player="p1")
        demo_src = OUT_FOCUS / "demo_halfcourt.mp4"

    calib = default_calibration(1280, 720)
    torch.cuda.empty_cache()
    mem_before = torch.cuda.memory_allocated(0)

    tracker = HalfCourtDetectorTracker(
        model_path="yolo11s.pt",
        device="cuda:0",
        use_fp16=True,
        imgsz=640,
    )
    tracks = tracker.process_video(demo_src, calib, max_frames=5)

    assert tracker._model is None
    assert tracks.width == 1280
    assert tracks.height == 720
    assert tracks.fps > 0

    mem_after = torch.cuda.memory_allocated(0)
    # VRAM should be released cleanly after process_video finishes (allow tiny PyTorch cache overhead)
    assert (mem_after - mem_before) < 64 * 1024 * 1024
