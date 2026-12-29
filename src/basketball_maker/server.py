"""FastAPI LAN AI Server for BasketballVideoMaker.

Exposes the local RTX 3060 basketball analysis, oblique court calibration,
player/event editing, and 9:16 split-screen export pipeline over LAN Wi-Fi
so the Flutter mobile app and zero-install web preview can communicate directly
with the local PC engine.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import re
import shutil
import socket
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import calibration as calib_mod
from .analytics import aggregate_stats, score_points_for_shot
from .schema import AnalysisResult, CourtCalibration, PlayerInfo

PathLike = Union[str, Path]

DEFAULT_WORKSPACE_DIR = "D:/Project/BasketballVideoMaker"
_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# Fallback extended FIBA half-court landmark definitions (in meters)
# Used only if calibration.py has not yet been upgraded with get_landmark_catalog().
_FALLBACK_LANDMARKS: list[tuple[str, str, float, float]] = [
    ("baseline_left", "底线左角 (0.0m, 0.0m)", 0.0, 0.0),
    ("baseline_right", "底线右角 (15.0m, 0.0m)", 15.0, 0.0),
    ("paint_baseline_left", "油漆区底线左角 (5.05m, 0.0m)", 5.05, 0.0),
    ("paint_baseline_right", "油漆区底线右角 (9.95m, 0.0m)", 9.95, 0.0),
    ("ft_elbow_left", "罚球线左肘 (5.05m, 5.8m)", 5.05, 5.8),
    ("ft_elbow_right", "罚球线右肘 (9.95m, 5.8m)", 9.95, 5.8),
    ("ft_center", "罚球线中点 (7.5m, 5.8m)", 7.5, 5.8),
    ("rim_ground", "篮筐正下方地面 (7.5m, 1.575m)", 7.5, 1.575),
    ("three_pt_left_corner", "左侧底角三分线交点 (0.9m, 2.99m)", 0.9, 2.99),
    ("three_pt_right_corner", "右侧底角三分线交点 (14.1m, 2.99m)", 14.1, 2.99),
    ("three_pt_left_wing", "左翼45度三分线 (2.73m, 6.35m)", 2.73, 6.35),
    ("three_pt_right_wing", "右翼45度三分线 (12.27m, 6.35m)", 12.27, 6.35),
    ("three_pt_top", "弧顶三分线中点 (7.5m, 8.325m)", 7.5, 8.325),
    ("halfcourt_left", "中线左边线 (0.0m, 14.0m)", 0.0, 14.0),
    ("halfcourt_center", "中线中圈圆心 (7.5m, 14.0m)", 7.5, 14.0),
    ("halfcourt_right", "中线右边线 (15.0m, 14.0m)", 15.0, 14.0),
]


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------


class CalibrationPointIn(BaseModel):
    landmark_id: str
    x_px: float
    y_px: float
    x_m: Optional[float] = None
    y_m: Optional[float] = None


class CalibrateRequest(BaseModel):
    points: list[CalibrationPointIn]
    rim_bbox: list[float] = Field(..., min_length=4, max_length=4)
    backboard_bbox: list[float] = Field(..., min_length=4, max_length=4)
    image_width: Optional[int] = None
    image_height: Optional[int] = None


class AnalyzeRequest(BaseModel):
    scoring_rule: str = "2_3_fiba"
    model_path: str = "yolo11s.pt"
    ball_model_path: Optional[str] = None
    use_deep_reid: bool = False
    device: Optional[str] = None
    max_frames: Optional[int] = None
    window_sec: float = 12.0
    step_sec: float = 2.0
    min_game_sec: float = 20.0
    use_default_calibration: bool = False


class MergePlayerOp(BaseModel):
    source_id: str
    target_id: str


class PlayersPatchRequest(BaseModel):
    rename: dict[str, str] = Field(default_factory=dict)
    merge: list[MergePlayerOp] = Field(default_factory=list)


class EventPatchRequest(BaseModel):
    player_id: Optional[str] = None
    type: Optional[str] = None
    points: Optional[int] = None
    description: Optional[str] = None
    deleted: bool = False


class ExportRequest(BaseModel):
    focus_player_id: Optional[str] = None
    scoring_rule: Optional[str] = None
    outro_sec: float = 7.0
    prefer_nvenc: bool = True


class Shot3DRequest(BaseModel):
    event_id: Optional[str] = None
    focus_player_id: Optional[str] = None
    layout: str = "split_9x16"
    body_model: str = "smpl"
    t_release: Optional[float] = None
    t_swish: Optional[float] = None
    prefer_nvenc: bool = True


class ScanRequest(BaseModel):
    scoring_rule: str = "2_3_fiba"
    model_path: str = "yolo11s.pt"
    ball_model_path: Optional[str] = None
    use_deep_reid: bool = False
    device: Optional[str] = None
    max_frames: Optional[int] = None
    min_active_frames: int = 5
    use_default_calibration: bool = False


class CandidatePlayerIn(BaseModel):
    id: str
    name: str
    color: str = "#38BDF8"
    avatar_path: Optional[str] = None
    track_ids: list[int] = Field(default_factory=list)
    frame_count: int = 0
    duration_sec: float = 0.0
    included: bool = True
    merge_into: Optional[str] = None
    order: int = 0
    jersey_hex: str = ""
    color_group: str = ""
    color_sort_key: float = 0.0


class ProcessRequest(BaseModel):
    candidates: Optional[list[CandidatePlayerIn]] = None
    scoring_rule: Optional[str] = None
    window_sec: float = 12.0
    step_sec: float = 2.0
    min_game_sec: float = 20.0
    focus_player_id: Optional[str] = None
    outro_sec: float = 7.0
    prefer_nvenc: bool = True
    auto_render: bool = False


class DetectSegmentsRequest(BaseModel):
    min_segment_sec: float = 8.0
    scene_threshold: float = 0.34
    sample_fps: float = 2.0


class SegmentSpecIn(BaseModel):
    start_sec: float
    end_sec: float
    name: Optional[str] = None
    reason: Optional[str] = None


class SplitProjectRequest(BaseModel):
    segments: Optional[list[SegmentSpecIn]] = None
    min_segment_sec: float = 8.0
    scene_threshold: float = 0.34
    sample_fps: float = 2.0


class MergeSessionRequest(BaseModel):
    project_ids: list[str]
    title: str = "合并多段比赛统计"
    name_aliases: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# System / Hardware / Network Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _discover_lan_ips() -> list[str]:
    """Return local non-loopback IPv4 addresses sorted with private LAN IPs first."""
    candidates: list[str] = []

    # 1. Preferred outbound interface IP via UDP connect (no packets sent)
    for target in (("10.255.255.255", 1), ("8.8.8.8", 80)):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.settimeout(0.2)
            sock.connect(target)
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                if ip not in candidates:
                    candidates.append(ip)
        except OSError:
            pass
        finally:
            sock.close()

    # 2. All local hostname IPv4 bindings
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                if ip not in candidates:
                    candidates.append(ip)
    except OSError:
        pass

    def _lan_priority(ip: str) -> tuple[int, str]:
        if ip.startswith("192.168."):
            return (0, ip)
        if ip.startswith("10."):
            return (1, ip)
        if ip.startswith("172."):
            parts = ip.split(".")
            if len(parts) >= 2 and parts[1].isdigit() and 16 <= int(parts[1]) <= 31:
                return (2, ip)
        return (3, ip)

    return sorted(candidates, key=_lan_priority)


class _HardwareProbeCache:
    """Thread-safe one-time probe for CUDA GPU & FFmpeg NVENC availability."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached: Optional[dict[str, Any]] = None

    def get(self) -> dict[str, Any]:
        with self._lock:
            if self._cached is not None:
                return dict(self._cached)

            cuda_available = False
            gpu_name = "CPU"
            try:
                import torch  # type: ignore

                cuda_available = bool(torch.cuda.is_available())
                if cuda_available:
                    gpu_name = str(torch.cuda.get_device_name(0))
            except Exception:
                cuda_available = False
                gpu_name = "CPU"

            ffmpeg_nvenc = False
            try:
                from .renderer_9x16 import _check_ffmpeg_available, _probe_nvenc

                ffmpeg_bin = _check_ffmpeg_available()
                ffmpeg_nvenc = bool(_probe_nvenc(ffmpeg_bin))
            except Exception:
                ffmpeg_nvenc = False

            self._cached = {
                "cuda_available": cuda_available,
                "gpu_name": gpu_name,
                "ffmpeg_nvenc": ffmpeg_nvenc,
            }
            return dict(self._cached)


# ---------------------------------------------------------------------------
# Calibration & Landmark Helpers
# ---------------------------------------------------------------------------


def _get_landmark_catalog() -> list[dict[str, Any]]:
    """Return FIBA half-court landmark catalog from calibration.py (with fallback)."""
    w_m, l_m = calib_mod.FIBA_COURT_SIZE_M
    get_cat = getattr(calib_mod, "get_landmark_catalog", None)
    if callable(get_cat):
        raw = get_cat()
        normalized: list[dict[str, Any]] = []
        for item in raw:
            xm = float(item["x_m"])
            ym = float(item["y_m"])
            normalized.append(
                {
                    "id": str(item["id"]),
                    "label": str(item.get("label", item["id"])),
                    "x_m": round(xm, 4),
                    "y_m": round(ym, 4),
                    "x_norm": round(float(item.get("x_norm", xm / w_m)), 5),
                    "y_norm": round(float(item.get("y_norm", ym / l_m)), 5),
                }
            )
        return normalized

    # Fallback when calibration.py only exposes FIBA_LANDMARKS_M
    catalog: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lid, label, xm, ym in _FALLBACK_LANDMARKS:
        seen.add(lid)
        catalog.append(
            {
                "id": lid,
                "label": label,
                "x_m": round(xm, 4),
                "y_m": round(ym, 4),
                "x_norm": round(xm / w_m, 5),
                "y_norm": round(ym / l_m, 5),
            }
        )
    for lid, xy in getattr(calib_mod, "FIBA_LANDMARKS_M", {}).items():
        if lid not in seen:
            xm, ym = float(xy[0]), float(xy[1])
            catalog.append(
                {
                    "id": lid,
                    "label": lid,
                    "x_m": round(xm, 4),
                    "y_m": round(ym, 4),
                    "x_norm": round(xm / w_m, 5),
                    "y_norm": round(ym / l_m, 5),
                }
            )
    return catalog


def _estimate_camera_angle_fallback(
    H: Sequence[Sequence[float]],
    image_width: int,
    image_height: int,
    court_size_m: tuple[float, float] = calib_mod.FIBA_COURT_SIZE_M,
) -> str:
    est_fn = getattr(calib_mod, "estimate_camera_view_angle", None)
    if callable(est_fn):
        try:
            return str(est_fn(H, image_width, image_height, court_size_m))
        except TypeError:
            return str(est_fn(H, image_width, image_height))

    # Project bottom-center of image (closest ground point to camera) into court meters
    cx_m, _ = calib_mod.project_point_meters(H, 0.5 * float(image_width), float(image_height))
    half_w = 0.5 * float(court_size_m[0])
    offset = cx_m - half_w
    if offset <= -2.0:
        return "left"
    if offset >= 2.0:
        return "right"
    return "center"


def _compute_calibration_from_request(
    req: CalibrateRequest,
    image_width: int,
    image_height: int,
) -> tuple[CourtCalibration, float, str]:
    """Compute CourtCalibration, mean reprojection error (m), and camera_angle."""
    if len(req.points) < 4:
        raise HTTPException(
            status_code=400,
            detail=f"At least 4 court landmarks are required for calibration, got {len(req.points)}.",
        )

    catalog_map = {item["id"]: (item["x_m"], item["y_m"]) for item in _get_landmark_catalog()}
    fiba_map = getattr(calib_mod, "FIBA_LANDMARKS_M", {})

    landmark_points_px: dict[str, list[float]] = {}
    pts_px: list[list[float]] = []
    pts_m: list[list[float]] = []
    all_known_in_calib = True

    for pt in req.points:
        lid = str(pt.landmark_id).strip()
        if lid in landmark_points_px:
            raise HTTPException(status_code=400, detail=f"Duplicate landmark_id: {lid}")
        px_pair = [float(pt.x_px), float(pt.y_px)]
        landmark_points_px[lid] = px_pair
        pts_px.append(px_pair)

        if pt.x_m is not None and pt.y_m is not None:
            pts_m.append([float(pt.x_m), float(pt.y_m)])
            if lid not in fiba_map:
                all_known_in_calib = False
        elif lid in fiba_map:
            pts_m.append([float(fiba_map[lid][0]), float(fiba_map[lid][1])])
        elif lid in catalog_map:
            pts_m.append([float(catalog_map[lid][0]), float(catalog_map[lid][1])])
            all_known_in_calib = False
        else:
            raise HTTPException(status_code=400, detail=f"Unknown landmark_id: {lid}")

    rim_bbox = [float(v) for v in req.rim_bbox]
    backboard_bbox = [float(v) for v in req.backboard_bbox]

    build_fn = getattr(calib_mod, "build_calibration_from_landmarks", None)
    if callable(build_fn) and all_known_in_calib:
        try:
            calib, reproj_err = build_fn(
                image_width=int(image_width),
                image_height=int(image_height),
                landmark_points_px=landmark_points_px,
                rim_bbox=rim_bbox,
                backboard_bbox=backboard_bbox,
            )
            camera_angle = str(
                getattr(calib, "camera_angle", None)
                or _estimate_camera_angle_fallback(calib.homography, image_width, image_height)
            )
            return calib, float(reproj_err), camera_angle
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Fallback path when calibration.py doesn't expose build_calibration_from_landmarks yet
    try:
        H = calib_mod.compute_homography(pts_px, pts_m)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    errors = []
    for (px, py), (mx, my) in zip(pts_px, pts_m):
        pred_x, pred_y = calib_mod.project_point_meters(H, px, py)
        errors.append(math.hypot(pred_x - mx, pred_y - my))
    reproj_err = float(np.mean(errors)) if errors else 0.0

    court_polygon_px = calib_mod.compute_court_polygon_px(H, int(image_width), int(image_height))
    camera_angle = _estimate_camera_angle_fallback(H, int(image_width), int(image_height))

    calib_kwargs: dict[str, Any] = {
        "image_width": int(image_width),
        "image_height": int(image_height),
        "court_points_px": pts_px,
        "court_points_m": pts_m,
        "homography": H,
        "rim_bbox": rim_bbox,
        "backboard_bbox": backboard_bbox,
        "rim_court_xy": list(calib_mod.FIBA_RIM_NORM),
        "court_polygon_px": court_polygon_px,
    }
    if "camera_angle" in getattr(CourtCalibration, "__dataclass_fields__", {}):
        calib_kwargs["camera_angle"] = camera_angle

    calib = CourtCalibration(**calib_kwargs)
    return calib, reproj_err, camera_angle


# ---------------------------------------------------------------------------
# Background Job Store
# ---------------------------------------------------------------------------


class JobStore:
    """Thread-safe in-memory store for background analysis and export jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create(self, job_type: str, project_id: str, message: str = "任务已排队") -> dict[str, Any]:
        job_id = f"{job_type}_{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        job = {
            "job_id": job_id,
            "type": job_type,
            "project_id": project_id,
            "status": "queued",
            "progress": 0.0,
            "message": message,
            "result_url": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._jobs[job_id] = job
            return dict(job)

    def update(self, job_id: str, **fields: Any) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.update(fields)
            job["updated_at"] = _utc_now_iso()
            return dict(job)

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else dict(job)


# ---------------------------------------------------------------------------
# Project Storage & Demo Resolution
# ---------------------------------------------------------------------------


class ProjectStore:
    """Manages uploaded projects under <workspace>/output/projects and built-in demo."""

    def __init__(self, workspace_dir: PathLike) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.output_dir = self.workspace_dir / "output"
        self.projects_dir = self.output_dir / "projects"
        self.sessions_dir = self.output_dir / "sessions"
        self._demo_lock = threading.Lock()

    def _validate_project_id(self, project_id: str) -> str:
        pid = str(project_id).strip()
        if not _PROJECT_ID_RE.match(pid):
            raise HTTPException(status_code=400, detail=f"Invalid project_id: {project_id!r}")
        return pid

    def _find_existing_demo_dir(self) -> Optional[Path]:
        for name in ("demo_focus_p1", "demo_global"):
            cand = self.output_dir / name
            if cand.is_dir() and (
                (cand / "demo_telemetry.json").is_file()
                or (cand / "telemetry.json").is_file()
                or (cand / "demo_halfcourt.mp4").is_file()
            ):
                return cand
        return None

    def ensure_demo_dir(self, generate_if_missing: bool = True) -> Path:
        existing = self._find_existing_demo_dir()
        if existing is not None:
            return existing
        demo_dir = self.output_dir / "demo_focus_p1"
        if not generate_if_missing:
            return demo_dir
        with self._demo_lock:
            existing = self._find_existing_demo_dir()
            if existing is not None:
                return existing
            demo_dir.mkdir(parents=True, exist_ok=True)
            from .synthetic_demo import generate_demo_dataset

            generate_demo_dataset(output_dir=str(demo_dir), scoring_rule="1_2_pickup")
            return demo_dir

    def get_project_dir(self, project_id: str, must_exist: bool = True, ensure_demo: bool = True) -> Path:
        pid = self._validate_project_id(project_id)
        if pid == "demo":
            return self.ensure_demo_dir(generate_if_missing=ensure_demo)
        pdir = self.projects_dir / pid
        if must_exist and not pdir.is_dir():
            raise HTTPException(status_code=404, detail=f"Project not found: {pid}")
        return pdir

    def _meta_path(self, proj_dir: Path) -> Path:
        return proj_dir / "project.json"

    def read_meta(self, proj_dir: Path) -> dict[str, Any]:
        mp = self._meta_path(proj_dir)
        if mp.is_file():
            try:
                with mp.open("r", encoding="utf-8") as fh:
                    return json.load(fh)
            except Exception:
                return {}
        return {}

    def write_meta(self, proj_dir: Path, meta: dict[str, Any]) -> None:
        proj_dir.mkdir(parents=True, exist_ok=True)
        mp = self._meta_path(proj_dir)
        with mp.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)

    def find_source_video(self, proj_dir: Path) -> Optional[Path]:
        meta = self.read_meta(proj_dir)
        vname = meta.get("video_filename")
        if vname:
            cand = proj_dir / vname
            if cand.is_file():
                return cand
        for fixed in ("source.mp4", "demo_halfcourt.mp4"):
            cand = proj_dir / fixed
            if cand.is_file():
                return cand
        if proj_dir.is_dir():
            for p in sorted(proj_dir.iterdir()):
                if (
                    p.is_file()
                    and p.suffix.lower() in _VIDEO_EXTENSIONS
                    and not p.stem.startswith("export")
                    and not p.stem.endswith("_9x16")
                ):
                    return p
        return None

    def find_export_video(self, proj_dir: Path) -> Optional[Path]:
        meta = self.read_meta(proj_dir)
        ename = meta.get("export_filename")
        if ename:
            cand = proj_dir / ename
            if cand.is_file():
                return cand
        for fixed in ("export.mp4", "demo_9x16.mp4"):
            cand = proj_dir / fixed
            if cand.is_file():
                return cand
        if proj_dir.is_dir():
            exports = [
                p
                for p in proj_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() == ".mp4"
                and (p.stem.startswith("export") or p.stem.endswith("_9x16"))
            ]
            if exports:
                exports.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                return exports[0]
        return None

    def find_telemetry_path(self, proj_dir: Path) -> Optional[Path]:
        for name in ("telemetry.json", "demo_telemetry.json"):
            cand = proj_dir / name
            if cand.is_file():
                return cand
        return None

    def get_telemetry_write_path(self, project_id: str, proj_dir: Path) -> Path:
        existing = self.find_telemetry_path(proj_dir)
        if existing is not None:
            return existing
        return proj_dir / ("demo_telemetry.json" if project_id == "demo" else "telemetry.json")

    def find_calib_path(self, proj_dir: Path) -> Optional[Path]:
        for name in ("calib.json", "calibration.json"):
            cand = proj_dir / name
            if cand.is_file():
                return cand
        return None

    def find_scan_tracks_path(self, proj_dir: Path) -> Optional[Path]:
        cand = proj_dir / "scan_tracks.pkl"
        return cand if cand.is_file() else None

    def find_roster_path(self, proj_dir: Path) -> Optional[Path]:
        for name in ("roster_confirmed.json", "roster_draft.json"):
            cand = proj_dir / name
            if cand.is_file():
                return cand
        return None

    def find_roster_sheet_path(self, proj_dir: Path) -> Optional[Path]:
        cand = proj_dir / "roster_sheet.png"
        return cand if cand.is_file() else None

    def resolve_avatar_file(
        self,
        proj_dir: Path,
        player_id: str,
        avatar_path: Optional[str] = None,
    ) -> Optional[Path]:
        if avatar_path:
            direct = Path(avatar_path)
            if direct.is_file():
                return direct
            fname = direct.name
            if fname:
                cand = proj_dir / "avatars" / fname
                if cand.is_file():
                    return cand
        avatars_dir = proj_dir / "avatars"
        for ext in (".png", ".jpg", ".jpeg"):
            cand = avatars_dir / f"{player_id}{ext}"
            if cand.is_file():
                return cand
        return None

    def resolve_avatar_url(
        self,
        project_id: str,
        proj_dir: Path,
        player_id: str,
        avatar_path: Optional[str] = None,
    ) -> Optional[str]:
        avatars_dir = proj_dir / "avatars"
        if avatar_path:
            fname = Path(avatar_path).name
            if fname and (avatars_dir / fname).is_file():
                return f"/api/projects/{project_id}/avatars/{fname}"
        for ext in (".png", ".jpg", ".jpeg"):
            cand = avatars_dir / f"{player_id}{ext}"
            if cand.is_file():
                return f"/api/projects/{project_id}/avatars/{cand.name}"
        return None

    def load_calibration(self, proj_dir: Path) -> Optional[CourtCalibration]:
        cpath = self.find_calib_path(proj_dir)
        if cpath is not None:
            return calib_mod.load_calibration(cpath)
        tpath = self.find_telemetry_path(proj_dir)
        if tpath is not None:
            try:
                res = AnalysisResult.from_json(tpath)
                return res.calibration
            except Exception:
                return None
        return None

    def extract_frame0(self, proj_dir: Path, force: bool = False) -> Optional[tuple[Path, dict[str, Any]]]:
        """Extract frame 0 as frame0.jpg and return video properties."""
        frame0_path = proj_dir / "frame0.jpg"
        video_path = self.find_source_video(proj_dir)
        if video_path is None:
            if frame0_path.is_file():
                img = cv2.imread(str(frame0_path))
                if img is not None:
                    h, w = img.shape[:2]
                    return frame0_path, {"width": int(w), "height": int(h)}
            return None

        if frame0_path.is_file() and not force:
            img = cv2.imread(str(frame0_path))
            if img is not None:
                h, w = img.shape[:2]
                return frame0_path, {"width": int(w), "height": int(h)}

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            h, w = frame.shape[:2]
            proj_dir.mkdir(parents=True, exist_ok=True)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok_enc:
                return None
            frame0_path.write_bytes(buf.tobytes())
            duration_sec = round(frame_count / fps, 3) if (fps > 0 and frame_count > 0) else 0.0
            return frame0_path, {
                "width": int(w),
                "height": int(h),
                "fps": round(fps, 3),
                "duration_sec": duration_sec,
            }
        finally:
            cap.release()

    def infer_image_dimensions(self, proj_dir: Path) -> tuple[int, int]:
        meta = self.read_meta(proj_dir)
        if meta.get("width") and meta.get("height"):
            return int(meta["width"]), int(meta["height"])
        extracted = self.extract_frame0(proj_dir)
        if extracted is not None:
            _, info = extracted
            if info.get("width") and info.get("height"):
                return int(info["width"]), int(info["height"])
        calib = self.load_calibration(proj_dir)
        if calib is not None:
            return int(calib.image_width), int(calib.image_height)
        return (1280, 720)

    def summarize_project(self, project_id: str, proj_dir: Path) -> dict[str, Any]:
        meta = self.read_meta(proj_dir)
        video_path = self.find_source_video(proj_dir)
        export_path = self.find_export_video(proj_dir)
        telemetry_path = self.find_telemetry_path(proj_dir)
        calib_path = self.find_calib_path(proj_dir)

        camera_angle = meta.get("camera_angle")
        if not camera_angle and calib_path is not None:
            try:
                with calib_path.open("r", encoding="utf-8") as fh:
                    cdata = json.load(fh)
                camera_angle = cdata.get("camera_angle")
            except Exception:
                camera_angle = None
        if not camera_angle and telemetry_path is not None:
            try:
                with telemetry_path.open("r", encoding="utf-8") as fh:
                    tdata = json.load(fh)
                camera_angle = (tdata.get("calibration") or {}).get("camera_angle")
            except Exception:
                camera_angle = None
        camera_angle = str(camera_angle or "center")

        created_at = meta.get("created_at")
        if not created_at:
            ref = telemetry_path or video_path or proj_dir
            if ref.exists():
                created_at = datetime.fromtimestamp(
                    ref.stat().st_mtime, tz=timezone.utc
                ).isoformat(timespec="seconds")
            else:
                created_at = _utc_now_iso()

        default_name = "示例半场比赛 (Demo)" if project_id == "demo" else project_id
        has_calib = calib_path is not None or telemetry_path is not None
        has_scan_checkpoint = self.find_scan_tracks_path(proj_dir) is not None
        has_roster = self.find_roster_path(proj_dir) is not None or telemetry_path is not None

        summary: dict[str, Any] = {
            "project_id": project_id,
            "name": str(meta.get("name") or default_name),
            "has_video": video_path is not None,
            "has_calibration": has_calib,
            "has_telemetry": telemetry_path is not None,
            "has_export": export_path is not None,
            "has_scan_checkpoint": has_scan_checkpoint,
            "has_roster": has_roster,
            "camera_angle": camera_angle,
            "created_at": str(created_at),
            "parent_project_id": meta.get("parent_project_id"),
            "segment_index": meta.get("segment_index"),
        }
        if meta.get("segment_start_sec") is not None:
            summary["segment_start_sec"] = float(meta["segment_start_sec"])
        if meta.get("segment_end_sec") is not None:
            summary["segment_end_sec"] = float(meta["segment_end_sec"])
        if meta.get("width") and meta.get("height"):
            summary["width"] = int(meta["width"])
            summary["height"] = int(meta["height"])
        if meta.get("fps"):
            summary["fps"] = float(meta["fps"])
        if meta.get("duration_sec"):
            summary["duration_sec"] = float(meta["duration_sec"])
        return summary

    def list_projects(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []

        # Built-in demo project (always exposed first)
        demo_dir = self._find_existing_demo_dir()
        if demo_dir is not None:
            items.append(self.summarize_project("demo", demo_dir))
        else:
            items.append(
                {
                    "project_id": "demo",
                    "name": "示例半场比赛 (Demo)",
                    "has_video": True,
                    "has_calibration": True,
                    "has_telemetry": True,
                    "has_export": False,
                    "has_scan_checkpoint": False,
                    "has_roster": True,
                    "camera_angle": "center",
                    "created_at": _utc_now_iso(),
                    "parent_project_id": None,
                    "segment_index": None,
                }
            )

        # User uploaded projects
        if self.projects_dir.is_dir():
            proj_dirs = [p for p in self.projects_dir.iterdir() if p.is_dir() and _PROJECT_ID_RE.match(p.name)]
            proj_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for pdir in proj_dirs:
                if pdir.name == "demo":
                    continue
                items.append(self.summarize_project(pdir.name, pdir))
        return items


# ---------------------------------------------------------------------------
# Telemetry Mutation Helpers
# ---------------------------------------------------------------------------


def _serialize_stats_maps(
    result: AnalysisResult,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    game_stats_dict = {
        str(gid): {str(pid): st.to_dict() for pid, st in roster_stats.items()}
        for gid, roster_stats in result.game_stats.items()
    }
    total_stats_dict = {str(pid): st.to_dict() for pid, st in result.total_stats.items()}
    return game_stats_dict, total_stats_dict


def _apply_scoring_rule(result: AnalysisResult, scoring_rule: str) -> AnalysisResult:
    """Return a copy of AnalysisResult re-scored under the requested scoring_rule."""
    cloned = copy.deepcopy(result)
    rule = str(scoring_rule).strip()
    if rule == cloned.meta.scoring_rule:
        return cloned
    cloned.meta.scoring_rule = rule
    court_size = tuple(cloned.meta.court_size_m[:2]) if len(cloned.meta.court_size_m) >= 2 else (15.0, 14.0)
    for ev in cloned.events:
        if ev.type.upper() == "SCORE":
            if ev.shot_xy is not None:
                pts, _ = score_points_for_shot(
                    ev.shot_xy,
                    cloned.calibration.rim_court_xy,
                    scoring_rule=rule,
                    court_size_m=court_size,
                )
                ev.points = int(pts)
            else:
                if rule in ("2_3_fiba", "fiba", "2_3"):
                    ev.points = 3 if ev.points >= 2 else 2
                else:
                    ev.points = 2 if ev.points >= 3 else 1
    cloned.game_stats, cloned.total_stats = aggregate_stats(cloned.games, cloned.players, cloned.events)
    return cloned


def _apply_players_patch(result: AnalysisResult, req: PlayersPatchRequest) -> AnalysisResult:
    """Apply merge and rename operations cleanly across players, games, events, frames, and stats."""
    # 1. Process merges first so subsequent renames apply to target_id
    for op in req.merge:
        src = str(op.source_id).strip()
        dst = str(op.target_id).strip()
        if not src or not dst:
            raise HTTPException(status_code=400, detail="merge source_id and target_id must be non-empty.")
        if src == dst:
            raise HTTPException(status_code=400, detail=f"Cannot merge player {src!r} into itself.")

        player_by_id = {p.id: p for p in result.players}
        if dst not in player_by_id:
            raise HTTPException(status_code=404, detail=f"Merge target player not found: {dst}")
        if src not in player_by_id:
            raise HTTPException(status_code=404, detail=f"Merge source player not found: {src}")

        src_name = player_by_id[src].name
        dst_name = player_by_id[dst].name

        # Remove merged player from players list
        result.players = [p for p in result.players if p.id != src]

        # Update game rosters (deduplicated, order-preserving)
        for game in result.games:
            mapped = [dst if pid == src else pid for pid in game.roster]
            game.roster = list(dict.fromkeys(mapped))

        # Update events
        for ev in result.events:
            if ev.player_id == src:
                ev.player_id = dst
                if src_name and ev.description.startswith(src_name):
                    ev.description = dst_name + ev.description[len(src_name) :]

        # Update telemetry frames (ball owner + deduplicated frame players)
        for frame in result.frames:
            if frame.ball is not None and frame.ball.owner == src:
                frame.ball.owner = dst
            has_dst = any(fp.id == dst for fp in frame.players)
            new_frame_players = []
            for fp in frame.players:
                if fp.id == src:
                    if not has_dst:
                        fp.id = dst
                        new_frame_players.append(fp)
                        has_dst = True
                else:
                    new_frame_players.append(fp)
            frame.players = new_frame_players

    # 2. Process renames
    if req.rename:
        player_by_id = {p.id: p for p in result.players}
        for pid_raw, new_name_raw in req.rename.items():
            pid = str(pid_raw).strip()
            new_name = str(new_name_raw).strip()
            if not new_name:
                raise HTTPException(status_code=400, detail=f"Player name for {pid!r} cannot be empty.")
            p = player_by_id.get(pid)
            if p is None:
                raise HTTPException(status_code=404, detail=f"Player not found: {pid}")
            old_name = p.name
            p.name = new_name
            if old_name and old_name != new_name:
                for ev in result.events:
                    if ev.player_id == pid and ev.description.startswith(old_name):
                        ev.description = new_name + ev.description[len(old_name) :]

    # 3. Recompute per-game and total stats
    result.game_stats, result.total_stats = aggregate_stats(result.games, result.players, result.events)
    return result


def _ensure_jersey_appearance(
    cand: dict[str, Any],
    avatar_file: Optional[Path],
) -> None:
    """Populate jersey_hex, color_group, and color_sort_key if missing."""
    jersey_hex = str(cand.get("jersey_hex") or "").strip()
    color_group = str(cand.get("color_group") or "").strip()
    sort_key = cand.get("color_sort_key")

    if not jersey_hex or not color_group or sort_key is None:
        try:
            from .roster_checkpoint import extract_jersey_appearance

            j_hex, c_group, c_sort = extract_jersey_appearance(
                str(avatar_file) if avatar_file is not None else None
            )
            if not jersey_hex:
                jersey_hex = str(j_hex or "")
            if not color_group:
                color_group = str(c_group or "")
            if sort_key is None or float(sort_key) == 0.0:
                sort_key = float(c_sort)
        except Exception:
            if not jersey_hex:
                jersey_hex = str(cand.get("color") or "#64748B")
            if not color_group:
                color_group = "深色/黑灰"
            if sort_key is None:
                sort_key = 0.0

    cand["jersey_hex"] = jersey_hex
    cand["color_group"] = color_group
    cand["color_sort_key"] = float(sort_key)


def _synthesize_candidates_from_telemetry(
    project_id: str,
    proj_dir: Path,
    store: ProjectStore,
    result: AnalysisResult,
) -> list[dict[str, Any]]:
    """Build candidate player dicts from existing telemetry when no scan checkpoint exists."""
    frame_counts: dict[str, int] = {p.id: 0 for p in result.players}
    for fr in result.frames:
        seen_in_frame: set[str] = set()
        for fp in fr.players:
            if fp.id not in seen_in_frame:
                frame_counts[fp.id] = frame_counts.get(fp.id, 0) + 1
                seen_in_frame.add(fp.id)

    hz = max(float(result.meta.telemetry_hz or 15.0), 1.0)
    out: list[dict[str, Any]] = []
    for idx, p in enumerate(result.players):
        fc = int(frame_counts.get(p.id, 0))
        avatar_file = store.resolve_avatar_file(proj_dir, p.id, p.avatar_path)
        item: dict[str, Any] = {
            "id": p.id,
            "name": p.name,
            "color": p.color,
            "avatar_path": p.avatar_path,
            "avatar_url": store.resolve_avatar_url(project_id, proj_dir, p.id, p.avatar_path),
            "track_ids": [],
            "frame_count": fc,
            "duration_sec": round(fc / hz, 2),
            "included": True,
            "merge_into": None,
            "order": idx,
            "overlaps": {},
        }
        _ensure_jersey_appearance(item, avatar_file)
        out.append(item)
    return out


def _enrich_candidates_with_avatar_urls(
    project_id: str,
    proj_dir: Path,
    store: ProjectStore,
    raw_candidates: list[dict[str, Any]],
    overlaps_by_id: Optional[dict[str, dict[str, float]]] = None,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    ov_map = overlaps_by_id or {}
    for idx, item in enumerate(raw_candidates):
        c = dict(item)
        cid = str(c.get("id", f"p{idx + 1}"))
        c["id"] = cid
        c["name"] = str(c.get("name") or cid)
        c["color"] = str(c.get("color") or "#38BDF8")
        c["track_ids"] = [int(t) for t in c.get("track_ids", [])]
        c["frame_count"] = int(c.get("frame_count", 0))
        c["duration_sec"] = float(c.get("duration_sec", 0.0))
        c["included"] = bool(c.get("included", True))
        merge_val = c.get("merge_into")
        c["merge_into"] = str(merge_val).strip() if merge_val and str(merge_val).strip() else None
        c["order"] = int(c.get("order", idx))
        c["avatar_url"] = store.resolve_avatar_url(project_id, proj_dir, cid, c.get("avatar_path"))
        avatar_file = store.resolve_avatar_file(proj_dir, cid, c.get("avatar_path"))
        _ensure_jersey_appearance(c, avatar_file)
        raw_ov = ov_map.get(cid)
        c["overlaps"] = (
            {str(k): round(float(v), 2) for k, v in raw_ov.items()}
            if isinstance(raw_ov, dict)
            else {}
        )
        enriched.append(c)
    enriched.sort(key=lambda item: (item["order"], -item["frame_count"], item["id"]))
    return enriched


def _load_candidate_overlaps(
    scan_tracks_path: Optional[Path],
    roster_path: Optional[Path],
    roster_data: dict[str, Any],
    cache: dict[tuple[str, float, str, float], dict[str, dict[str, float]]],
    cache_lock: threading.Lock,
) -> dict[str, dict[str, float]]:
    """Compute (with mtime cache) simultaneous on-screen candidate overlaps when scan_tracks.pkl exists."""
    if scan_tracks_path is None or not scan_tracks_path.is_file():
        return {}
    try:
        tracks_mtime = scan_tracks_path.stat().st_mtime
        roster_key = str(roster_path) if roster_path is not None else ""
        roster_mtime = roster_path.stat().st_mtime if (roster_path is not None and roster_path.is_file()) else 0.0
        ckey = (str(scan_tracks_path), tracks_mtime, roster_key, roster_mtime)
        with cache_lock:
            cached = cache.get(ckey)
            if cached is not None:
                return cached

        from .roster_checkpoint import RosterDraft, compute_candidate_overlaps

        with scan_tracks_path.open("rb") as fh:
            raw_tracks = pickle.load(fh)
        draft = RosterDraft.from_dict(roster_data)
        overlaps = compute_candidate_overlaps(raw_tracks, draft)

        with cache_lock:
            if len(cache) >= 16:
                cache.clear()
            cache[ckey] = overlaps
        return overlaps
    except Exception:
        return {}


def _resolve_candidate_targets(
    candidates: list[CandidatePlayerIn],
) -> tuple[dict[str, Optional[str]], list[CandidatePlayerIn]]:
    """Resolve exclude & merge_into chains (with cycle guard) into target IDs and ordered roots."""
    by_id: dict[str, CandidatePlayerIn] = {c.id: c for c in candidates}
    index_of: dict[str, int] = {c.id: idx for idx, c in enumerate(candidates)}

    def _resolve(cid: str) -> Optional[str]:
        cand = by_id.get(cid)
        if cand is None or not cand.included:
            return None
        cur = cid
        visited: list[str] = [cid]
        visited_set: set[str] = {cid}
        while True:
            cur_cand = by_id[cur]
            raw_target = (cur_cand.merge_into or "").strip() if cur_cand.merge_into else ""
            if not raw_target or raw_target == cur:
                return cur
            target_cand = by_id.get(raw_target)
            if target_cand is None or not target_cand.included:
                # Ignore merges into excluded or missing targets
                return cur
            if raw_target in visited_set:
                # Break cycles deterministically by lowest (order, original index)
                cycle_nodes = visited[visited.index(raw_target) :]
                return min(cycle_nodes, key=lambda x: (by_id[x].order, index_of[x]))
            visited.append(raw_target)
            visited_set.add(raw_target)
            cur = raw_target

    id_remap: dict[str, Optional[str]] = {}
    root_ids: list[str] = []
    for c in candidates:
        resolved = _resolve(c.id)
        id_remap[c.id] = resolved
        if resolved == c.id:
            root_ids.append(c.id)

    root_ids.sort(key=lambda cid: (by_id[cid].order, index_of[cid]))
    ordered_roots = [by_id[cid] for cid in root_ids]
    return id_remap, ordered_roots


def _apply_roster_to_telemetry(
    result: AnalysisResult,
    candidates: list[CandidatePlayerIn],
    scoring_rule: Optional[str] = None,
) -> AnalysisResult:
    """Apply exclude/merge/rename/color/order directly onto an existing AnalysisResult."""
    if not candidates:
        raise HTTPException(status_code=400, detail="candidates list must not be empty.")

    id_remap, ordered_roots = _resolve_candidate_targets(candidates)
    if not ordered_roots:
        raise HTTPException(status_code=400, detail="至少需要保留 1 名上场球员。")

    old_player_map: dict[str, PlayerInfo] = {p.id: p for p in result.players}
    old_names: dict[str, str] = {p.id: p.name for p in result.players}

    # Build new strictly ordered players list
    new_players: list[PlayerInfo] = []
    new_names: dict[str, str] = {}
    for root in ordered_roots:
        old_p = old_player_map.get(root.id)
        clean_name = root.name.strip() or (old_p.name if old_p else root.id)
        color = (root.color or "").strip() or (old_p.color if old_p else "#38BDF8")
        avatar_path = root.avatar_path if root.avatar_path is not None else (old_p.avatar_path if old_p else None)
        new_players.append(
            PlayerInfo(
                id=root.id,
                name=clean_name,
                color=color,
                avatar_path=avatar_path,
            )
        )
        new_names[root.id] = clean_name

    order_rank: dict[str, int] = {p.id: idx for idx, p in enumerate(new_players)}

    def _map_pid(pid: Optional[str]) -> Optional[str]:
        if pid is None:
            return None
        if pid in id_remap:
            return id_remap[pid]
        return pid if pid in order_rank else None

    result.players = new_players

    # Update games roster (drop excluded, remap merged, deduplicate, sort by user order)
    for game in result.games:
        mapped_roster: list[str] = []
        for pid in game.roster:
            target = _map_pid(pid)
            if target is not None and target not in mapped_roster:
                mapped_roster.append(target)
        mapped_roster.sort(key=lambda pid: order_rank.get(pid, 9999))
        game.roster = mapped_roster

    # Update events (drop excluded, remap merged, refresh description name prefix)
    dropped_event_ids: set[str] = set()
    kept_events = []
    for ev in result.events:
        orig_pid = ev.player_id
        target = _map_pid(orig_pid)
        if target is None:
            dropped_event_ids.add(ev.id)
            continue
        old_n = old_names.get(orig_pid, "")
        new_n = new_names.get(target, target)
        ev.player_id = target
        if old_n and new_n and old_n != new_n and ev.description.startswith(old_n):
            ev.description = new_n + ev.description[len(old_n) :]
        kept_events.append(ev)

    if dropped_event_ids:
        for ev in kept_events:
            if ev.linked_event_id in dropped_event_ids:
                ev.linked_event_id = None
    result.events = kept_events

    # Update frames (drop excluded, remap merged & ball owner, deduplicate per frame)
    for frame in result.frames:
        if frame.ball is not None and frame.ball.owner is not None:
            frame.ball.owner = _map_pid(frame.ball.owner)
        seen_ids: set[str] = set()
        new_frame_players = []
        for fp in frame.players:
            target = _map_pid(fp.id)
            if target is None or target in seen_ids:
                continue
            fp.id = target
            seen_ids.add(target)
            new_frame_players.append(fp)
        new_frame_players.sort(key=lambda fp: order_rank.get(fp.id, 9999))
        frame.players = new_frame_players

    if scoring_rule:
        result = _apply_scoring_rule(result, scoring_rule)
    else:
        result.game_stats, result.total_stats = aggregate_stats(
            result.games, result.players, result.events
        )
    return result


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(workspace_dir: PathLike = DEFAULT_WORKSPACE_DIR) -> FastAPI:
    """Create and configure the BasketballVideoMaker LAN FastAPI application."""
    ws_path = Path(workspace_dir)
    store = ProjectStore(ws_path)
    jobs = JobStore()
    hw_probe = _HardwareProbeCache()
    overlaps_cache: dict[tuple[str, float, str, float], dict[str, dict[str, float]]] = {}
    overlaps_lock = threading.Lock()

    app = FastAPI(
        title="BasketballVideoMaker LAN AI Server",
        version="2.0.0",
        description="Local RTX 3060 half-court basketball AI analysis, calibration, and 9:16 export API.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    # Store references on app.state for debugging/testing
    app.state.workspace_dir = ws_path
    app.state.project_store = store
    app.state.job_store = jobs

    # ------------------------------------------------------------------
    # Root convenience redirect
    # ------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def root() -> Any:
        preview_index = ws_path / "mobile_app" / "web_preview" / "index.html"
        if preview_index.is_file():
            return RedirectResponse(url="/preview/")
        return {
            "service": "BasketballVideoMaker LAN AI Server",
            "health": "/api/health",
            "docs": "/docs",
            "preview": "/preview/",
        }

    # ------------------------------------------------------------------
    # 1. Health Check
    # ------------------------------------------------------------------

    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        hw = hw_probe.get()
        return {
            "status": "ok",
            "gpu_name": hw["gpu_name"],
            "cuda_available": hw["cuda_available"],
            "ffmpeg_nvenc": hw["ffmpeg_nvenc"],
            "lan_ips": _discover_lan_ips(),
            "project_dir": str(ws_path.resolve()),
        }

    # ------------------------------------------------------------------
    # 2. FIBA Half-Court Landmarks Catalog
    # ------------------------------------------------------------------

    @app.get("/api/landmarks")
    def get_landmarks() -> list[dict[str, Any]]:
        return _get_landmark_catalog()

    # ------------------------------------------------------------------
    # 3. Project List
    # ------------------------------------------------------------------

    @app.get("/api/projects")
    def list_projects() -> list[dict[str, Any]]:
        return store.list_projects()

    # ------------------------------------------------------------------
    # 4. Upload Video Project
    # ------------------------------------------------------------------

    @app.post("/api/projects/upload")
    async def upload_project(
        file: UploadFile = File(...),
        name: Optional[str] = Form(None),
    ) -> dict[str, Any]:
        orig_name = file.filename or "upload.mp4"
        suffix = Path(orig_name).suffix.lower()
        if suffix not in _VIDEO_EXTENSIONS:
            suffix = ".mp4"

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        project_id = f"proj_{stamp}_{uuid.uuid4().hex[:6]}"
        proj_dir = store.projects_dir / project_id
        proj_dir.mkdir(parents=True, exist_ok=True)

        video_filename = f"source{suffix}"
        dest_video = proj_dir / video_filename

        total_bytes = 0
        try:
            with dest_video.open("wb") as out_fh:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    out_fh.write(chunk)
        finally:
            await file.close()

        if total_bytes == 0:
            shutil.rmtree(proj_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        meta: dict[str, Any] = {
            "project_id": project_id,
            "name": (name.strip() if name and name.strip() else Path(orig_name).stem),
            "video_filename": video_filename,
            "original_filename": orig_name,
            "camera_angle": "center",
            "created_at": _utc_now_iso(),
        }
        store.write_meta(proj_dir, meta)

        extracted = store.extract_frame0(proj_dir, force=True)
        if extracted is not None:
            _, vinfo = extracted
            meta.update(vinfo)
            store.write_meta(proj_dir, meta)

        return store.summarize_project(project_id, proj_dir)

    # ------------------------------------------------------------------
    # 5. Frame 0 JPEG Image
    # ------------------------------------------------------------------

    @app.get("/api/projects/{project_id}/frame0")
    def get_frame0(project_id: str) -> FileResponse:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        extracted = store.extract_frame0(proj_dir, force=False)
        if extracted is None:
            raise HTTPException(status_code=404, detail=f"Frame 0 unavailable for project {project_id}")
        frame0_path, _ = extracted
        return FileResponse(path=str(frame0_path), media_type="image/jpeg")

    # ------------------------------------------------------------------
    # 6. Oblique Free-Point Court Calibration
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/calibrate")
    def calibrate_project(project_id: str, payload: CalibrateRequest) -> dict[str, Any]:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        if payload.image_width and payload.image_height:
            img_w, img_h = int(payload.image_width), int(payload.image_height)
        else:
            img_w, img_h = store.infer_image_dimensions(proj_dir)

        calib, reproj_err, camera_angle = _compute_calibration_from_request(payload, img_w, img_h)

        calib_path = proj_dir / "calib.json"
        calib_mod.save_calibration(calib, calib_path)

        # Ensure camera_angle is persisted in calib.json even if schema.py is pre-upgrade
        calib_dict = calib.to_dict()
        if "camera_angle" not in calib_dict:
            calib_dict["camera_angle"] = camera_angle
            with calib_path.open("w", encoding="utf-8") as fh:
                json.dump(calib_dict, fh, ensure_ascii=False, indent=2)

        meta = store.read_meta(proj_dir)
        meta["camera_angle"] = camera_angle
        meta["width"] = img_w
        meta["height"] = img_h
        store.write_meta(proj_dir, meta)

        return {
            "calibration": calib_dict,
            "reprojection_error_m": round(float(reproj_err), 4),
            "camera_angle": camera_angle,
        }

    # ------------------------------------------------------------------
    # 7. Launch Background AI Analysis Job
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/analyze")
    def analyze_project(
        project_id: str,
        payload: Optional[AnalyzeRequest] = None,
    ) -> dict[str, Any]:
        req = payload or AnalyzeRequest()
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        video_path = store.find_source_video(proj_dir)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"No source video found for project {project_id}")

        calib = store.load_calibration(proj_dir)
        if calib is None:
            if req.use_default_calibration:
                w, h = store.infer_image_dimensions(proj_dir)
                calib = calib_mod.default_calibration(width=w, height=h)
                calib_mod.save_calibration(calib, proj_dir / "calib.json")
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Project is not calibrated yet. Call /calibrate first or pass use_default_calibration=true.",
                )

        job = jobs.create("analyze", project_id, message="已加入 GPU 分析队列")
        job_id = job["job_id"]
        telemetry_out = store.get_telemetry_write_path(project_id, proj_dir)

        def _worker() -> None:
            try:
                jobs.update(job_id, status="running", progress=0.05, message="加载 AI 检测与追踪模型...")
                from .analytics import BasketballAnalyticsEngine
                from .detector_tracker import HalfCourtDetectorTracker
                from .reid_segmentation import GameSegmenter, PlayerReIDClusterer

                jobs.update(job_id, progress=0.15, message="正在运行 GPU 目标检测与多目标追踪...")
                tracker = HalfCourtDetectorTracker(
                    model_path=req.model_path,
                    ball_model_path=req.ball_model_path,
                    device=req.device,
                )
                tracks = tracker.process_video(
                    video_path=video_path,
                    calibration=calib,
                    max_frames=req.max_frames,
                )

                jobs.update(job_id, progress=0.60, message="正在执行球员 Re-ID 聚类...")
                avatars_dir = proj_dir / "avatars"
                reid = PlayerReIDClusterer(use_deep_embedding=req.use_deep_reid)
                players, track_to_player = reid.cluster(
                    tracks, avatars_dir=avatars_dir, calibration=calib
                )

                jobs.update(job_id, progress=0.75, message="正在自动切分比赛场次...")
                segmenter = GameSegmenter(
                    window_sec=req.window_sec,
                    step_sec=req.step_sec,
                    min_game_sec=req.min_game_sec,
                )
                games = segmenter.segment(tracks, track_to_player)

                jobs.update(job_id, progress=0.88, message="正在生成 2D 战术轨迹与技术统计...")
                engine = BasketballAnalyticsEngine(
                    calibration=calib,
                    scoring_rule=req.scoring_rule,
                )
                result = engine.analyze(
                    raw_tracks=tracks,
                    players=players,
                    track_to_player=track_to_player,
                    games=games,
                    video_path=str(video_path.resolve()),
                )
                result.to_json(telemetry_out)

                jobs.update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message=f"分析完成：识别 {len(result.players)} 名球员，{len(result.games)} 场比赛，{len(result.events)} 条事件",
                    result_url=f"/api/projects/{project_id}/telemetry",
                )
            except Exception as exc:
                jobs.update(
                    job_id,
                    status="failed",
                    message="分析失败",
                    error=str(exc),
                )

        thread = threading.Thread(target=_worker, name=f"analyze-{job_id}", daemon=True)
        thread.start()

        return {"job_id": job_id, "status": "queued"}

    # ------------------------------------------------------------------
    # 7b. Two-Stage Stage 1: Full-Video Scan Checkpoint
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/scan")
    def scan_project(
        project_id: str,
        payload: Optional[ScanRequest] = None,
    ) -> dict[str, Any]:
        req = payload or ScanRequest()
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        video_path = store.find_source_video(proj_dir)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"No source video found for project {project_id}")

        calib_path = store.find_calib_path(proj_dir)
        calib = store.load_calibration(proj_dir)
        if calib is None:
            if req.use_default_calibration:
                w, h = store.infer_image_dimensions(proj_dir)
                calib = calib_mod.default_calibration(width=w, height=h)
                calib_path = proj_dir / "calib.json"
                calib_mod.save_calibration(calib, calib_path)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Project is not calibrated yet. Call /calibrate first or pass use_default_calibration=true.",
                )
        elif calib_path is None:
            calib_path = proj_dir / "calib.json"
            calib_mod.save_calibration(calib, calib_path)

        job = jobs.create("scan", project_id, message="已加入全帧扫描队列")
        job_id = job["job_id"]

        def _worker() -> None:
            try:
                jobs.update(job_id, status="running", progress=0.05, message="加载 AI 检测与多目标追踪模型...")
                from .detector_tracker import HalfCourtDetectorTracker
                from .reid_segmentation import PlayerReIDClusterer
                from .roster_checkpoint import build_roster_draft, save_scan_checkpoint

                jobs.update(job_id, progress=0.15, message="正在扫描全部视频帧（球员检测与追踪）...")
                tracker = HalfCourtDetectorTracker(
                    model_path=req.model_path,
                    ball_model_path=req.ball_model_path,
                    device=req.device,
                )
                tracks = tracker.process_video(
                    video_path=video_path,
                    calibration=calib,
                    max_frames=req.max_frames,
                )

                jobs.update(job_id, progress=0.68, message="正在执行球员 Re-ID 聚类并截取头像...")
                avatars_dir = proj_dir / "avatars"
                reid = PlayerReIDClusterer(use_deep_embedding=req.use_deep_reid)
                players, track_to_player = reid.cluster(
                    tracks, avatars_dir=avatars_dir, calibration=calib
                )

                jobs.update(job_id, progress=0.88, message="正在生成候选球员排布草稿与预览图...")
                draft = build_roster_draft(
                    raw_tracks=tracks,
                    players=players,
                    track_to_player=track_to_player,
                    video_path=str(video_path.resolve()),
                    calibration_path=str(calib_path.resolve()),
                    scoring_rule=req.scoring_rule,
                    min_active_frames=int(req.min_active_frames),
                )
                save_scan_checkpoint(
                    scan_dir=str(proj_dir),
                    raw_tracks=tracks,
                    calibration=calib,
                    draft=draft,
                )

                # Clear stale confirmed roster after a fresh full scan
                confirmed_path = proj_dir / "roster_confirmed.json"
                if confirmed_path.is_file():
                    try:
                        confirmed_path.unlink()
                    except OSError:
                        pass

                active_cnt = sum(1 for c in draft.candidates if c.included)
                jobs.update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message=f"全帧扫描完成：检测到 {len(draft.candidates)} 名候选人（默认保留 {active_cnt} 名），请确认与排布球员",
                    result_url=f"/api/projects/{project_id}/roster",
                )
            except Exception as exc:
                jobs.update(
                    job_id,
                    status="failed",
                    message="全帧扫描失败",
                    error=str(exc),
                )

        thread = threading.Thread(target=_worker, name=f"scan-{job_id}", daemon=True)
        thread.start()

        return {"job_id": job_id, "status": "queued"}

    # ------------------------------------------------------------------
    # 7c. Two-Stage: Get Candidate Roster & Visual Review Sheet
    # ------------------------------------------------------------------

    @app.get("/api/projects/{project_id}/roster")
    def get_project_roster(project_id: str) -> dict[str, Any]:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        scan_tracks_path = store.find_scan_tracks_path(proj_dir)
        has_checkpoint = scan_tracks_path is not None
        sheet_path = store.find_roster_sheet_path(proj_dir)
        sheet_url = f"/api/projects/{project_id}/roster/sheet" if sheet_path is not None else None

        roster_path = store.find_roster_path(proj_dir)
        if roster_path is not None:
            with roster_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            overlaps_by_id = _load_candidate_overlaps(
                scan_tracks_path,
                roster_path,
                data,
                overlaps_cache,
                overlaps_lock,
            )
            candidates = _enrich_candidates_with_avatar_urls(
                project_id,
                proj_dir,
                store,
                list(data.get("candidates", [])),
                overlaps_by_id=overlaps_by_id,
            )
            return {
                "project_id": project_id,
                "has_scan_checkpoint": has_checkpoint,
                "roster_sheet_url": sheet_url,
                "scoring_rule": str(data.get("scoring_rule") or "2_3_fiba"),
                "fps": float(data.get("fps") or 30.0),
                "duration_sec": float(data.get("duration_sec") or 0.0),
                "candidates": candidates,
            }

        # Fallback: synthesize candidates from existing telemetry (e.g., built-in "demo")
        tpath = store.find_telemetry_path(proj_dir)
        if tpath is not None:
            result = AnalysisResult.from_json(tpath)
            candidates = _synthesize_candidates_from_telemetry(project_id, proj_dir, store, result)
            return {
                "project_id": project_id,
                "has_scan_checkpoint": has_checkpoint,
                "roster_sheet_url": sheet_url,
                "scoring_rule": result.meta.scoring_rule,
                "fps": float(result.meta.fps),
                "duration_sec": float(result.meta.duration_sec),
                "candidates": candidates,
            }

        # Project exists (e.g. freshly uploaded) but not scanned yet
        meta = store.read_meta(proj_dir)
        return {
            "project_id": project_id,
            "has_scan_checkpoint": False,
            "roster_sheet_url": None,
            "scoring_rule": "2_3_fiba",
            "fps": float(meta.get("fps") or 30.0),
            "duration_sec": float(meta.get("duration_sec") or 0.0),
            "candidates": [],
        }

    @app.get("/api/projects/{project_id}/roster/sheet")
    def get_roster_sheet(project_id: str) -> FileResponse:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        sheet_path = store.find_roster_sheet_path(proj_dir)
        if sheet_path is None:
            raise HTTPException(status_code=404, detail=f"Roster review sheet not found for project {project_id}")
        return FileResponse(path=str(sheet_path), media_type="image/png")

    # ------------------------------------------------------------------
    # 7d. Two-Stage Stage 2: Process Confirmed Roster (Zero Video Re-Scan)
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/process")
    def process_confirmed_roster(
        project_id: str,
        payload: Optional[ProcessRequest] = None,
    ) -> dict[str, Any]:
        req = payload or ProcessRequest()
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        scan_tracks_path = store.find_scan_tracks_path(proj_dir)
        telemetry_out = store.get_telemetry_write_path(project_id, proj_dir)

        # Case A: Full scan checkpoint exists -> run GameSegmenter + Analytics (+ optional render) without re-scanning video
        if scan_tracks_path is not None:
            from .roster_checkpoint import (
                CandidatePlayer,
                RosterDraft,
                apply_confirmed_roster,
                load_scan_checkpoint,
                render_roster_review_sheet,
            )

            existing_roster_path = store.find_roster_path(proj_dir)
            if existing_roster_path is None:
                raise HTTPException(
                    status_code=400,
                    detail="Scan checkpoint is missing roster_draft.json. Please run /scan first.",
                )
            base_draft = RosterDraft.from_json(existing_roster_path)
            base_by_id = {c.id: c for c in base_draft.candidates}

            if req.candidates is not None:
                if not req.candidates:
                    raise HTTPException(status_code=400, detail="candidates list must not be empty.")
                _, ordered_roots = _resolve_candidate_targets(req.candidates)
                if not ordered_roots:
                    raise HTTPException(status_code=400, detail="至少需要保留 1 名上场球员。")

                merged_candidates: list[CandidatePlayer] = []
                for idx, cin in enumerate(req.candidates):
                    prev = base_by_id.get(cin.id)
                    track_ids = list(cin.track_ids) if cin.track_ids else (list(prev.track_ids) if prev else [])
                    avatar_path = cin.avatar_path if cin.avatar_path is not None else (prev.avatar_path if prev else None)
                    frame_count = cin.frame_count if cin.frame_count > 0 else (prev.frame_count if prev else 0)
                    duration_sec = cin.duration_sec if cin.duration_sec > 0 else (prev.duration_sec if prev else 0.0)
                    merge_target = cin.merge_into.strip() if cin.merge_into and cin.merge_into.strip() else None
                    cand_kwargs: dict[str, Any] = {
                        "id": cin.id,
                        "name": cin.name.strip() or (prev.name if prev else cin.id),
                        "color": (cin.color or "").strip() or (prev.color if prev else "#38BDF8"),
                        "avatar_path": avatar_path,
                        "track_ids": track_ids,
                        "frame_count": int(frame_count),
                        "duration_sec": float(duration_sec),
                        "included": bool(cin.included),
                        "merge_into": merge_target,
                        "order": int(cin.order if cin.order is not None else idx),
                    }
                    cand_fields = getattr(CandidatePlayer, "__dataclass_fields__", {})
                    if "jersey_hex" in cand_fields:
                        cand_kwargs["jersey_hex"] = cin.jersey_hex or (getattr(prev, "jersey_hex", "") if prev else "")
                    if "color_group" in cand_fields:
                        cand_kwargs["color_group"] = cin.color_group or (getattr(prev, "color_group", "") if prev else "")
                    if "color_sort_key" in cand_fields:
                        cand_kwargs["color_sort_key"] = float(
                            cin.color_sort_key
                            if cin.color_sort_key
                            else (getattr(prev, "color_sort_key", 0.0) if prev else 0.0)
                        )
                    merged_candidates.append(CandidatePlayer(**cand_kwargs))
                confirmed_draft = RosterDraft(
                    video_path=base_draft.video_path,
                    calibration_path=base_draft.calibration_path,
                    scoring_rule=req.scoring_rule or base_draft.scoring_rule,
                    fps=base_draft.fps,
                    duration_sec=base_draft.duration_sec,
                    candidates=merged_candidates,
                    created_at=_utc_now_iso(),
                )
            else:
                confirmed_draft = base_draft
                if req.scoring_rule:
                    confirmed_draft.scoring_rule = req.scoring_rule

            confirmed_path = proj_dir / "roster_confirmed.json"
            confirmed_draft.to_json(confirmed_path)
            try:
                render_roster_review_sheet(confirmed_draft, str(proj_dir / "roster_sheet.png"))
            except Exception:
                pass

            job = jobs.create("process", project_id, message="已加入确认名单处理队列（免重扫视频）")
            job_id = job["job_id"]
            video_path = store.find_source_video(proj_dir)

            def _process_worker() -> None:
                try:
                    jobs.update(job_id, status="running", progress=0.10, message="正在加载扫描检查点与确认后的球员名单...")
                    from .analytics import BasketballAnalyticsEngine
                    from .reid_segmentation import GameSegmenter

                    raw_tracks, calib, _ = load_scan_checkpoint(str(proj_dir))
                    filtered_tracks, players, track_to_player = apply_confirmed_roster(
                        raw_tracks, confirmed_draft
                    )

                    jobs.update(job_id, progress=0.35, message="正在按确认后的场上球员自动切分比赛场次...")
                    segmenter = GameSegmenter(
                        window_sec=float(req.window_sec),
                        step_sec=float(req.step_sec),
                        min_game_sec=float(req.min_game_sec),
                    )
                    games = segmenter.segment(filtered_tracks, track_to_player)

                    effective_rule = req.scoring_rule or confirmed_draft.scoring_rule or "2_3_fiba"
                    jobs.update(job_id, progress=0.60, message="正在生成 2D 战术轨迹与技术统计...")
                    engine = BasketballAnalyticsEngine(
                        calibration=calib,
                        scoring_rule=effective_rule,
                    )
                    resolved_video_str = (
                        str(video_path.resolve()) if video_path is not None else confirmed_draft.video_path
                    )
                    result = engine.analyze(
                        raw_tracks=filtered_tracks,
                        players=players,
                        track_to_player=track_to_player,
                        games=games,
                        video_path=resolved_video_str,
                    )
                    result.to_json(telemetry_out)

                    result_url = f"/api/projects/{project_id}/telemetry"
                    if req.auto_render and video_path is not None:
                        jobs.update(job_id, progress=0.78, message="正在自动渲染 9:16 分屏成品视频...")
                        from .renderer_9x16 import render_split_screen_video

                        export_filename = "demo_9x16.mp4" if project_id == "demo" else "export.mp4"
                        export_path = proj_dir / export_filename
                        render_split_screen_video(
                            video_path=str(video_path),
                            result=result,
                            output_path=str(export_path),
                            focus_player_id=req.focus_player_id,
                            outro_sec=float(req.outro_sec),
                            prefer_nvenc=bool(req.prefer_nvenc),
                        )
                        meta = store.read_meta(proj_dir)
                        meta["export_filename"] = export_filename
                        store.write_meta(proj_dir, meta)
                        result_url = f"/api/projects/{project_id}/video/export"

                    jobs.update(
                        job_id,
                        status="completed",
                        progress=1.0,
                        message=f"处理完成：保留 {len(result.players)} 名球员，{len(result.games)} 场比赛，{len(result.events)} 条事件",
                        result_url=result_url,
                    )
                except Exception as exc:
                    jobs.update(
                        job_id,
                        status="failed",
                        message="二次处理失败",
                        error=str(exc),
                    )

            thread = threading.Thread(target=_process_worker, name=f"process-{job_id}", daemon=True)
            thread.start()
            return {"job_id": job_id, "status": "queued"}

        # Case B: No scan_tracks.pkl (e.g. built-in "demo") -> apply confirm/exclude/merge/rename/reorder directly on telemetry
        tpath = store.find_telemetry_path(proj_dir)
        if tpath is None:
            raise HTTPException(
                status_code=400,
                detail="Project has neither a scan checkpoint nor telemetry.json. Please run /scan first.",
            )

        result = AnalysisResult.from_json(tpath)
        if req.candidates is not None:
            result = _apply_roster_to_telemetry(
                result,
                req.candidates,
                scoring_rule=req.scoring_rule,
            )
            result.to_json(tpath)

            # Persist confirmed roster snapshot so subsequent GET /roster reflects user arrangement
            synth = _synthesize_candidates_from_telemetry(project_id, proj_dir, store, result)
            confirmed_payload = {
                "video_path": result.meta.video_path,
                "calibration_path": str(store.find_calib_path(proj_dir) or ""),
                "scoring_rule": result.meta.scoring_rule,
                "fps": float(result.meta.fps),
                "duration_sec": float(result.meta.duration_sec),
                "created_at": _utc_now_iso(),
                "candidates": [
                    {k: v for k, v in item.items() if k not in ("avatar_url", "overlaps")}
                    for item in synth
                ],
            }
            with (proj_dir / "roster_confirmed.json").open("w", encoding="utf-8") as fh:
                json.dump(confirmed_payload, fh, ensure_ascii=False, indent=2)
        elif req.scoring_rule:
            result = _apply_scoring_rule(result, req.scoring_rule)
            result.to_json(tpath)

        video_path = store.find_source_video(proj_dir)
        if req.auto_render and video_path is not None:
            job = jobs.create("process", project_id, message="已更新球员排布，正在渲染 9:16 视频...")
            job_id = job["job_id"]
            export_filename = "demo_9x16.mp4" if project_id == "demo" else "export.mp4"
            export_path = proj_dir / export_filename

            def _demo_render_worker() -> None:
                try:
                    jobs.update(job_id, status="running", progress=0.25, message="正在渲染 9:16 分屏成品视频...")
                    from .renderer_9x16 import render_split_screen_video

                    render_split_screen_video(
                        video_path=str(video_path),
                        result=result,
                        output_path=str(export_path),
                        focus_player_id=req.focus_player_id,
                        outro_sec=float(req.outro_sec),
                        prefer_nvenc=bool(req.prefer_nvenc),
                    )
                    meta = store.read_meta(proj_dir)
                    meta["export_filename"] = export_filename
                    store.write_meta(proj_dir, meta)
                    jobs.update(
                        job_id,
                        status="completed",
                        progress=1.0,
                        message="球员排布已生效且 9:16 视频渲染完成",
                        result_url=f"/api/projects/{project_id}/video/export",
                    )
                except Exception as exc:
                    jobs.update(
                        job_id,
                        status="failed",
                        message="视频渲染失败",
                        error=str(exc),
                    )

            thread = threading.Thread(target=_demo_render_worker, name=f"process-{job_id}", daemon=True)
            thread.start()
            return {"job_id": job_id, "status": "queued"}

        job = jobs.create("process", project_id, message="已应用确认后的球员名单与排布")
        job_id = job["job_id"]
        result_url = f"/api/projects/{project_id}/telemetry"
        jobs.update(
            job_id,
            status="completed",
            progress=1.0,
            message=f"已应用确认名单：当前 {len(result.players)} 名球员",
            result_url=result_url,
        )
        return {
            "job_id": job_id,
            "status": "done",
            "result_url": result_url,
        }

    # ------------------------------------------------------------------
    # 8. Job Status Polling
    # ------------------------------------------------------------------

    @app.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {
            "job_id": job["job_id"],
            "type": job["type"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "result_url": job["result_url"],
            "error": job["error"],
        }

    # ------------------------------------------------------------------
    # 9. Get Telemetry (AnalysisResult JSON)
    # ------------------------------------------------------------------

    @app.get("/api/projects/{project_id}/telemetry")
    def get_telemetry(project_id: str) -> dict[str, Any]:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        tpath = store.find_telemetry_path(proj_dir)
        if tpath is None:
            raise HTTPException(status_code=404, detail=f"Telemetry not found for project {project_id}")
        result = AnalysisResult.from_json(tpath)
        return result.to_dict()

    # ------------------------------------------------------------------
    # 10. Patch Players (Rename & Merge)
    # ------------------------------------------------------------------

    @app.patch("/api/projects/{project_id}/players")
    def patch_players(project_id: str, payload: PlayersPatchRequest) -> dict[str, Any]:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        tpath = store.find_telemetry_path(proj_dir)
        if tpath is None:
            raise HTTPException(status_code=404, detail=f"Telemetry not found for project {project_id}")

        result = AnalysisResult.from_json(tpath)
        result = _apply_players_patch(result, payload)
        result.to_json(tpath)

        game_stats_dict, total_stats_dict = _serialize_stats_maps(result)
        return {
            "status": "ok",
            "players": [p.to_dict() for p in result.players],
            "games": [g.to_dict() for g in result.games],
            "events": [e.to_dict() for e in result.events],
            "game_stats": game_stats_dict,
            "total_stats": total_stats_dict,
        }

    # ------------------------------------------------------------------
    # 11. Patch Single Event (Edit / Delete)
    # ------------------------------------------------------------------

    @app.patch("/api/projects/{project_id}/events/{event_id}")
    def patch_event(
        project_id: str,
        event_id: str,
        payload: EventPatchRequest,
    ) -> dict[str, Any]:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        tpath = store.find_telemetry_path(proj_dir)
        if tpath is None:
            raise HTTPException(status_code=404, detail=f"Telemetry not found for project {project_id}")

        result = AnalysisResult.from_json(tpath)
        idx = next((i for i, e in enumerate(result.events) if e.id == event_id), None)
        if idx is None:
            raise HTTPException(status_code=404, detail=f"Event not found: {event_id}")

        updated_event_dict: Optional[dict[str, Any]] = None
        if payload.deleted:
            result.events.pop(idx)
            for other in result.events:
                if other.linked_event_id == event_id:
                    other.linked_event_id = None
        else:
            ev = result.events[idx]
            if payload.player_id is not None:
                valid_pids = {p.id for p in result.players}
                if valid_pids and payload.player_id not in valid_pids:
                    raise HTTPException(status_code=400, detail=f"Unknown player_id: {payload.player_id}")
                ev.player_id = str(payload.player_id)

            if payload.type is not None:
                new_type = payload.type.strip().upper()
                ev.type = new_type
                if new_type != "SCORE" and payload.points is None:
                    ev.points = 0
                elif new_type == "SCORE" and payload.points is None and ev.points == 0:
                    if ev.shot_xy is not None:
                        court_size = (
                            tuple(result.meta.court_size_m[:2])
                            if len(result.meta.court_size_m) >= 2
                            else (15.0, 14.0)
                        )
                        pts, _ = score_points_for_shot(
                            ev.shot_xy,
                            result.calibration.rim_court_xy,
                            scoring_rule=result.meta.scoring_rule,
                            court_size_m=court_size,
                        )
                        ev.points = int(pts)
                    else:
                        ev.points = 2 if str(result.meta.scoring_rule).lower().strip() in ("2_3_fiba", "fiba", "2_3") else 1

            if payload.points is not None:
                ev.points = max(0, int(payload.points))

            if payload.description is not None:
                ev.description = str(payload.description)

            updated_event_dict = ev.to_dict()

        result.game_stats, result.total_stats = aggregate_stats(
            result.games, result.players, result.events
        )
        result.to_json(tpath)

        game_stats_dict, total_stats_dict = _serialize_stats_maps(result)
        return {
            "status": "ok",
            "event_id": event_id,
            "deleted": bool(payload.deleted),
            "event": updated_event_dict,
            "event_count": len(result.events),
            "game_stats": game_stats_dict,
            "total_stats": total_stats_dict,
        }

    # ------------------------------------------------------------------
    # 12. Launch Background 9:16 Export Job
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/export")
    def export_project(
        project_id: str,
        payload: Optional[ExportRequest] = None,
    ) -> dict[str, Any]:
        req = payload or ExportRequest()
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        video_path = store.find_source_video(proj_dir)
        tpath = store.find_telemetry_path(proj_dir)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"No source video found for project {project_id}")
        if tpath is None:
            raise HTTPException(status_code=404, detail=f"No telemetry found for project {project_id}")

        job = jobs.create("export", project_id, message="已加入 9:16 视频渲染队列")
        job_id = job["job_id"]
        export_filename = "demo_9x16.mp4" if project_id == "demo" else "export.mp4"
        export_path = proj_dir / export_filename

        def _worker() -> None:
            try:
                jobs.update(job_id, status="running", progress=0.10, message="正在加载分析数据与视频流...")
                from .renderer_9x16 import render_split_screen_video

                result = AnalysisResult.from_json(tpath)
                if req.scoring_rule:
                    result = _apply_scoring_rule(result, req.scoring_rule)

                focus_label = req.focus_player_id or "全局视角"
                jobs.update(
                    job_id,
                    progress=0.25,
                    message=f"正在使用 FFmpeg 渲染 9:16 分屏视频 ({focus_label})...",
                )
                render_split_screen_video(
                    video_path=str(video_path),
                    result=result,
                    output_path=str(export_path),
                    focus_player_id=req.focus_player_id,
                    outro_sec=float(req.outro_sec),
                    prefer_nvenc=bool(req.prefer_nvenc),
                )

                meta = store.read_meta(proj_dir)
                meta["export_filename"] = export_filename
                store.write_meta(proj_dir, meta)

                jobs.update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message="9:16 成品视频渲染完成",
                    result_url=f"/api/projects/{project_id}/video/export",
                )
            except Exception as exc:
                jobs.update(
                    job_id,
                    status="failed",
                    message="视频渲染失败",
                    error=str(exc),
                )

        thread = threading.Thread(target=_worker, name=f"export-{job_id}", daemon=True)
        thread.start()

        return {"job_id": job_id, "status": "queued"}

    # ------------------------------------------------------------------
    # 12b. Launch Background 3D Court Shot Close-Up Job (SMPL / Xbot)
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/shot3d")
    def generate_shot3d_project(
        project_id: str,
        payload: Optional[Shot3DRequest] = None,
    ) -> dict[str, Any]:
        req = payload or Shot3DRequest()
        if req.layout not in ("split_9x16", "cut_16x9"):
            raise HTTPException(status_code=400, detail=f"Invalid layout: {req.layout}")
        if req.body_model not in ("smpl", "xbot", "capsule"):
            raise HTTPException(status_code=400, detail=f"Invalid body_model: {req.body_model}")

        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        video_path = store.find_source_video(proj_dir)
        tpath = store.find_telemetry_path(proj_dir)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"No source video found for project {project_id}")
        if tpath is None:
            raise HTTPException(status_code=404, detail=f"No telemetry found for project {project_id}")

        job = jobs.create("shot3d", project_id, message="已加入 3D 进球特写渲染队列")
        job_id = job["job_id"]
        safe_ev = re.sub(r"[^a-zA-Z0-9_-]", "_", req.event_id or "first")
        out_dir = proj_dir / "shot3d"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"shot3d_{safe_ev}_{req.body_model}_{req.layout}.mp4"
        out_path = out_dir / out_name

        def _worker() -> None:
            try:
                jobs.update(
                    job_id,
                    status="running",
                    progress=0.12,
                    message=f"正在初始化 3D 球场与人体模型 ({req.body_model.upper()})...",
                )
                from .shot_3d_closeup import ShotHighlightSpec, generate_shot_3d_closeup

                jobs.update(
                    job_id,
                    progress=0.35,
                    message="正在重建 3D 动作、自动识别打板并渲染特写视频...",
                )
                res = generate_shot_3d_closeup(
                    ShotHighlightSpec(
                        video_path=video_path,
                        telemetry_path=tpath,
                        output_path=out_path,
                        event_id=req.event_id,
                        focus_player_id=req.focus_player_id,
                        t_release=req.t_release,
                        t_swish=req.t_swish,
                        layout=req.layout,
                        body_model=req.body_model,
                        use_nvenc=bool(req.prefer_nvenc),
                    )
                )
                jobs.update(
                    job_id,
                    status="completed",
                    progress=1.0,
                    message=f"3D 进球特写完成 ({res['shooter']} +{res['points']}分)",
                    result_url=f"/api/projects/{project_id}/shot3d/{out_name}",
                )
            except Exception as exc:
                jobs.update(
                    job_id,
                    status="failed",
                    message="3D 进球特写渲染失败",
                    error=str(exc),
                )

        thread = threading.Thread(target=_worker, name=f"shot3d-{job_id}", daemon=True)
        thread.start()
        return {"job_id": job_id, "status": "queued"}

    @app.get("/api/projects/{project_id}/shot3d/{filename}")
    def get_shot3d_video(project_id: str, filename: str) -> FileResponse:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        safe_name = Path(filename).name
        file_path = proj_dir / "shot3d" / safe_name
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"3D highlight not found: {safe_name}")
        return FileResponse(path=str(file_path), media_type="video/mp4", filename=safe_name)

    # ------------------------------------------------------------------
    # 13. Video Streaming with HTTP Range (206 Partial Content) Support
    # ------------------------------------------------------------------

    @app.get("/api/projects/{project_id}/video/source")
    def get_source_video(project_id: str) -> FileResponse:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        video_path = store.find_source_video(proj_dir)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"Source video not found for project {project_id}")
        return FileResponse(
            path=str(video_path),
            media_type="video/mp4",
            filename=video_path.name,
        )

    @app.get("/api/projects/{project_id}/video/export")
    def get_export_video(project_id: str) -> FileResponse:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        export_path = store.find_export_video(proj_dir)
        if export_path is None:
            raise HTTPException(status_code=404, detail=f"Exported video not found for project {project_id}")
        return FileResponse(
            path=str(export_path),
            media_type="video/mp4",
            filename=export_path.name,
        )

    @app.get("/api/projects/{project_id}/avatars/{filename}")
    def get_player_avatar(project_id: str, filename: str) -> FileResponse:
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        safe_name = Path(filename).name
        avatar_path = proj_dir / "avatars" / safe_name
        if not avatar_path.is_file():
            raise HTTPException(status_code=404, detail=f"Avatar not found: {safe_name}")
        media = "image/jpeg" if avatar_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return FileResponse(path=str(avatar_path), media_type=media)

    # ------------------------------------------------------------------
    # 13b. Multi-Segment Video Splitting & Multi-Clip Stats Merging
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/detect-segments")
    def detect_project_segments(
        project_id: str,
        payload: Optional[DetectSegmentsRequest] = None,
    ) -> dict[str, Any]:
        req = payload or DetectSegmentsRequest()
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        video_path = store.find_source_video(proj_dir)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"No source video found for project {project_id}")

        from .video_splitter import detect_video_segments

        try:
            segments = detect_video_segments(
                str(video_path),
                min_segment_sec=float(req.min_segment_sec),
                scene_threshold=float(req.scene_threshold),
                sample_fps=float(req.sample_fps),
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"镜头分段检测失败: {exc}") from exc

        meta = store.read_meta(proj_dir)
        duration_sec = (
            float(segments[-1]["end_sec"])
            if segments
            else float(meta.get("duration_sec") or 0.0)
        )
        return {
            "project_id": project_id,
            "duration_sec": round(duration_sec, 3),
            "segments": segments,
        }

    @app.post("/api/projects/{project_id}/split")
    def split_project_video(
        project_id: str,
        payload: Optional[SplitProjectRequest] = None,
    ) -> dict[str, Any]:
        req = payload or SplitProjectRequest()
        proj_dir = store.get_project_dir(project_id, must_exist=True, ensure_demo=True)
        video_path = store.find_source_video(proj_dir)
        if video_path is None:
            raise HTTPException(status_code=404, detail=f"No source video found for project {project_id}")

        from .video_splitter import detect_video_segments, split_video_segments

        parent_summary = store.summarize_project(project_id, proj_dir)
        parent_name = parent_summary["name"]

        custom_names: dict[int, Optional[str]] = {}
        if req.segments:
            seg_dicts: list[dict[str, Any]] = []
            for idx, seg in enumerate(req.segments, start=1):
                start_s = float(seg.start_sec)
                end_s = float(seg.end_sec)
                if start_s < 0.0 or end_s <= start_s:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid segment #{idx}: start_sec={start_s}, end_sec={end_s}",
                    )
                seg_dicts.append(
                    {
                        "index": idx,
                        "start_sec": start_s,
                        "end_sec": end_s,
                        "duration_sec": round(end_s - start_s, 3),
                        "reason": seg.reason or ("initial" if idx == 1 else "manual_cut"),
                    }
                )
                custom_names[idx] = seg.name.strip() if seg.name and seg.name.strip() else None
        else:
            seg_dicts = detect_video_segments(
                str(video_path),
                min_segment_sec=float(req.min_segment_sec),
                scene_threshold=float(req.scene_threshold),
                sample_fps=float(req.sample_fps),
            )
            if not seg_dicts:
                raise HTTPException(status_code=400, detail="未能检测到有效视频片段。")

        tmp_split_dir = proj_dir / f"_split_tmp_{uuid.uuid4().hex[:6]}"
        tmp_split_dir.mkdir(parents=True, exist_ok=True)
        child_projects: list[dict[str, Any]] = []
        try:
            cut_results = split_video_segments(
                str(video_path),
                seg_dicts,
                str(tmp_split_dir),
            )
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            for idx, cut in enumerate(cut_results, start=1):
                seg_idx = int(cut.get("index", idx))
                cut_path = Path(str(cut["output_path"]))
                if not cut_path.is_file():
                    continue

                child_id = f"proj_{stamp}_seg{seg_idx}_{uuid.uuid4().hex[:4]}"
                child_dir = store.projects_dir / child_id
                child_dir.mkdir(parents=True, exist_ok=True)

                dest_video = child_dir / "source.mp4"
                shutil.move(str(cut_path), str(dest_video))

                seg_name = custom_names.get(seg_idx) or f"{parent_name} · 片段{seg_idx}"
                child_meta: dict[str, Any] = {
                    "project_id": child_id,
                    "name": seg_name,
                    "video_filename": "source.mp4",
                    "parent_project_id": project_id,
                    "segment_index": seg_idx,
                    "segment_start_sec": float(cut.get("start_sec", 0.0)),
                    "segment_end_sec": float(cut.get("end_sec", 0.0)),
                    "camera_angle": "center",
                    "created_at": _utc_now_iso(),
                }
                store.write_meta(child_dir, child_meta)

                extracted = store.extract_frame0(child_dir, force=True)
                if extracted is not None:
                    _, vinfo = extracted
                    child_meta.update(vinfo)
                    store.write_meta(child_dir, child_meta)

                child_projects.append(store.summarize_project(child_id, child_dir))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"视频拆分失败: {exc}") from exc
        finally:
            shutil.rmtree(tmp_split_dir, ignore_errors=True)

        return {
            "parent_project_id": project_id,
            "child_projects": child_projects,
        }

    @app.post("/api/sessions/merge")
    def merge_sessions(payload: MergeSessionRequest) -> dict[str, Any]:
        if not payload.project_ids:
            raise HTTPException(status_code=400, detail="project_ids must contain at least one project.")

        ordered_ids = list(dict.fromkeys(str(pid).strip() for pid in payload.project_ids if str(pid).strip()))
        if not ordered_ids:
            raise HTTPException(status_code=400, detail="project_ids must contain at least one valid project.")

        project_entries: list[dict[str, Any]] = []
        for pid in ordered_ids:
            pdir = store.get_project_dir(pid, must_exist=True, ensure_demo=True)
            tpath = store.find_telemetry_path(pdir)
            if tpath is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"项目 {pid} 尚未生成分析统计数据 (telemetry.json)，无法参与合并。",
                )
            summary = store.summarize_project(pid, pdir)
            result = AnalysisResult.from_json(tpath)
            project_entries.append(
                {
                    "project_id": pid,
                    "name": summary["name"],
                    "telemetry": result,
                }
            )

        from .video_splitter import merge_project_telemetry

        merged = merge_project_telemetry(
            project_entries,
            title=payload.title.strip() or "合并多段比赛统计",
            name_aliases=payload.name_aliases or None,
        )

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        session_id = f"session_{stamp}_{uuid.uuid4().hex[:6]}"
        session_record = dict(merged)
        session_record["session_id"] = session_id
        session_record["created_at"] = _utc_now_iso()
        session_record["project_ids"] = ordered_ids

        store.sessions_dir.mkdir(parents=True, exist_ok=True)
        out_path = store.sessions_dir / f"{session_id}.json"
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(session_record, fh, ensure_ascii=False, indent=2)

        return session_record

    @app.get("/api/sessions")
    def list_sessions() -> list[dict[str, Any]]:
        if not store.sessions_dir.is_dir():
            return []
        files = [p for p in store.sessions_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        sessions: list[dict[str, Any]] = []
        for fp in files:
            try:
                with fp.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict):
                    data.setdefault("session_id", fp.stem)
                    sessions.append(data)
            except Exception:
                continue
        return sessions

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        sid = store._validate_project_id(session_id)
        fp = store.sessions_dir / f"{sid}.json"
        if not fp.is_file():
            raise HTTPException(status_code=404, detail=f"Session not found: {sid}")
        with fp.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------
    # 14. Static Mount for Zero-Install 9:16 Mobile Web Preview
    # ------------------------------------------------------------------

    preview_dir = ws_path / "mobile_app" / "web_preview"
    if preview_dir.is_dir():
        app.mount(
            "/preview",
            StaticFiles(directory=str(preview_dir), html=True),
            name="preview",
        )
    else:
        # Allow web_preview to be populated after create_app() without restarting
        app.mount(
            "/preview",
            StaticFiles(directory=str(preview_dir), html=True, check_dir=False),
            name="preview",
        )

    return app


app = create_app()
