"""Synthetic fixed-camera 1280x720 half-court basketball video & telemetry demo generator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .analytics import (
    DEFAULT_COURT_SIZE_M,
    aggregate_stats,
    interpolate_ball_pass,
    interpolate_ball_shot,
    project_ball_possession,
    score_points_for_shot,
)
from .schema import (
    AnalysisResult,
    CourtCalibration,
    FrameBallState,
    FramePlayerState,
    GameEvent,
    GameSegment,
    PlayerInfo,
    ProjectMeta,
    TelemetryFrame,
)

# Video & court constants
VIDEO_WIDTH: int = 1280
VIDEO_HEIGHT: int = 720
VIDEO_FPS: float = 30.0
TELEMETRY_HZ: float = 15.0
DURATION_SEC: float = 24.0
COURT_W_M: float = DEFAULT_COURT_SIZE_M[0]  # 15.0m
COURT_H_M: float = DEFAULT_COURT_SIZE_M[1]  # 14.0m
RIM_WORLD_XYZ: tuple[float, float, float] = (7.5, 1.575, 3.05)
RIM_COURT_XY_NORM: list[float] = [RIM_WORLD_XYZ[0] / COURT_W_M, RIM_WORLD_XYZ[1] / COURT_H_M]


# ---------------------------------------------------------------------------
# 1. Exact 3D Fixed-Camera Projection & Ground-Plane Homography
# ---------------------------------------------------------------------------


class SyntheticCourtCamera:
    """Pinhole camera supporting center, left-oblique (~45°), and right-oblique (~45°) views."""

    def __init__(
        self,
        width: int = VIDEO_WIDTH,
        height: int = VIDEO_HEIGHT,
        camera_angle: str = "center",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        angle = str(camera_angle).lower().strip()
        if angle not in ("center", "left", "right"):
            raise ValueError(f"Unsupported camera_angle={camera_angle!r}; expected 'center', 'left', or 'right'")
        self.camera_angle = angle

        if angle == "center":
            self.cam_pos = np.array([7.5, 20.8, 5.4], dtype=np.float64)
            target = np.array([7.5, 5.5, 1.0], dtype=np.float64)
            base_f = 720.0
            cy_ratio = 0.458
        elif angle == "left":
            # Realistic ~45-degree left-sideline oblique tripod (far right baseline corner near/outside edge)
            self.cam_pos = np.array([-2.6, 15.6, 4.4], dtype=np.float64)
            target = np.array([7.4, 4.4, 1.0], dtype=np.float64)
            base_f = 840.0
            cy_ratio = 0.465
        else:  # "right"
            # Mirror ~45-degree right-sideline oblique tripod (far left baseline corner near/outside edge)
            self.cam_pos = np.array([17.6, 15.6, 4.4], dtype=np.float64)
            target = np.array([7.6, 4.4, 1.0], dtype=np.float64)
            base_f = 840.0
            cy_ratio = 0.465

        fwd = target - self.cam_pos
        self.fwd = fwd / np.linalg.norm(fwd)
        # In our court coordinate convention (+X right when looking toward -Y, +Z up),
        # world_up x fwd points to image right (+u), and right x fwd points downward (+v).
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_up, self.fwd)
        self.right = right / np.linalg.norm(right)
        down = np.cross(self.right, self.fwd)
        self.down = down / np.linalg.norm(down)

        self.f = base_f * (self.width / 1280.0)
        self.cx = 0.5 * self.width
        self.cy = cy_ratio * self.height

        # Build exact ground-plane (Z=0) homography: court_m [X, Y, 1] -> image_px [u, v, 1]
        self.h_court_to_img = self._build_ground_homography()
        self.h_img_to_court = np.linalg.inv(self.h_court_to_img)
        self.h_img_to_court = self.h_img_to_court / self.h_img_to_court[2, 2]

    def _build_ground_homography(self) -> np.ndarray:
        c = self.cam_pos
        r = self.right
        d = self.down
        f_vec = self.fwd

        # For P = (X, Y, 0), delta = P - C = [X - Cx, Y - Cy, -Cz]
        # x_cam = r . delta, y_cam = d . delta, z_cam = f_vec . delta
        m_cam = np.array(
            [
                [r[0], r[1], -float(np.dot(r, c))],
                [d[0], d[1], -float(np.dot(d, c))],
                [f_vec[0], f_vec[1], -float(np.dot(f_vec, c))],
            ],
            dtype=np.float64,
        )
        k_mat = np.array(
            [
                [self.f, 0.0, self.cx],
                [0.0, self.f, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        h_mat = k_mat @ m_cam
        return h_mat / h_mat[2, 2]

    def project(self, x: float, y: float, z: float = 0.0) -> tuple[float, float, float]:
        """Project 3D court meters ``(x, y, z)`` -> ``(u_px, v_px, z_cam)``."""
        delta = np.array([x, y, z], dtype=np.float64) - self.cam_pos
        x_cam = float(np.dot(self.right, delta))
        y_cam = float(np.dot(self.down, delta))
        z_cam = max(float(np.dot(self.fwd, delta)), 0.1)
        u = self.cx + self.f * (x_cam / z_cam)
        v = self.cy + self.f * (y_cam / z_cam)
        return (u, v, z_cam)

    def project_pt(self, x: float, y: float, z: float = 0.0) -> tuple[int, int]:
        u, v, _ = self.project(x, y, z)
        return (int(round(u)), int(round(v)))

    def build_calibration(self) -> CourtCalibration:
        """Create an exact CourtCalibration matching this synthetic camera.

        For oblique views (``left`` / ``right``), selects ``>= 4`` strictly visible
        interior/sideline landmarks inside the frame rather than cropped baseline corners.
        """
        if self.camera_angle == "center":
            court_points_m = [
                [0.0, 0.0],
                [15.0, 0.0],
                [5.05, 0.0],
                [9.95, 0.0],
                [5.05, 5.8],
                [9.95, 5.8],
            ]
        else:
            # Candidate interior & sideline FIBA landmarks; pick all strictly inside frame
            candidates_m = [
                [5.05, 0.0],    # paint_baseline_left
                [9.95, 0.0],    # paint_baseline_right
                [5.05, 5.8],    # ft_elbow_left
                [9.95, 5.8],    # ft_elbow_right
                [7.5, 5.8],     # ft_center
                [7.5, 8.325],   # three_pt_top
                [2.73, 6.35],   # three_pt_left_wing
                [12.27, 6.35],  # three_pt_right_wing
                [0.9, 2.99],    # three_pt_left_corner
                [14.1, 2.99],   # three_pt_right_corner
            ]
            margin = 24.0
            court_points_m = []
            for pt in candidates_m:
                u, v, zc = self.project(pt[0], pt[1], 0.0)
                if zc > 0.5 and margin <= u <= (self.width - margin) and margin <= v <= (self.height - margin):
                    court_points_m.append(pt)
            if len(court_points_m) < 4:
                court_points_m = [[5.05, 0.0], [9.95, 0.0], [5.05, 5.8], [9.95, 5.8]]

        court_points_px = [
            [round(self.project(pt[0], pt[1], 0.0)[0], 2), round(self.project(pt[0], pt[1], 0.0)[1], 2)]
            for pt in court_points_m
        ]

        # Rim bbox from projected 0.48m ring around (7.5, 1.575, 3.05)
        rx, ry, rz = RIM_WORLD_XYZ
        rim_pts = [
            self.project(rx + 0.28 * math.cos(a), ry + 0.28 * math.sin(a), rz + (0.06 if i % 2 == 0 else -0.06))
            for i, a in enumerate(np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False))
        ]
        rim_bbox = [
            round(min(p[0] for p in rim_pts), 2),
            round(min(p[1] for p in rim_pts), 2),
            round(max(p[0] for p in rim_pts), 2),
            round(max(p[1] for p in rim_pts), 2),
        ]

        # Backboard bbox at Y=1.20, X in [6.60, 8.40], Z in [2.90, 3.95]
        bb_pts = [
            self.project(6.60, 1.20, 2.90),
            self.project(8.40, 1.20, 2.90),
            self.project(6.60, 1.20, 3.95),
            self.project(8.40, 1.20, 3.95),
        ]
        backboard_bbox = [
            round(min(p[0] for p in bb_pts), 2),
            round(min(p[1] for p in bb_pts), 2),
            round(max(p[0] for p in bb_pts), 2),
            round(max(p[1] for p in bb_pts), 2),
        ]

        # Court polygon (slight margin outside court lines to keep baseline/sideline players in)
        poly_m = [[-0.6, -0.5], [15.6, -0.5], [15.6, 14.3], [-0.6, 14.3]]
        court_polygon_px = [
            [round(self.project(pt[0], pt[1], 0.0)[0], 2), round(self.project(pt[0], pt[1], 0.0)[1], 2)]
            for pt in poly_m
        ]

        calib_kwargs: dict[str, object] = {
            "image_width": self.width,
            "image_height": self.height,
            "court_points_px": court_points_px,
            "court_points_m": court_points_m,
            "homography": [[float(v) for v in row] for row in self.h_img_to_court.tolist()],
            "rim_bbox": rim_bbox,
            "backboard_bbox": backboard_bbox,
            "rim_court_xy": list(RIM_COURT_XY_NORM),
            "court_polygon_px": court_polygon_px,
        }
        if "camera_angle" in CourtCalibration.__dataclass_fields__:
            calib_kwargs["camera_angle"] = self.camera_angle
        return CourtCalibration(**calib_kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Scripted 2-Game Play Choreography (0-12s Game 1, 12-24s Game 2)
# ---------------------------------------------------------------------------


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _eval_waypoints(waypoints: list[tuple[float, float, float]], t: float) -> tuple[float, float, float]:
    """Interpolate ``(t, x_m, y_m)`` keyframes with smooth easing; returns ``(x_m, y_m, speed_mps)``."""
    if t <= waypoints[0][0]:
        return (waypoints[0][1], waypoints[0][2], 0.0)
    if t >= waypoints[-1][0]:
        return (waypoints[-1][1], waypoints[-1][2], 0.0)
    for idx in range(len(waypoints) - 1):
        t0, x0, y0 = waypoints[idx]
        t1, x1, y1 = waypoints[idx + 1]
        if t0 <= t <= t1:
            dt = max(t1 - t0, 1e-6)
            u = _smoothstep((t - t0) / dt)
            x = x0 + (x1 - x0) * u
            y = y0 + (y1 - y0) * u
            speed = math.hypot(x1 - x0, y1 - y0) / dt
            return (x, y, speed)
    return (waypoints[-1][1], waypoints[-1][2], 0.0)


@dataclass
class _PlayerSpec:
    info: PlayerInfo
    jersey_num: str
    height_m: float
    skin_bgr: tuple[int, int, int]
    waypoints: list[tuple[float, float, float]]
    active_range: tuple[float, float]


@dataclass
class _BallSample:
    x_m: float
    y_m: float
    z_m: float
    x_norm: float
    y_norm: float
    h_norm: float
    state: str
    owner: Optional[str]
    swish_intensity: float = 0.0


def _build_players_and_games(avatars_dir: Path) -> tuple[list[_PlayerSpec], list[GameSegment]]:
    specs = [
        _PlayerSpec(
            info=PlayerInfo(id="p1", name="小王", color="#FF5A36", avatar_path=str(avatars_dir / "p1.png")),
            jersey_num="7",
            height_m=1.83,
            skin_bgr=(158, 192, 224),
            active_range=(0.0, 24.0),
            waypoints=[
                (0.0, 10.6, 8.6),
                (1.8, 11.9, 7.2),  # Flares out beyond 3pt arc on right wing (dist ~7.15m)
                (3.6, 11.9, 7.2),  # Catch & shoot!
                (5.2, 10.8, 6.4),
                (7.5, 9.6, 5.4),
                (9.5, 10.4, 5.8),
                (12.0, 8.4, 8.6),  # Game 2 starts
                (14.5, 7.8, 8.4),
                (15.6, 7.4, 8.2),  # Receives kickout from p5
                (16.6, 7.0, 7.8),  # Passes to p5 at left wing
                (18.8, 7.4, 7.5),
                (21.2, 6.4, 6.2),
                (24.0, 7.0, 7.0),
            ],
        ),
        _PlayerSpec(
            info=PlayerInfo(id="p2", name="老张", color="#3B82F6", avatar_path=str(avatars_dir / "p2.png")),
            jersey_num="23",
            height_m=1.86,
            skin_bgr=(146, 180, 212),
            active_range=(0.0, 24.0),
            waypoints=[
                (0.0, 7.2, 9.2),
                (1.6, 7.8, 8.4),
                (2.3, 8.2, 8.0),  # Passes to p1
                (4.6, 8.0, 7.2),
                (6.8, 6.4, 5.6),  # Defends p4
                (8.6, 6.8, 4.4),
                (11.0, 7.2, 6.6),
                (12.0, 10.2, 7.6),  # Game 2 starts
                (14.8, 10.6, 6.2),
                (17.5, 10.4, 6.6),
                (19.2, 9.5, 7.8),  # Receives ball for solo drive
                (21.0, 8.6, 3.6),  # Floater in paint!
                (22.4, 8.8, 3.2),
                (24.0, 9.4, 5.2),
            ],
        ),
        _PlayerSpec(
            info=PlayerInfo(id="p3", name="阿杰", color="#10B981", avatar_path=str(avatars_dir / "p3.png")),
            jersey_num="11",
            height_m=1.88,
            skin_bgr=(152, 186, 218),
            active_range=(0.0, 24.0),
            waypoints=[
                (0.0, 9.4, 5.6),
                (2.4, 10.4, 5.8),  # Closes out on p1
                (4.4, 9.8, 5.2),
                (6.8, 8.8, 4.4),
                (8.4, 8.6, 3.2),  # Crashes glass & grabs rebound!
                (9.2, 8.5, 3.0),
                (10.0, 8.1, 2.4),  # Drives in for putback layup!
                (11.2, 8.2, 3.4),
                (12.0, 4.8, 7.6),  # Game 2: takes perimeter shot
                (13.4, 4.8, 7.4),  # Pull-up miss
                (15.2, 5.4, 6.0),
                (17.8, 4.6, 5.4),  # Closes out on p5
                (20.6, 7.6, 4.4),  # Defends p2 drive
                (24.0, 6.8, 5.4),
            ],
        ),
        _PlayerSpec(
            info=PlayerInfo(id="p4", name="大刘", color="#F59E0B", avatar_path=str(avatars_dir / "p4.png")),
            jersey_num="34",
            height_m=1.91,
            skin_bgr=(140, 174, 206),
            active_range=(0.0, 11.99),  # Subbed out at 12.0s!
            waypoints=[
                (0.0, 5.2, 5.0),
                (3.0, 5.8, 4.4),
                (5.2, 4.4, 5.8),  # Receives reset
                (6.8, 4.2, 5.4),  # Mid-range jumper (misses)
                (8.4, 5.4, 4.4),
                (10.2, 6.4, 4.0),
                (11.4, 12.2, 6.8),  # Walks off toward right sideline for substitution
                (12.0, 14.2, 7.2),
            ],
        ),
        _PlayerSpec(
            info=PlayerInfo(id="p5", name="陈哥", color="#A855F7", avatar_path=str(avatars_dir / "p5.png")),
            jersey_num="8",
            height_m=1.85,
            skin_bgr=(154, 188, 220),
            active_range=(12.0, 24.0),  # Enters at 12.0s for Game 2!
            waypoints=[
                (12.0, 2.2, 5.8),  # Steps onto court from left side
                (13.4, 5.6, 4.2),
                (14.4, 6.2, 3.4),  # Grabs rebound!
                (15.2, 6.2, 3.5),  # Kicks out to p1
                (16.6, 2.6, 6.3),  # Cuts out to left wing beyond 3pt arc (dist ~6.80m!)
                (17.9, 2.4, 6.4),  # Catches assist from p1 & shoots! (dist = 7.02m >= 6.75m)
                (19.6, 3.8, 5.8),
                (21.4, 5.8, 4.6),
                (24.0, 4.6, 6.0),
            ],
        ),
    ]

    games = [
        GameSegment(
            game_id="game_1",
            index=1,
            start_sec=0.0,
            end_sec=12.0,
            roster=["p1", "p2", "p3", "p4"],
        ),
        GameSegment(
            game_id="game_2",
            index=2,
            start_sec=12.0,
            end_sec=24.0,
            roster=["p1", "p2", "p3", "p5"],
        ),
    ]
    return specs, games


def _active_players_at(specs: list[_PlayerSpec], t: float) -> dict[str, tuple[float, float, float, _PlayerSpec]]:
    out: dict[str, tuple[float, float, float, _PlayerSpec]] = {}
    for sp in specs:
        t_lo, t_hi = sp.active_range
        if t_lo <= t <= t_hi + 1e-6:
            xm, ym, spd = _eval_waypoints(sp.waypoints, t)
            out[sp.info.id] = (xm, ym, spd, sp)
    return out


def _eval_ball_at(specs: list[_PlayerSpec], t: float) -> _BallSample:
    """Evaluate exact 3D + normalized 2D ball state for the scripted 24s demo."""
    active = _active_players_at(specs, t)
    spec_map = {sp.info.id: sp for sp in specs}

    def p_xy_m(pid: str, at_t: float) -> tuple[float, float]:
        x, y, _ = _eval_waypoints(spec_map[pid].waypoints, at_t)
        return (x, y)

    def p_xy_norm(pid: str, at_t: float) -> tuple[float, float]:
        x, y = p_xy_m(pid, at_t)
        return (x / COURT_W_M, y / COURT_H_M)

    def possession(pid: str, at_t: float) -> _BallSample:
        px, py = p_xy_m(pid, at_t)
        nx, ny, h = project_ball_possession((px / COURT_W_M, py / COURT_H_M), RIM_COURT_XY_NORM, at_t)
        bx_m, by_m = nx * COURT_W_M, ny * COURT_H_M
        # Dribble bounce between 0.15m and 1.15m
        bz_m = 0.15 + 1.0 * abs(math.sin(math.pi * 1.8 * at_t))
        return _BallSample(bx_m, by_m, bz_m, nx, ny, h, "POSSESSION", pid)

    def pass_arc(p_from: str, p_to: str, t0: float, t1: float, peak_z: float = 2.0) -> _BallSample:
        u = max(0.0, min(1.0, (t - t0) / max(t1 - t0, 1e-6)))
        s_norm = p_xy_norm(p_from, t0)
        e_norm = p_xy_norm(p_to, t1)
        nx, ny, h = interpolate_ball_pass(s_norm, e_norm, u, peak_h=0.45)
        bx_m, by_m = nx * COURT_W_M, ny * COURT_H_M
        bz_m = 1.25 + 4.0 * u * (1.0 - u) * max(0.2, peak_z - 1.25)
        return _BallSample(bx_m, by_m, bz_m, nx, ny, h, "PASS", None)

    def shot_arc(shooter: str, t0: float, t1: float, peak_z: float = 4.65) -> _BallSample:
        u = max(0.0, min(1.0, (t - t0) / max(t1 - t0, 1e-6)))
        s_norm = p_xy_norm(shooter, t0)
        nx, ny, h = interpolate_ball_shot(s_norm, RIM_COURT_XY_NORM, u, peak_h=1.0)
        bx_m, by_m = nx * COURT_W_M, ny * COURT_H_M
        z_linear = 2.05 + (RIM_WORLD_XYZ[2] - 2.05) * u
        bz_m = z_linear + 4.0 * u * (1.0 - u) * max(0.5, peak_z - 2.55)
        return _BallSample(bx_m, by_m, bz_m, nx, ny, h, "SHOT", None)

    def rim_swish(t0: float, t1: float) -> _BallSample:
        u = max(0.0, min(1.0, (t - t0) / max(t1 - t0, 1e-6)))
        bx_m = RIM_WORLD_XYZ[0]
        by_m = RIM_WORLD_XYZ[1] + 0.08 * u
        bz_m = RIM_WORLD_XYZ[2] - 2.65 * u * u
        h = max(0.08, 0.48 * (1.0 - u))
        swish = math.sin(math.pi * u)
        return _BallSample(bx_m, by_m, max(0.14, bz_m), bx_m / COURT_W_M, by_m / COURT_H_M, h, "RIM", None, swish)

    def rim_miss_bounce(t0: float, t1: float, target_xy_m: tuple[float, float]) -> _BallSample:
        u = max(0.0, min(1.0, (t - t0) / max(t1 - t0, 1e-6)))
        bx_m = RIM_WORLD_XYZ[0] + (target_xy_m[0] - RIM_WORLD_XYZ[0]) * u
        by_m = RIM_WORLD_XYZ[1] + (target_xy_m[1] - RIM_WORLD_XYZ[1]) * u
        # Clank upward slightly then arc down to rebounder's hands (~1.6m)
        bz_m = RIM_WORLD_XYZ[2] + (1.55 - RIM_WORLD_XYZ[2]) * u + 4.0 * u * (1.0 - u) * 0.95
        h = max(0.15, min(0.75, bz_m / 4.8))
        st = "RIM" if u < 0.22 else "LOOSE"
        return _BallSample(bx_m, by_m, bz_m, bx_m / COURT_W_M, by_m / COURT_H_M, h, st, None, 0.25 if u < 0.2 else 0.0)

    # --- GAME 1 (0.0s - 12.0s) ---
    # Play 1: p2 dribbles -> passes to p1 (2.2-3.0s) -> p1 shoots (3.6-4.65s) -> SWISH (4.65-5.15s)
    if t < 2.2:
        return possession("p2", t)
    if t < 3.0:
        return pass_arc("p2", "p1", 2.2, 3.0, peak_z=1.95)
    if t < 3.6:
        return possession("p1", t)
    if t < 4.65:
        return shot_arc("p1", 3.6, 4.65, peak_z=4.85)
    if t < 5.15:
        return rim_swish(4.65, 5.15)

    # Play 2: p4 receives reset (5.15-6.8s) -> mid-range shot (6.8-7.75s) -> rim miss bounce to p3 (7.75-8.55s)
    # -> p3 secures rebound (8.55-9.95s) -> p3 layup shot (9.95-10.75s) -> SWISH (10.75-11.25s)
    if t < 6.8:
        return possession("p4", t)
    if t < 7.75:
        return shot_arc("p4", 6.8, 7.75, peak_z=4.45)
    if t < 8.55:
        return rim_miss_bounce(7.75, 8.55, p_xy_m("p3", 8.55))
    if t < 9.95:
        return possession("p3", t)
    if t < 10.75:
        return shot_arc("p3", 9.95, 10.75, peak_z=3.85)
    if t < 11.25:
        return rim_swish(10.75, 11.25)
    if t < 12.0:
        # Reset pass/roll toward Game 2 start
        u = (t - 11.25) / 0.75
        p3_start = (RIM_WORLD_XYZ[0], RIM_WORLD_XYZ[1] + 0.5)
        p3_end = p_xy_m("p3", 12.0)
        bx_m = p3_start[0] + (p3_end[0] - p3_start[0]) * u
        by_m = p3_start[1] + (p3_end[1] - p3_start[1]) * u
        bz_m = 0.25 + 0.65 * abs(math.sin(math.pi * 2.0 * u))
        return _BallSample(bx_m, by_m, bz_m, bx_m / COURT_W_M, by_m / COURT_H_M, 0.14, "LOOSE", None)

    # --- GAME 2 (12.0s - 24.0s) ---
    # Play 3: p3 dribbles & shoots (12.0-14.25s) -> miss bounce to p5 (14.25-14.65s) -> p5 rebound (14.65-15.25s)
    # -> p5 kicks out to p1 (15.25-15.9s) -> p1 passes to p5 (16.4-17.2s) -> p5 catch & shoot (17.85-18.85s) -> SWISH!
    if t < 13.35:
        return possession("p3", t)
    if t < 14.25:
        return shot_arc("p3", 13.35, 14.25, peak_z=4.60)
    if t < 14.65:
        return rim_miss_bounce(14.25, 14.65, p_xy_m("p5", 14.65))
    if t < 15.25:
        return possession("p5", t)
    if t < 15.90:
        return pass_arc("p5", "p1", 15.25, 15.90, peak_z=1.90)
    if t < 16.45:
        return possession("p1", t)
    if t < 17.25:
        return pass_arc("p1", "p5", 16.45, 17.25, peak_z=2.05)
    if t < 17.85:
        return possession("p5", t)
    if t < 18.85:
        return shot_arc("p5", 17.85, 18.85, peak_z=4.85)
    if t < 19.35:
        return rim_swish(18.85, 19.35)

    # Play 4: p2 drives & scores floater (19.35-22.05s) -> SWISH (22.05-22.55s) -> loose celebration
    if t < 21.05:
        return possession("p2", t)
    if t < 22.05:
        return shot_arc("p2", 21.05, 22.05, peak_z=4.20)
    if t < 22.55:
        return rim_swish(22.05, 22.55)

    # Final gentle roll near paint (22.55-24.0s)
    u = max(0.0, min(1.0, (t - 22.55) / 1.45))
    bx_m = RIM_WORLD_XYZ[0] + 1.2 * u
    by_m = RIM_WORLD_XYZ[1] + 0.5 + 2.4 * u
    bz_m = 0.14 + 0.55 * abs(math.sin(math.pi * 2.5 * u)) * (1.0 - 0.65 * u)
    return _BallSample(bx_m, by_m, bz_m, bx_m / COURT_W_M, by_m / COURT_H_M, 0.10, "LOOSE", None)


def _build_scripted_events(specs: list[_PlayerSpec], scoring_rule: str) -> list[GameEvent]:
    """Build exact ground-truth events matching the scripted 24s play choreography."""
    spec_map = {sp.info.id: sp for sp in specs}

    def shot_xy(pid: str, at_t: float) -> list[float]:
        x, y, _ = _eval_waypoints(spec_map[pid].waypoints, at_t)
        return [round(x / COURT_W_M, 4), round(y / COURT_H_M, 4)]

    # Play 1: p1 right-wing outside 3pt arc (assisted by p2)
    s1_xy = shot_xy("p1", 3.6)
    s1_pts, _ = score_points_for_shot(s1_xy, RIM_COURT_XY_NORM, scoring_rule=scoring_rule)

    # Play 2: p3 rebound + putback inside paint
    s2_xy = shot_xy("p3", 9.95)
    s2_pts, _ = score_points_for_shot(s2_xy, RIM_COURT_XY_NORM, scoring_rule=scoring_rule)

    # Play 3: p5 rebound + left-wing outside 3pt arc (assisted by p1)
    s3_xy = shot_xy("p5", 17.85)
    s3_pts, _ = score_points_for_shot(s3_xy, RIM_COURT_XY_NORM, scoring_rule=scoring_rule)

    # Play 4: p2 paint floater
    s4_xy = shot_xy("p2", 21.05)
    s4_pts, _ = score_points_for_shot(s4_xy, RIM_COURT_XY_NORM, scoring_rule=scoring_rule)

    return [
        GameEvent(
            id="ev_0001",
            game_id="game_1",
            t=4.75,
            type="SCORE",
            player_id="p1",
            points=s1_pts,
            shot_xy=s1_xy,
            linked_event_id=None,
            confidence=0.96,
            description=f"小王 右翼远投命中 (+{s1_pts}分)",
        ),
        GameEvent(
            id="ev_0002",
            game_id="game_1",
            t=4.75,
            type="ASSIST",
            player_id="p2",
            points=0,
            shot_xy=s1_xy,
            linked_event_id="ev_0001",
            confidence=0.92,
            description="老张 助攻 小王 得分",
        ),
        GameEvent(
            id="ev_0003",
            game_id="game_1",
            t=8.95,
            type="REBOUND",
            player_id="p3",
            points=0,
            shot_xy=None,
            linked_event_id=None,
            confidence=0.90,
            description="阿杰 抢下进攻篮板",
        ),
        GameEvent(
            id="ev_0004",
            game_id="game_1",
            t=10.85,
            type="SCORE",
            player_id="p3",
            points=s2_pts,
            shot_xy=s2_xy,
            linked_event_id=None,
            confidence=0.95,
            description=f"阿杰 补篮命中 (+{s2_pts}分)",
        ),
        GameEvent(
            id="ev_0005",
            game_id="game_2",
            t=15.00,
            type="REBOUND",
            player_id="p5",
            points=0,
            shot_xy=None,
            linked_event_id=None,
            confidence=0.91,
            description="陈哥 保护下防守篮板",
        ),
        GameEvent(
            id="ev_0006",
            game_id="game_2",
            t=18.95,
            type="SCORE",
            player_id="p5",
            points=s3_pts,
            shot_xy=s3_xy,
            linked_event_id=None,
            confidence=0.96,
            description=f"陈哥 左翼远投命中 (+{s3_pts}分)",
        ),
        GameEvent(
            id="ev_0007",
            game_id="game_2",
            t=18.95,
            type="ASSIST",
            player_id="p1",
            points=0,
            shot_xy=s3_xy,
            linked_event_id="ev_0006",
            confidence=0.90,
            description="小王 助攻 陈哥 得分",
        ),
        GameEvent(
            id="ev_0008",
            game_id="game_2",
            t=22.15,
            type="SCORE",
            player_id="p2",
            points=s4_pts,
            shot_xy=s4_xy,
            linked_event_id=None,
            confidence=0.95,
            description=f"老张 突破抛投命中 (+{s4_pts}分)",
        ),
    ]


# ---------------------------------------------------------------------------
# 3. Crisp Perspective Court & Animated Character Rendering (OpenCV)
# ---------------------------------------------------------------------------


def _draw_court_polyline(
    img: np.ndarray,
    cam: SyntheticCourtCamera,
    pts_m: list[tuple[float, float]],
    color: tuple[int, int, int],
    thickness: int = 2,
    closed: bool = False,
) -> None:
    pts = np.array([cam.project_pt(x, y, 0.0) for x, y in pts_m], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=closed, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_court_polygon(
    img: np.ndarray,
    cam: SyntheticCourtCamera,
    pts_m: list[tuple[float, float]],
    color: tuple[int, int, int],
) -> None:
    pts = np.array([cam.project_pt(x, y, 0.0) for x, y in pts_m], dtype=np.int32)
    cv2.fillPoly(img, [pts], color=color, lineType=cv2.LINE_AA)


def _render_static_court_bg(cam: SyntheticCourtCamera) -> np.ndarray:
    """Pre-render crisp perspective half-court background (wooden court + arena + backboard)."""
    h, w = cam.height, cam.width
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Rich evening stadium/gym backdrop gradient
    for y in range(h):
        alpha = y / max(h - 1, 1)
        b = int(34 + 14 * alpha)
        g = int(28 + 12 * alpha)
        r = int(22 + 12 * alpha)
        img[y, :] = (b, g, r)

    # Subtle arena overhead glow beams
    overlay = img.copy()
    cv2.ellipse(overlay, (w // 2, 70), (460, 140), 0, 0, 360, (68, 62, 54), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0.0, img)

    # Outer dark slate court apron (kept safely in front of both center & oblique cameras)
    _draw_court_polygon(
        img,
        cam,
        [(-1.2, -1.2), (16.2, -1.2), (16.2, 15.0), (-1.2, 15.0)],
        color=(56, 50, 42),
    )

    # Warm hardwood court floor with subtle alternating plank bands
    _draw_court_polygon(
        img,
        cam,
        [(0.0, 0.0), (15.0, 0.0), (15.0, 14.0), (0.0, 14.0)],
        color=(102, 154, 198),  # warm maple BGR
    )
    plank_overlay = img.copy()
    num_strips = 15
    for idx in range(num_strips):
        x0 = idx * (15.0 / num_strips)
        x1 = (idx + 1) * (15.0 / num_strips)
        col = (94, 146, 190) if idx % 2 == 0 else (112, 164, 208)
        _draw_court_polygon(plank_overlay, cam, [(x0, 0.0), (x1, 0.0), (x1, 14.0), (x0, 14.0)], col)
    cv2.addWeighted(plank_overlay, 0.55, img, 0.45, 0.0, img)

    # Painted key (deep athletic slate-blue)
    _draw_court_polygon(
        img,
        cam,
        [(5.05, 0.0), (9.95, 0.0), (9.95, 5.8), (5.05, 5.8)],
        color=(112, 68, 44),
    )

    # Crisp white court markings
    line_col = (242, 245, 248)
    _draw_court_polyline(img, cam, [(0.0, 0.0), (15.0, 0.0), (15.0, 14.0), (0.0, 14.0)], line_col, 3, closed=True)
    _draw_court_polyline(img, cam, [(5.05, 0.0), (9.95, 0.0), (9.95, 5.8), (5.05, 5.8)], line_col, 2, closed=True)

    # Free-throw circle (radius 1.8m centered at (7.5, 5.8))
    ft_pts = [
        (7.5 + 1.8 * math.cos(a), 5.8 + 1.8 * math.sin(a))
        for a in np.linspace(0.0, 2.0 * math.pi, 48)
    ]
    _draw_court_polyline(img, cam, ft_pts, line_col, 2, closed=True)

    # Restricted area arc (radius 1.25m around rim ground projection)
    ra_pts = [
        (7.5 + 1.25 * math.cos(a), 1.575 + 1.25 * math.sin(a))
        for a in np.linspace(0.0, math.pi, 24)
    ]
    _draw_court_polyline(img, cam, ra_pts, line_col, 2, closed=False)

    # FIBA 3-point arc (6.75m radius + corner straight lines at x=0.90 and x=14.10)
    corner_x_left = 0.90
    corner_x_right = 14.10
    dy_corner = math.sqrt(max(6.75**2 - (7.5 - corner_x_left) ** 2, 0.0))
    corner_y = 1.575 + dy_corner  # ~2.99m
    a_start = math.atan2(dy_corner, 7.5 - corner_x_left)  # right corner angle
    a_end = math.pi - a_start  # left corner angle
    three_pts = [(corner_x_right, 0.0), (corner_x_right, corner_y)]
    for a in np.linspace(a_start, a_end, 64):
        three_pts.append((7.5 + 6.75 * math.cos(a), 1.575 + 6.75 * math.sin(a)))
    three_pts.extend([(corner_x_left, corner_y), (corner_x_left, 0.0)])
    _draw_court_polyline(img, cam, three_pts, line_col, 3, closed=False)

    # Half-court center semi-circle (radius 1.8m at (7.5, 14.0))
    hc_pts = [
        (7.5 + 1.8 * math.cos(a), 14.0 - 1.8 * math.sin(a))
        for a in np.linspace(0.0, math.pi, 32)
    ]
    _draw_court_polyline(img, cam, hc_pts, line_col, 2, closed=False)

    # Hoop stanchion pole behind baseline
    p_base = cam.project_pt(7.5, -0.45, 0.0)
    p_top = cam.project_pt(7.5, -0.45, 3.65)
    p_arm = cam.project_pt(7.5, 1.15, 3.45)
    cv2.line(img, p_base, p_top, (48, 52, 62), 14, cv2.LINE_AA)
    cv2.line(img, p_base, p_top, (72, 78, 90), 8, cv2.LINE_AA)
    cv2.line(img, p_top, p_arm, (64, 70, 82), 9, cv2.LINE_AA)

    # Translucent glass backboard at Y=1.20, X in [6.60, 8.40], Z in [2.90, 3.95]
    bb_corners = np.array(
        [
            cam.project_pt(6.60, 1.20, 3.95),
            cam.project_pt(8.40, 1.20, 3.95),
            cam.project_pt(8.40, 1.20, 2.90),
            cam.project_pt(6.60, 1.20, 2.90),
        ],
        dtype=np.int32,
    )
    bb_overlay = img.copy()
    cv2.fillPoly(bb_overlay, [bb_corners], (235, 240, 245), cv2.LINE_AA)
    cv2.addWeighted(bb_overlay, 0.42, img, 0.58, 0.0, img)
    cv2.polylines(img, [bb_corners], True, (245, 248, 252), 3, cv2.LINE_AA)

    # Inner shooter's square on backboard
    sq_corners = np.array(
        [
            cam.project_pt(7.20, 1.20, 3.48),
            cam.project_pt(7.80, 1.20, 3.48),
            cam.project_pt(7.80, 1.20, 3.03),
            cam.project_pt(7.20, 1.20, 3.03),
        ],
        dtype=np.int32,
    )
    cv2.polylines(img, [sq_corners], True, (36, 98, 245), 2, cv2.LINE_AA)

    return img


def _draw_rim_and_net(img: np.ndarray, cam: SyntheticCourtCamera, swish: float = 0.0) -> None:
    """Draw the orange rim ring and dynamic white diamond net mesh."""
    rx, ry, rz = RIM_WORLD_XYZ
    # White net strands hanging from rim Z=3.05 down to Z=2.60
    num_strands = 8
    angles = np.linspace(0.0, 2.0 * math.pi, num_strands, endpoint=False)
    top_pts = []
    mid_pts = []
    bot_pts = []
    for a in angles:
        r_top = 0.23
        r_mid = 0.16 + 0.07 * swish
        r_bot = 0.12 + 0.09 * swish
        top_pts.append(cam.project_pt(rx + r_top * math.cos(a), ry + r_top * math.sin(a), rz))
        mid_pts.append(
            cam.project_pt(
                rx + r_mid * math.cos(a + 0.22),
                ry + r_mid * math.sin(a + 0.22),
                rz - 0.22 + 0.05 * swish,
            )
        )
        bot_pts.append(
            cam.project_pt(
                rx + r_bot * math.cos(a),
                ry + r_bot * math.sin(a),
                rz - 0.44 + 0.08 * swish,
            )
        )

    net_col = (232, 236, 242)
    for k in range(num_strands):
        nxt = (k + 1) % num_strands
        cv2.line(img, top_pts[k], mid_pts[k], net_col, 1, cv2.LINE_AA)
        cv2.line(img, top_pts[nxt], mid_pts[k], net_col, 1, cv2.LINE_AA)
        cv2.line(img, mid_pts[k], bot_pts[k], net_col, 1, cv2.LINE_AA)
        cv2.line(img, mid_pts[k], bot_pts[nxt], net_col, 1, cv2.LINE_AA)

    # Orange rim ring
    rim_ring = np.array(
        [
            cam.project_pt(rx + 0.24 * math.cos(a), ry + 0.24 * math.sin(a), rz)
            for a in np.linspace(0.0, 2.0 * math.pi, 24)
        ],
        dtype=np.int32,
    )
    cv2.polylines(img, [rim_ring], True, (24, 92, 255), 3, cv2.LINE_AA)


def _draw_player_and_get_bbox(
    img: np.ndarray,
    cam: SyntheticCourtCamera,
    spec: _PlayerSpec,
    xm: float,
    ym: float,
    speed_mps: float,
    t: float,
    has_ball: bool = False,
) -> list[float]:
    """Draw a clean perspective-scaled basketball player and return pixel bbox ``[x1,y1,x2,y2]``."""
    u_foot, v_foot, z_cam = cam.project(xm, ym, 0.0)
    u_head, v_head, _ = cam.project(xm, ym, spec.height_m)

    px_h = max(36.0, v_foot - v_head)
    px_w = px_h * 0.36
    cx = int(round(u_foot))
    fy = int(round(v_foot))
    hy = int(round(v_head))

    # Soft ground shadow
    sh_rx = max(8, int(round(px_w * 0.65)))
    sh_ry = max(4, int(round(px_w * 0.24)))
    shadow_layer = img.copy()
    cv2.ellipse(shadow_layer, (cx, fy + 2), (sh_rx, sh_ry), 0, 0, 360, (24, 28, 34), -1, cv2.LINE_AA)
    cv2.addWeighted(shadow_layer, 0.38, img, 0.62, 0.0, img)

    jersey_bgr = _hex_to_bgr(spec.info.color)
    shorts_bgr = (34, 38, 46)
    shoe_bgr = (242, 245, 248)
    skin_bgr = spec.skin_bgr

    stride = math.sin(t * 9.5) * min(1.0, speed_mps / 2.2) * (px_w * 0.22)

    # Legs & shoes
    hip_y = int(round(fy - px_h * 0.46))
    knee_y = int(round(fy - px_h * 0.22))
    leg_dx = int(round(px_w * 0.22))
    leg_thick = max(3, int(round(px_w * 0.17)))

    l_foot = (int(round(cx - leg_dx + stride)), fy)
    r_foot = (int(round(cx + leg_dx - stride)), fy)
    l_hip = (cx - leg_dx, hip_y)
    r_hip = (cx + leg_dx, hip_y)

    cv2.line(img, l_hip, (l_foot[0], knee_y), skin_bgr, leg_thick, cv2.LINE_AA)
    cv2.line(img, (l_foot[0], knee_y), l_foot, skin_bgr, max(2, leg_thick - 1), cv2.LINE_AA)
    cv2.line(img, r_hip, (r_foot[0], knee_y), skin_bgr, leg_thick, cv2.LINE_AA)
    cv2.line(img, (r_foot[0], knee_y), r_foot, skin_bgr, max(2, leg_thick - 1), cv2.LINE_AA)
    cv2.ellipse(img, l_foot, (max(4, leg_thick), max(2, leg_thick // 2)), 0, 0, 360, shoe_bgr, -1, cv2.LINE_AA)
    cv2.ellipse(img, r_foot, (max(4, leg_thick), max(2, leg_thick // 2)), 0, 0, 360, shoe_bgr, -1, cv2.LINE_AA)

    # Shorts
    shorts_top = int(round(fy - px_h * 0.52))
    shorts_bot = int(round(fy - px_h * 0.34))
    sw = int(round(px_w * 0.44))
    cv2.rectangle(img, (cx - sw, shorts_top), (cx + sw, shorts_bot), shorts_bgr, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - sw, shorts_top), (cx + sw, shorts_bot), (62, 68, 80), 1, cv2.LINE_AA)

    # Torso / Jersey
    sh_y = int(round(fy - px_h * 0.80))
    tw = int(round(px_w * 0.46))
    torso_pts = np.array(
        [
            [cx - tw, sh_y],
            [cx + tw, sh_y],
            [cx + int(tw * 0.88), shorts_top + 2],
            [cx - int(tw * 0.88), shorts_top + 2],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [torso_pts], jersey_bgr, cv2.LINE_AA)
    cv2.polylines(img, [torso_pts], True, (245, 248, 252), 1, cv2.LINE_AA)

    # Arms (raised slightly when handling ball)
    arm_thick = max(2, int(round(px_w * 0.15)))
    arm_drop = int(round(px_h * (0.20 if has_ball else 0.28)))
    l_hand = (cx - tw - int(px_w * 0.14), sh_y + arm_drop)
    r_hand = (cx + tw + int(px_w * 0.14), sh_y + arm_drop - (int(px_h * 0.08) if has_ball else 0))
    cv2.line(img, (cx - tw, sh_y + 3), l_hand, skin_bgr, arm_thick, cv2.LINE_AA)
    cv2.line(img, (cx + tw, sh_y + 3), r_hand, skin_bgr, arm_thick, cv2.LINE_AA)

    # Head & hair
    head_r = max(5, int(round(px_h * 0.095)))
    head_cy = hy + head_r
    cv2.circle(img, (cx, head_cy), head_r, skin_bgr, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, head_cy - max(1, head_r // 3)), (head_r, max(3, head_r // 2)), 0, 180, 360, (32, 34, 40), -1, cv2.LINE_AA)

    # Crisp jersey number
    font_scale = max(0.32, px_h / 245.0)
    (tw_txt, th_txt), _ = cv2.getTextSize(spec.jersey_num, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.putText(
        img,
        spec.jersey_num,
        (cx - tw_txt // 2, sh_y + int((shorts_top - sh_y + th_txt) * 0.55)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (250, 250, 252),
        max(1, int(round(font_scale * 2.2))),
        cv2.LINE_AA,
    )

    x1 = max(0.0, cx - px_w * 0.65)
    y1 = max(0.0, float(hy))
    x2 = min(float(cam.width - 1), cx + px_w * 0.65)
    y2 = min(float(cam.height - 1), float(fy))
    return [x1, y1, x2, y2]


def _draw_basketball_and_get_bbox(
    img: np.ndarray,
    cam: SyntheticCourtCamera,
    ball: _BallSample,
) -> list[float]:
    """Draw ground shadow + perspective-scaled orange basketball with seams; return pixel bbox."""
    # Ground shadow at Z=0
    su, sv, sz = cam.project(ball.x_m, ball.y_m, 0.0)
    sh_r = max(4, int(round(cam.f * 0.14 / sz * max(0.45, 1.0 - ball.z_m * 0.10))))
    shadow_layer = img.copy()
    cv2.ellipse(shadow_layer, (int(round(su)), int(round(sv))), (sh_r, max(2, sh_r // 2)), 0, 0, 360, (20, 24, 30), -1, cv2.LINE_AA)
    cv2.addWeighted(shadow_layer, 0.36, img, 0.64, 0.0, img)

    # Basketball at (x_m, y_m, z_m)
    bu, bv, bz = cam.project(ball.x_m, ball.y_m, ball.z_m)
    rad = max(7, min(18, int(round(cam.f * 0.145 / bz))))
    bcx, bcy = int(round(bu)), int(round(bv))

    cv2.circle(img, (bcx, bcy), rad, (22, 108, 242), -1, cv2.LINE_AA)
    cv2.circle(img, (bcx - rad // 3, bcy - rad // 3), max(2, rad // 3), (62, 154, 255), -1, cv2.LINE_AA)
    # Basketball dark seams
    cv2.circle(img, (bcx, bcy), rad, (26, 36, 56), 1, cv2.LINE_AA)
    cv2.line(img, (bcx - rad, bcy), (bcx + rad, bcy), (28, 38, 56), 1, cv2.LINE_AA)
    cv2.line(img, (bcx, bcy - rad), (bcx, bcy + rad), (28, 38, 56), 1, cv2.LINE_AA)

    x1 = max(0.0, bu - rad)
    y1 = max(0.0, bv - rad)
    x2 = min(float(cam.width - 1), bu + rad)
    y2 = min(float(cam.height - 1), bv + rad)
    return [x1, y1, x2, y2]


def _save_player_avatars(specs: list[_PlayerSpec], avatars_dir: Path) -> None:
    """Create crisp circular jersey-badge PNG avatars for each demo player."""
    avatars_dir.mkdir(parents=True, exist_ok=True)
    for sp in specs:
        canvas = np.full((96, 96, 3), (24, 28, 36), dtype=np.uint8)
        bgr = _hex_to_bgr(sp.info.color)
        cv2.circle(canvas, (48, 48), 42, bgr, -1, cv2.LINE_AA)
        cv2.circle(canvas, (48, 48), 42, (240, 244, 248), 3, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(sp.jersey_num, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        cv2.putText(
            canvas,
            sp.jersey_num,
            (48 - tw // 2, 48 + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(avatars_dir / f"{sp.info.id}.png"), canvas)


# ---------------------------------------------------------------------------
# 4. Public Entry Point
# ---------------------------------------------------------------------------


def _generate_dataset(
    output_dir: str,
    scoring_rule: str = "1_2_pickup",
    camera_angle: str = "center",
    video_filename: str = "demo_halfcourt.mp4",
) -> tuple[str, AnalysisResult]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / video_filename
    telemetry_path = out_dir / "demo_telemetry.json"
    avatars_dir = out_dir / "avatars"

    cam = SyntheticCourtCamera(VIDEO_WIDTH, VIDEO_HEIGHT, camera_angle=camera_angle)
    calibration = cam.build_calibration()
    specs, games = _build_players_and_games(avatars_dir)
    _save_player_avatars(specs, avatars_dir)
    players = [sp.info for sp in specs]
    events = _build_scripted_events(specs, scoring_rule=scoring_rule)
    game_stats, total_stats = aggregate_stats(games, players, events)

    static_bg = _render_static_court_bg(cam)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {video_path}")

    total_frames = int(round(DURATION_SEC * VIDEO_FPS))
    telemetry_stride = max(1, int(round(VIDEO_FPS / TELEMETRY_HZ)))  # 2 -> 15 Hz
    telemetry_frames: list[TelemetryFrame] = []
    rim_z_cam = cam.project(*RIM_WORLD_XYZ)[2]

    try:
        for frame_idx in range(total_frames):
            t = frame_idx / VIDEO_FPS
            game_id = "game_1" if t < 12.0 else "game_2"

            frame = static_bg.copy()
            active = _active_players_at(specs, t)
            ball = _eval_ball_at(specs, t)

            # Depth-sort players by descending camera depth (farthest drawn first)
            sorted_active = sorted(
                active.items(),
                key=lambda kv: -cam.project(kv[1][0], kv[1][1], 0.0)[2],
            )
            player_bboxes_px: dict[str, list[float]] = {}

            # Draw rim & net in proper depth order relative to players
            rim_drawn = False
            for pid, (xm, ym, spd, sp) in sorted_active:
                p_z_cam = cam.project(xm, ym, 0.0)[2]
                if (not rim_drawn) and p_z_cam < rim_z_cam - 0.35:
                    _draw_rim_and_net(frame, cam, swish=ball.swish_intensity)
                    rim_drawn = True
                pbox = _draw_player_and_get_bbox(
                    frame,
                    cam,
                    sp,
                    xm,
                    ym,
                    spd,
                    t,
                    has_ball=(ball.owner == pid),
                )
                player_bboxes_px[pid] = pbox

            if not rim_drawn:
                _draw_rim_and_net(frame, cam, swish=ball.swish_intensity)

            # Draw basketball (and redraw front rim arc on swish so ball passes "through" rim cleanly)
            ball_bbox_px = _draw_basketball_and_get_bbox(frame, cam, ball)
            if ball.state == "RIM":
                _draw_rim_and_net(frame, cam, swish=ball.swish_intensity)

            writer.write(frame)

            # Record exact 15Hz TelemetryFrame
            if frame_idx % telemetry_stride == 0:
                frame_players: list[FramePlayerState] = []
                for pid, (xm, ym, _, _) in sorted(active.items()):
                    bx1, by1, bx2, by2 = player_bboxes_px[pid]
                    frame_players.append(
                        FramePlayerState(
                            id=pid,
                            x=round(max(0.0, min(1.0, xm / COURT_W_M)), 5),
                            y=round(max(0.0, min(1.0, ym / COURT_H_M)), 5),
                            bbox=[
                                round(bx1 / VIDEO_WIDTH, 5),
                                round(by1 / VIDEO_HEIGHT, 5),
                                round(bx2 / VIDEO_WIDTH, 5),
                                round(by2 / VIDEO_HEIGHT, 5),
                            ],
                        )
                    )

                ball_state = FrameBallState(
                    x=round(max(0.0, min(1.0, ball.x_norm)), 5),
                    y=round(max(0.0, min(1.0, ball.y_norm)), 5),
                    h=round(max(0.0, min(1.0, ball.h_norm)), 4),
                    state=ball.state,
                    owner=ball.owner,
                    bbox=[
                        round(ball_bbox_px[0] / VIDEO_WIDTH, 5),
                        round(ball_bbox_px[1] / VIDEO_HEIGHT, 5),
                        round(ball_bbox_px[2] / VIDEO_WIDTH, 5),
                        round(ball_bbox_px[3] / VIDEO_HEIGHT, 5),
                    ],
                )

                telemetry_frames.append(
                    TelemetryFrame(
                        t=round(t, 4),
                        game_id=game_id,
                        ball=ball_state,
                        players=frame_players,
                    )
                )
    finally:
        writer.release()

    meta = ProjectMeta(
        video_path=str(video_path),
        fps=VIDEO_FPS,
        telemetry_hz=TELEMETRY_HZ,
        duration_sec=DURATION_SEC,
        scoring_rule=scoring_rule,
        court_size_m=[COURT_W_M, COURT_H_M],
    )
    result = AnalysisResult(
        version="1.0",
        meta=meta,
        calibration=calibration,
        players=players,
        games=games,
        events=events,
        frames=telemetry_frames,
        game_stats=game_stats,
        total_stats=total_stats,
    )
    result.to_json(telemetry_path)
    return (str(video_path), result)


def generate_demo_dataset(
    output_dir: str,
    scoring_rule: str = "1_2_pickup",
) -> tuple[str, AnalysisResult]:
    """Generate a 24s 1280x720 30fps center-view half-court MP4 and matching telemetry JSON.

    Returns ``(video_path_str, AnalysisResult)``.
    """
    return _generate_dataset(
        output_dir=output_dir,
        scoring_rule=scoring_rule,
        camera_angle="center",
        video_filename="demo_halfcourt.mp4",
    )


def generate_oblique_demo_dataset(
    output_dir: str,
    camera_angle: str = "left",
    scoring_rule: str = "1_2_pickup",
) -> tuple[str, AnalysisResult]:
    """Generate a 24s 1280x720 30fps oblique-angle (~45° left or right) half-court MP4 and telemetry JSON.

    Calibrated exclusively from ``>= 4`` visible interior/sideline landmarks (even when a far
    baseline corner is cropped out of frame), with 2 games, player substitution, and full events.
    """
    angle = str(camera_angle).lower().strip()
    if angle not in ("left", "right"):
        raise ValueError(f"camera_angle must be 'left' or 'right', got {camera_angle!r}")
    return _generate_dataset(
        output_dir=output_dir,
        scoring_rule=scoring_rule,
        camera_angle=angle,
        video_filename=f"demo_oblique_{angle}.mp4",
    )


__all__ = [
    "SyntheticCourtCamera",
    "generate_demo_dataset",
    "generate_oblique_demo_dataset",
]
