"""Basketball 2D court mapping, smoothing, event state machine, and stats aggregation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .schema import (
    AnalysisResult,
    CourtCalibration,
    FrameBallState,
    FramePlayerState,
    GameEvent,
    GameSegment,
    PlayerInfo,
    PlayerStats,
    ProjectMeta,
    TelemetryFrame,
)

# Standard FIBA half-court dimensions (meters)
DEFAULT_COURT_SIZE_M: tuple[float, float] = (15.0, 14.0)
FIBA_THREE_PT_RADIUS_M: float = 6.75
FIBA_CORNER_THREE_X_DIST_M: float = 6.60
FIBA_CORNER_THREE_MAX_Y_M: float = 2.99


# ---------------------------------------------------------------------------
# 1. One-Euro Smoothing Filters
# ---------------------------------------------------------------------------


class OneEuroFilter:
    """1-Euro low-pass filter (Casiez et al. 2012) for smooth, low-lag tracking."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        cutoff = max(cutoff, 1e-6)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        """Reset filter internal state."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, t: float) -> float:
        """Filter a scalar measurement at timestamp ``t`` (seconds)."""
        x = float(value)
        t_val = float(t)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t_val
            return x

        dt = t_val - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t_val
        return x_hat

    def __call__(self, value: float, t: float) -> float:
        return self.filter(value, t)


class OneEuroFilter2D:
    """2D wrapper around two independent OneEuroFilter instances."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.08,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        return (self._fx.filter(x, t), self._fy.filter(y, t))

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        return self.filter(x, y, t)


# ---------------------------------------------------------------------------
# 2. 2D Court Projection, Scoring Distance, & Anti-Drift Airborne Ball Mapping
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def project_px_to_court_m(
    homography: Sequence[Sequence[float]] | np.ndarray,
    x_px: float,
    y_px: float,
) -> tuple[float, float]:
    """Project an image pixel point ``(x_px, y_px)`` onto court meters ``(X_m, Y_m)``."""
    h_mat = np.asarray(homography, dtype=np.float64)
    if h_mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography matrix, got shape {h_mat.shape}")
    vec = np.array([float(x_px), float(y_px), 1.0], dtype=np.float64)
    mapped = h_mat @ vec
    denom = float(mapped[2])
    if abs(denom) < 1e-9:
        denom = 1e-9 if denom >= 0 else -1e-9
    return (float(mapped[0] / denom), float(mapped[1] / denom))


def project_px_to_norm(
    homography: Sequence[Sequence[float]] | np.ndarray,
    x_px: float,
    y_px: float,
    court_size_m: Sequence[float] = DEFAULT_COURT_SIZE_M,
    clamp: bool = True,
) -> tuple[float, float]:
    """Project image pixels into normalized ``[0, 1] x [0, 1]`` half-court space."""
    x_m, y_m = project_px_to_court_m(homography, x_px, y_px)
    w_m = max(float(court_size_m[0]), 1e-6)
    h_m = max(float(court_size_m[1]), 1e-6)
    nx = x_m / w_m
    ny = y_m / h_m
    if clamp:
        nx = _clamp(nx, 0.0, 1.0)
        ny = _clamp(ny, 0.0, 1.0)
    return (nx, ny)


def court_norm_to_meters(
    xy_norm: Sequence[float],
    court_size_m: Sequence[float] = DEFAULT_COURT_SIZE_M,
) -> tuple[float, float]:
    """Convert normalized ``[0, 1]`` court coordinates to meters."""
    return (float(xy_norm[0]) * float(court_size_m[0]), float(xy_norm[1]) * float(court_size_m[1]))


def distance_to_rim_m(
    xy_norm: Sequence[float],
    rim_court_xy: Sequence[float],
    court_size_m: Sequence[float] = DEFAULT_COURT_SIZE_M,
) -> float:
    """Euclidean distance in meters between a normalized court point and the rim."""
    px, py = court_norm_to_meters(xy_norm, court_size_m)
    rx, ry = court_norm_to_meters(rim_court_xy, court_size_m)
    return math.hypot(px - rx, py - ry)


def is_three_pointer(
    shot_xy_norm: Sequence[float],
    rim_court_xy: Sequence[float],
    court_size_m: Sequence[float] = DEFAULT_COURT_SIZE_M,
    three_pt_radius_m: float = FIBA_THREE_PT_RADIUS_M,
) -> bool:
    """Return True if shot location is on/behind the FIBA 3-point arc (6.75m / 6.60m corner)."""
    x_m, y_m = court_norm_to_meters(shot_xy_norm, court_size_m)
    rx_m, ry_m = court_norm_to_meters(rim_court_xy, court_size_m)
    dist_m = math.hypot(x_m - rx_m, y_m - ry_m)
    if dist_m >= three_pt_radius_m:
        return True
    # FIBA corner three straight line (6.60m from hoop center, y <= 2.99m)
    if y_m <= FIBA_CORNER_THREE_MAX_Y_M and abs(x_m - rx_m) >= FIBA_CORNER_THREE_X_DIST_M:
        return True
    return False


def score_points_for_shot(
    shot_xy_norm: Sequence[float],
    rim_court_xy: Sequence[float],
    scoring_rule: str = "2_3_fiba",
    court_size_m: Sequence[float] = DEFAULT_COURT_SIZE_M,
) -> tuple[int, bool]:
    """Return ``(points, is_beyond_arc)`` for ``2_3_fiba`` (default) or ``1_2_pickup``."""
    outside = is_three_pointer(shot_xy_norm, rim_court_xy, court_size_m=court_size_m)
    rule = str(scoring_rule).lower().strip()
    if rule in ("1_2_pickup", "pickup", "1_2"):
        return (2 if outside else 1, outside)
    # Default: 2_3_fiba (3 pts outside arc, 2 pts inside)
    return (3 if outside else 2, outside)


def project_ball_possession(
    owner_xy: Sequence[float],
    rim_xy: Sequence[float],
    t: float,
    dribble_freq_hz: float = 1.8,
) -> tuple[float, float, float]:
    """Anchor ball slightly in front of possessor toward the rim with low h in [0.05, 0.25]."""
    ox, oy = float(owner_xy[0]), float(owner_xy[1])
    rx, ry = float(rim_xy[0]), float(rim_xy[1])
    dx, dy = rx - ox, ry - oy
    norm = math.hypot(dx, dy)
    offset = 0.022
    if norm > 1e-6:
        bx = ox + (dx / norm) * offset
        by = oy + (dy / norm) * offset
    else:
        bx = ox
        by = oy + offset
    # Smooth dribble oscillation within [0.05, 0.25]
    h = 0.05 + 0.20 * abs(math.sin(math.pi * dribble_freq_hz * float(t)))
    return (_clamp(bx, 0.01, 0.99), _clamp(by, 0.01, 0.99), _clamp(h, 0.05, 0.25))


def interpolate_ball_pass(
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    progress: float,
    peak_h: float = 0.45,
) -> tuple[float, float, float]:
    """Linearly interpolate 2D pass trajectory with parabolic height ``h``."""
    u = _clamp(progress, 0.0, 1.0)
    x = float(start_xy[0]) + (float(end_xy[0]) - float(start_xy[0])) * u
    y = float(start_xy[1]) + (float(end_xy[1]) - float(start_xy[1])) * u
    base_h = 0.18
    h = base_h + 4.0 * u * (1.0 - u) * max(0.0, float(peak_h) - base_h)
    return (_clamp(x, 0.01, 0.99), _clamp(y, 0.01, 0.99), _clamp(h, 0.0, 1.0))


def interpolate_ball_shot(
    start_xy: Sequence[float],
    rim_xy: Sequence[float],
    progress: float,
    peak_h: float = 1.0,
) -> tuple[float, float, float]:
    """Linearly interpolate 2D shot from shooter to rim with high parabolic arc (anti-drift)."""
    u = _clamp(progress, 0.0, 1.0)
    x = float(start_xy[0]) + (float(rim_xy[0]) - float(start_xy[0])) * u
    y = float(start_xy[1]) + (float(rim_xy[1]) - float(start_xy[1])) * u
    # Start near shooter release (~0.28), crest at peak_h (up to 1.0), arrive at rim height (~0.48)
    linear_h = 0.28 + 0.20 * u
    arc_lift = 4.0 * u * (1.0 - u) * max(0.0, float(peak_h) - 0.38)
    h = linear_h + arc_lift
    return (_clamp(x, 0.01, 0.99), _clamp(y, 0.01, 0.99), _clamp(h, 0.0, 1.0))


def project_ball_loose(
    raw_xy: Optional[Sequence[float]],
    last_valid_xy: Sequence[float],
    rim_xy: Sequence[float],
    near_rim: bool = False,
    smooth_alpha: float = 0.35,
) -> tuple[float, float, float]:
    """Ground-clamped smooth fallback for LOOSE / RIM ball states."""
    lx, ly = _clamp(last_valid_xy[0], 0.02, 0.98), _clamp(last_valid_xy[1], 0.02, 0.98)
    rx, ry = _clamp(rim_xy[0], 0.02, 0.98), _clamp(rim_xy[1], 0.02, 0.98)
    if near_rim:
        tx = 0.65 * rx + 0.35 * lx
        ty = 0.65 * ry + 0.35 * ly
        return (_clamp(tx, 0.02, 0.98), _clamp(ty, 0.02, 0.98), 0.42)
    if raw_xy is None:
        return (lx, ly, 0.16)
    cand_x = _clamp(raw_xy[0], 0.02, 0.98)
    cand_y = _clamp(raw_xy[1], 0.02, 0.98)
    a = _clamp(smooth_alpha, 0.05, 1.0)
    x = a * cand_x + (1.0 - a) * lx
    y = a * cand_y + (1.0 - a) * ly
    return (_clamp(x, 0.02, 0.98), _clamp(y, 0.02, 0.98), 0.18)


# ---------------------------------------------------------------------------
# 3. Stats Aggregation Helpers
# ---------------------------------------------------------------------------


def aggregate_stats(
    games: Sequence[GameSegment],
    players: Sequence[PlayerInfo],
    events: Sequence[GameEvent],
) -> tuple[dict[str, dict[str, PlayerStats]], dict[str, PlayerStats]]:
    """Aggregate per-game ``game_stats`` and whole-video cumulative ``total_stats``."""
    total_stats: dict[str, PlayerStats] = {
        p.id: PlayerStats(player_id=p.id, points=0, rebounds=0, assists=0)
        for p in players
    }
    game_stats: dict[str, dict[str, PlayerStats]] = {}
    for g in games:
        game_stats[g.game_id] = {
            pid: PlayerStats(player_id=pid, points=0, rebounds=0, assists=0)
            for pid in g.roster
        }

    for ev in events:
        pid = ev.player_id
        gid = ev.game_id
        if pid not in total_stats:
            total_stats[pid] = PlayerStats(player_id=pid, points=0, rebounds=0, assists=0)
        if gid not in game_stats:
            game_stats[gid] = {}
        if pid not in game_stats[gid]:
            game_stats[gid][pid] = PlayerStats(player_id=pid, points=0, rebounds=0, assists=0)

        ev_type = ev.type.upper()
        if ev_type == "SCORE":
            pts = int(ev.points)
            total_stats[pid].points += pts
            game_stats[gid][pid].points += pts
        elif ev_type == "REBOUND":
            total_stats[pid].rebounds += 1
            game_stats[gid][pid].rebounds += 1
        elif ev_type == "ASSIST":
            total_stats[pid].assists += 1
            game_stats[gid][pid].assists += 1

    return game_stats, total_stats


def _resolve_game_id_at(games: Sequence[GameSegment], t: float) -> str:
    if not games:
        return "game_1"
    for idx, g in enumerate(games):
        is_last = idx == len(games) - 1
        if (g.start_sec <= t < g.end_sec) or (is_last and g.start_sec <= t <= g.end_sec):
            return g.game_id
    if t < games[0].start_sec:
        return games[0].game_id
    return games[-1].game_id


def compute_live_stats_at(
    events: Sequence[GameEvent],
    games: Sequence[GameSegment],
    players: Sequence[PlayerInfo],
    t: float,
    current_game_id: Optional[str] = None,
) -> tuple[dict[str, PlayerStats], dict[str, PlayerStats]]:
    """Compute ``(current_game_stats, total_stats)`` considering events with ``ev.t <= t``."""
    gid = current_game_id if current_game_id is not None else _resolve_game_id_at(games, t)
    filtered = [ev for ev in events if ev.t <= t + 1e-6]
    per_game, totals = aggregate_stats(games, players, filtered)
    return per_game.get(gid, {}), totals


# ---------------------------------------------------------------------------
# 4. Basketball Event State Machine & Analytics Engine
# ---------------------------------------------------------------------------


@dataclass
class AnalyticsConfig:
    """Tunable thresholds for the basketball state machine and 2D smoothing."""

    telemetry_hz: float = 15.0
    possession_bbox_pad_x: float = 0.45
    possession_bbox_pad_y: float = 0.20
    possession_max_dist_ratio: float = 0.95
    possession_height_norm_max: float = 0.65
    possession_court_dist_weight: float = 0.28
    possession_oblique_court_weight: float = 0.35
    possession_court_scale_m: float = 2.2
    possession_hold_sec: float = 0.18
    possession_grace_sec: float = 0.25
    possession_occluded_hold_sec: float = 2.5
    rebound_hold_sec: float = 0.35
    assist_max_window_sec: float = 4.0
    assist_max_scorer_hold_sec: float = 3.0
    shot_min_upward_vel_px_s: float = 90.0
    shot_lookahead_sec: float = 2.6
    pass_lookahead_sec: float = 2.4
    rim_zone_pad_x_ratio: float = 1.6
    rim_zone_pad_y_ratio: float = 1.8
    rim_score_x_margin_ratio: float = 0.35
    net_flow_boost_threshold: float = 0.35
    oblique_vy_decel_ratio: float = 0.84
    oblique_vx_deflect_px_s: float = 35.0
    rim_resolve_window_sec: float = 1.2
    rim_core_x_margin_ratio: float = 0.5
    rim_core_above_ratio: float = 0.6
    ball_gate_base_px: float = 45.0
    ball_gate_speed_px_s: float = 900.0
    ball_switch_consistent: int = 3
    ball_switch_min_move_px: float = 6.0
    ball_reset_sec: float = 0.45
    person_carry_sec: float = 0.15
    catch_hold_sec: float = 0.13
    catch_attach_window_sec: float = 0.1
    catch_attach_tol_ratio: float = 0.24
    ball_unseen_timeout_sec: float = 1.2
    same_owner_bridge_max_sec: float = 3.0
    diff_owner_bridge_max_sec: float = 2.2
    loose_bridge_max_sec: float = 1.6
    ball_max_speed_norm_s: float = 1.35
    ball_max_step_norm: float = 0.055
    player_outlier_jump_norm: float = 0.14
    player_outlier_max_speed_norm_s: float = 1.4
    player_outlier_sustain_frames: int = 4
    player_occlusion_bridge_sec: float = 2.5
    player_interior_edge_hold_sec: float = 0.6
    player_interior_tail_hold_sec: float = 0.8
    enable_foot_stabilization: bool = True
    foot_ref_tau_sec: float = 0.18
    foot_jump_max_sec: float = 1.0
    foot_leg_occ_max_sec: float = 2.0
    enable_backward_possession_window: bool = True
    max_possession_window_sec: float = 24.0
    min_rim_anchor_gap_sec: float = 1.5
    quick_finish_min_touch_sec: float = 0.05
    pass_flight_max_sec: float = 2.4
    assist_scorer_hold_max_sec: float = 3.5
    rebound_forward_window_sec: float = 4.0
    min_ball_to_player_h_ratio: float = 0.072
    post_made_miss_suppress_sec: float = 2.8
    swish_occlusion_min_flow: float = 1.35
    swish_occlusion_min_frames: int = 4
    swish_occlusion_lookahead_sec: float = 0.60
    net_exit_min_conf: float = 0.55
    net_exit_peak_conf: float = 0.70
    net_exit_min_follow_frames: int = 4
    net_exit_max_dur_sec: float = 0.45
    net_exit_min_dy_px: float = 55.0
    net_exit_min_vertical_ratio: float = 2.2
    net_exit_min_flow: float = 0.45
    rebound_window_sec: float = 4.5
    score_cooldown_sec: float = 1.5
    filter_min_cutoff: float = 1.2
    filter_beta: float = 0.08
    filter_d_cutoff: float = 1.0


def compute_scale_adaptive_proximity(
    ball_center_px: Sequence[float],
    player_bbox_px: Sequence[float],
    ball_court_xy: Optional[Sequence[float]] = None,
    player_court_xy: Optional[Sequence[float]] = None,
    court_size_m: Sequence[float] = DEFAULT_COURT_SIZE_M,
    court_weight: float = 0.28,
    court_scale_m: float = 2.2,
) -> float:
    """Scale-adaptive ball-to-player proximity fusing height-normalized pixel distance
    ``dist_px / max(player_bbox_h, 1e-4)`` with 2D metric ground distance.

    Lower values indicate tighter proximity; handles strong oblique perspective
    foreshortening where near-side players appear much taller than far-side players.
    """
    x1, y1, x2, y2 = [float(v) for v in player_bbox_px[:4]]
    ph = max(y2 - y1, 1e-4)
    torso_x = 0.5 * (x1 + x2)
    torso_y = y1 + 0.42 * ph
    dist_px = math.hypot(float(ball_center_px[0]) - torso_x, float(ball_center_px[1]) - torso_y)
    img_norm = dist_px / ph

    if ball_court_xy is not None and player_court_xy is not None:
        dx_m = (float(ball_court_xy[0]) - float(player_court_xy[0])) * float(court_size_m[0])
        dy_m = (float(ball_court_xy[1]) - float(player_court_xy[1])) * float(court_size_m[1])
        dist_m = math.hypot(dx_m, dy_m)
        court_norm = min(dist_m / max(float(court_scale_m), 1e-4), 1.8)
        w = _clamp(court_weight, 0.0, 0.8)
        return (1.0 - w) * img_norm + w * court_norm
    return img_norm


def compute_rim_crossing_kinematics(
    points_xyt: Sequence[tuple[float, float, float]],
    cross_idx: int,
) -> dict[str, float]:
    """Compute pre- and post-crossing ball velocities ``(vx, vy)`` around ``cross_idx``.

    ``points_xyt`` is a chronologically ordered sequence of ``(x_px, y_px, t_sec)`` where
    ``points_xyt[cross_idx]`` is the first point at or below the rim plane and
    ``points_xyt[cross_idx - 1]`` is immediately above the rim plane.
    """
    n = len(points_xyt)
    if n < 2 or cross_idx <= 0 or cross_idx >= n:
        return {
            "vx_before": 0.0,
            "vy_before": 0.0,
            "vx_after": 0.0,
            "vy_after": 0.0,
            "vy_ratio": 1.0,
            "vx_delta": 0.0,
            "has_post": 0.0,
        }

    # Pre-crossing velocity: prefer step ending at cross_idx - 1 (approach to rim),
    # falling back to the crossing step itself when no earlier point exists.
    if cross_idx >= 2:
        x_a, y_a, t_a = points_xyt[cross_idx - 2]
        x_b, y_b, t_b = points_xyt[cross_idx - 1]
    else:
        x_a, y_a, t_a = points_xyt[cross_idx - 1]
        x_b, y_b, t_b = points_xyt[cross_idx]
    dt_pre = max(t_b - t_a, 1e-4)
    vx_before = (x_b - x_a) / dt_pre
    vy_before = (y_b - y_a) / dt_pre

    # Also measure crossing-step velocity in case the rim deceleration happens across the plane
    x_p, y_p, t_p = points_xyt[cross_idx - 1]
    x_c, y_c, t_c = points_xyt[cross_idx]
    dt_cross = max(t_c - t_p, 1e-4)
    vx_cross = (x_c - x_p) / dt_cross
    vy_cross = (y_c - y_p) / dt_cross

    # If the approach step was still ascending/cresting (vy_before <= 15), use crossing step as pre
    if vy_before <= 15.0 and vy_cross > 15.0:
        vx_before = vx_cross
        vy_before = vy_cross

    # Post-crossing velocity: look 1-2 steps after cross_idx to capture net drag/funneling
    post_vxs: list[float] = []
    post_vys: list[float] = []
    for j in range(cross_idx, min(n - 1, cross_idx + 2)):
        xj0, yj0, tj0 = points_xyt[j]
        xj1, yj1, tj1 = points_xyt[j + 1]
        dt_j = tj1 - tj0
        if 1e-4 < dt_j <= 0.4:
            post_vxs.append((xj1 - xj0) / dt_j)
            post_vys.append((yj1 - yj0) / dt_j)

    if post_vys:
        # Use the slowest downward step (strongest net-drag signature) for vy_after
        min_idx = int(np.argmin(post_vys))
        vy_after = float(post_vys[min_idx])
        vx_after = float(post_vxs[min_idx])
        has_post = 1.0
    else:
        vx_after = vx_cross
        vy_after = vy_cross
        has_post = 0.0

    vy_ratio = vy_after / max(vy_before, 1e-4) if vy_before > 10.0 else 1.0
    vx_delta = abs(vx_after - vx_before)
    return {
        "vx_before": float(vx_before),
        "vy_before": float(vy_before),
        "vx_after": float(vx_after),
        "vy_after": float(vy_after),
        "vy_ratio": float(vy_ratio),
        "vx_delta": float(vx_delta),
        "has_post": float(has_post),
    }


@dataclass
class _FrameSample:
    frame_idx: int
    t: float
    game_id: str
    players_px: dict[str, list[float]]  # player_id -> pixel bbox [x1,y1,x2,y2]
    players_norm: dict[str, FramePlayerState]
    ball_px: Optional[list[float]]  # pixel bbox [x1,y1,x2,y2]
    ball_center_px: Optional[tuple[float, float]]
    net_flow: float = 0.0
    rim_bbox: list[float] = field(default_factory=list)
    ball_conf: float = 1.0
    ball_interpolated: bool = False
    is_scene_cut: bool = False


@dataclass
class _CompletedPass:
    passer_id: str
    receiver_id: str
    pass_release_t: float
    catch_t: float
    game_id: str


@dataclass
class _BallSegmentPlan:
    kind: str  # "PASS" | "SHOT"
    start_idx: int
    end_idx: int
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]


@dataclass
class _RimAnchor:
    """Detected rim interaction episode used as anchor for backward possession attribution."""

    i_enter: int
    i_exit: int
    i_score: Optional[int]
    outcome: str  # "MADE" | "MISSED"
    confidence: float


def _ensure_pixel_bbox(bbox: Sequence[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    if width > 10 and height > 10 and max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05:
        return [x1 * width, y1 * height, x2 * width, y2 * height]
    return [x1, y1, x2, y2]


def _norm_bbox(bbox_px: Sequence[float], width: int, height: int) -> list[float]:
    w = max(float(width), 1.0)
    h = max(float(height), 1.0)
    return [
        _clamp(float(bbox_px[0]) / w, 0.0, 1.0),
        _clamp(float(bbox_px[1]) / h, 0.0, 1.0),
        _clamp(float(bbox_px[2]) / w, 0.0, 1.0),
        _clamp(float(bbox_px[3]) / h, 0.0, 1.0),
    ]


def _bbox_center(bbox: Sequence[float]) -> tuple[float, float]:
    return (0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3])))


class BasketballAnalyticsEngine:
    """Converts raw video tracks + court calibration into 2D telemetry, events, and stats."""

    def __init__(
        self,
        calibration: CourtCalibration,
        scoring_rule: str = "2_3_fiba",
        court_size_m: Sequence[float] = DEFAULT_COURT_SIZE_M,
        config: Optional[AnalyticsConfig] = None,
    ) -> None:
        self.calibration = calibration
        self.scoring_rule = str(scoring_rule)
        self.court_size_m = (float(court_size_m[0]), float(court_size_m[1]))
        self.config = config or AnalyticsConfig()

        self._img_w = int(calibration.image_width)
        self._img_h = int(calibration.image_height)
        self._rim_bbox = _ensure_pixel_bbox(calibration.rim_bbox, self._img_w, self._img_h)
        self._bb_bbox = _ensure_pixel_bbox(calibration.backboard_bbox, self._img_w, self._img_h)
        self._rim_xy = (float(calibration.rim_court_xy[0]), float(calibration.rim_court_xy[1]))
        self._camera_angle = str(getattr(calibration, "camera_angle", "center")).lower().strip()
        self._is_oblique = self._camera_angle in ("left", "right")

    # -- Geometry helpers --------------------------------------------------

    def _resolve_rim_bbox(self, rim_bbox: Optional[Sequence[float]] = None) -> list[float]:
        if rim_bbox is not None and len(rim_bbox) >= 4:
            return [float(v) for v in rim_bbox[:4]]
        return self._rim_bbox

    def _shifted_backboard_bbox(self, rim_bbox: Sequence[float]) -> list[float]:
        dx = float(rim_bbox[0]) - self._rim_bbox[0]
        dy = float(rim_bbox[1]) - self._rim_bbox[1]
        return [
            self._bb_bbox[0] + dx,
            self._bb_bbox[1] + dy,
            self._bb_bbox[2] + dx,
            self._bb_bbox[3] + dy,
        ]

    def _in_rim_core(
        self,
        pt: Optional[tuple[float, float]],
        rim_bbox: Optional[Sequence[float]] = None,
    ) -> bool:
        """Tight zone at / just above the rim used to confirm a ball actually reached the hoop.

        Unlike the wide ``_in_rim_or_backboard_zone`` this excludes the paint area below the
        rim, so passes and players holding the ball under the basket (common with low
        tripod cameras where torsos overlap the rim in image space) are not mistaken for shots.
        """
        if pt is None:
            return False
        bx, by = pt
        rx1, ry1, rx2, ry2 = self._resolve_rim_bbox(rim_bbox)
        rw = max(rx2 - rx1, 16.0)
        rh = max(ry2 - ry1, 10.0)
        mx = max(self.config.rim_core_x_margin_ratio * rw, 14.0)
        top = ry1 - max(self.config.rim_core_above_ratio * rh, 8.0)
        return (rx1 - mx) <= bx <= (rx2 + mx) and top <= by <= ry2

    def _in_tight_rim_hit_zone(
        self,
        pt: Optional[tuple[float, float]],
        rim_bbox: Optional[Sequence[float]] = None,
    ) -> bool:
        """Tight rim contact zone (proportional to rim width, no fixed pixel floor) used to
        confirm genuine MISSED rim hits and detect rim bounces between passes/putbacks,
        while rejecting oblique cross-court passes flying ~0.75*rw beside the hoop."""
        if pt is None:
            return False
        bx, by = pt
        rx1, ry1, rx2, ry2 = self._resolve_rim_bbox(rim_bbox)
        rw = max(rx2 - rx1, 12.0)
        rh = max(ry2 - ry1, 6.0)
        return (rx1 - 0.35 * rw) <= bx <= (rx2 + 0.35 * rw) and (ry1 - 0.45 * rh) <= by <= (ry2 + 0.35 * rh)

    def _possession_blocked(
        self,
        pt: tuple[float, float],
        rim_bbox: Optional[Sequence[float]] = None,
    ) -> bool:
        """Ball positions where nobody can be holding it (at/above rim or on the backboard)."""
        rb = self._resolve_rim_bbox(rim_bbox)
        if self._in_rim_core(pt, rb):
            return True
        bx, by = pt
        bbx1, bby1, bbx2, bby2 = self._shifted_backboard_bbox(rb)
        rx1, ry1, rx2, ry2 = rb
        return bbx1 <= bx <= bbx2 and bby1 <= by <= min(bby2, ry1)

    def _clean_ball_track(self, samples: list["_FrameSample"]) -> int:
        """Reject teleporting / ghost ball detections with a velocity gate.

        A detection is accepted when it is within ``gate_base + gate_speed * dt`` px of the last
        accepted point. A run of rejected points replaces the trajectory only when it is
        self-consistent *and moving* (static ghosts such as spare balls / lights never win),
        or after ``ball_reset_sec`` without any accepted point. Returns number of rejections.
        """
        cfg = self.config
        last: Optional[tuple[float, float, float]] = None  # x, y, t
        # Saved (idx, pt, px) for consistent pending run (since rejected frames are temporarily cleared)
        pending: list[tuple[int, tuple[float, float], Optional[list[float]]]] = []
        rejected = 0

        def _gate(dt: float) -> float:
            return cfg.ball_gate_base_px + cfg.ball_gate_speed_px_s * max(dt, 0.0)

        for i, s in enumerate(samples):
            pt = s.ball_center_px
            if pt is None:
                continue
            if last is None or math.hypot(pt[0] - last[0], pt[1] - last[1]) <= _gate(s.t - last[2]):
                last = (pt[0], pt[1], s.t)
                pending = []
                continue

            # Rejected against current trajectory: grow / restart a consistent pending run
            if pending:
                p_idx, ppt, _ = pending[-1]
                if math.hypot(pt[0] - ppt[0], pt[1] - ppt[1]) > _gate(s.t - samples[p_idx].t):
                    pending = []
            pending.append((i, pt, s.ball_px))

            first_pt = pending[0][1]
            moved = math.hypot(pt[0] - first_pt[0], pt[1] - first_pt[1])
            switch = len(pending) >= cfg.ball_switch_consistent and moved >= cfg.ball_switch_min_move_px
            timed_out = (s.t - last[2]) >= cfg.ball_reset_sec and len(pending) >= cfg.ball_switch_consistent
            if switch or timed_out:
                if switch:
                    # Restore the initial frames of this consistent moving trajectory (e.g. ball
                    # emerging from a distractor detour straight into a clean net-exit drop).
                    for p_idx, ppt, ppx in pending[:-1]:
                        samples[p_idx].ball_center_px = ppt
                        samples[p_idx].ball_px = ppx
                        rejected = max(0, rejected - 1)
                last = (pt[0], pt[1], s.t)
                pending = []
                continue

            s.ball_center_px = None
            s.ball_px = None
            rejected += 1
        return rejected

    def _ball_attached(
        self,
        samples: list["_FrameSample"],
        i: int,
        pid: str,
        allow_short_after_interp: bool = False,
    ) -> bool:
        """True when the ball's offset from ``pid``'s torso barely changed over the last
        ``catch_attach_window_sec`` (ball moves *with* the player, i.e. it was caught)."""
        cfg = self.config
        s_i = samples[i]
        if s_i.ball_center_px is None or pid not in s_i.players_px:
            return False

        def _offset(s: "_FrameSample") -> tuple[float, float, float]:
            x1, y1, x2, y2 = s.players_px[pid]
            h = max(y2 - y1, 1e-4)
            b = s.ball_center_px
            assert b is not None
            return (b[0] - 0.5 * (x1 + x2), b[1] - (y1 + 0.42 * h), h)

        j = i
        while j - 1 >= 0 and s_i.t - samples[j - 1].t <= cfg.catch_attach_window_sec + 1e-6:
            j -= 1
        while j < i and (samples[j].ball_center_px is None or pid not in samples[j].players_px):
            j += 1

        skipped_interp = False
        if allow_short_after_interp and not s_i.ball_interpolated:
            j_real = j
            while j_real < i and (
                samples[j_real].ball_center_px is None
                or pid not in samples[j_real].players_px
                or samples[j_real].ball_interpolated
            ):
                if samples[j_real].ball_interpolated:
                    skipped_interp = True
                j_real += 1
            if j_real < i and (s_i.t - samples[j_real].t) >= 0.025:
                j = j_real
            else:
                skipped_interp = False

        dt = s_i.t - samples[j].t
        ox_i, oy_i, h_i = _offset(s_i)
        if dt < 0.5 * cfg.catch_attach_window_sec:
            if (
                allow_short_after_interp
                and skipped_interp
                and dt >= 0.025
                and not s_i.ball_interpolated
                and not samples[j].ball_interpolated
            ):
                ox_j, oy_j, _ = _offset(samples[j])
                return math.hypot(ox_i - ox_j, oy_i - oy_j) <= 0.12 * h_i
            return False
        ox_j, oy_j, _ = _offset(samples[j])
        # Scale displacement tolerance by actual dt (relative speed in player-heights/sec) so a
        # fast pass flying past a bystander's head cannot sneak through on a shorter 2-frame window.
        max_rel_speed = cfg.catch_attach_tol_ratio / max(cfg.catch_attach_window_sec, 1e-4)
        return (math.hypot(ox_i - ox_j, oy_i - oy_j) / max(dt, 1e-4)) <= max_rel_speed * h_i

    def _passes_depth_scale_gate(self, ball_px: Optional[Sequence[float]], player_h: float) -> bool:
        """3D perspective depth-scale check: reject huge foreground runners (e.g. 280px tall)
        from hijacking a small far-depth basketball (e.g. 16px, ratio 0.057 < 0.072).
        """
        if ball_px is None or len(ball_px) < 4:
            return True
        bw = abs(float(ball_px[2]) - float(ball_px[0]))
        bh = abs(float(ball_px[3]) - float(ball_px[1]))
        ball_dim = max(bw, bh)
        if ball_dim < 6.0:
            return True
        return (ball_dim / max(float(player_h), 1e-4)) >= self.config.min_ball_to_player_h_ratio

    def _in_rim_or_backboard_zone(
        self,
        pt: tuple[float, float],
        rim_bbox: Optional[Sequence[float]] = None,
    ) -> bool:
        bx, by = pt
        rb = self._resolve_rim_bbox(rim_bbox)
        rx1, ry1, rx2, ry2 = rb
        rw = max(rx2 - rx1, 16.0)
        rh = max(ry2 - ry1, 10.0)
        pad_x = rw * self.config.rim_zone_pad_x_ratio
        pad_y = rh * self.config.rim_zone_pad_y_ratio
        if (rx1 - pad_x) <= bx <= (rx2 + pad_x) and (ry1 - pad_y) <= by <= (ry2 + pad_y):
            return True
        bbx1, bby1, bbx2, bby2 = self._shifted_backboard_bbox(rb)
        if (bbx1 - 0.25 * rw) <= bx <= (bbx2 + 0.25 * rw) and (bby1 - 0.25 * rh) <= by <= (bby2 + 0.5 * rh):
            return True
        return False

    def _detect_candidate_owner(self, sample: _FrameSample) -> Optional[str]:
        if sample.ball_center_px is None or not sample.players_px:
            return None
        bcx, bcy = sample.ball_center_px
        # Ball at/above the rim or on the backboard cannot be possessed. (The wide rim zone
        # is NOT used here: with low cameras player torsos under the basket overlap it.)
        if self._possession_blocked((bcx, bcy), sample.rim_bbox):
            return None

        best_pid: Optional[str] = None
        best_score = float("inf")
        cfg = self.config
        court_w = cfg.possession_oblique_court_weight if self._is_oblique else cfg.possession_court_dist_weight

        for pid, pbox in sample.players_px.items():
            x1, y1, x2, y2 = pbox
            pw = max(x2 - x1, 1e-4)
            ph = max(y2 - y1, 1e-4)
            if not self._passes_depth_scale_gate(sample.ball_px, ph):
                continue
            # Ball well above player's head is airborne (shot/lob), not held
            if bcy < y1 - cfg.possession_bbox_pad_y * ph:
                continue
            if bcy > y2 + 0.15 * ph:
                continue
            # Scale-adaptive horizontal envelope (handles foreshortened far players & wide near players)
            cx_p = 0.5 * (x1 + x2)
            max_dx = max(0.5 * pw + cfg.possession_bbox_pad_x * pw, 0.45 * ph)
            if abs(bcx - cx_p) > max_dx:
                continue

            # Project ball's ground-foot approximation (bcx, max(bcy, y2)) at the player's
            # depth plane so chest-height elevation does not introduce homography drift.
            ball_court_xy: Optional[tuple[float, float]] = None
            try:
                rx, ry = project_px_to_norm(
                    self.calibration.homography,
                    bcx,
                    max(bcy, y2),
                    court_size_m=self.court_size_m,
                    clamp=False,
                )
                if -0.15 <= rx <= 1.15 and -0.15 <= ry <= 1.15:
                    ball_court_xy = (_clamp(rx, 0.0, 1.0), _clamp(ry, 0.0, 1.0))
            except Exception:
                ball_court_xy = None

            p_norm = sample.players_norm.get(pid)
            player_court_xy = (p_norm.x, p_norm.y) if p_norm is not None else None
            score = compute_scale_adaptive_proximity(
                ball_center_px=(bcx, bcy),
                player_bbox_px=pbox,
                ball_court_xy=ball_court_xy,
                player_court_xy=player_court_xy,
                court_size_m=self.court_size_m,
                court_weight=court_w,
                court_scale_m=cfg.possession_court_scale_m,
            )
            if score <= cfg.possession_height_norm_max and score < best_score:
                best_score = score
                best_pid = pid
        return best_pid

    def _rim_crossing_kinematics(
        self,
        samples: list[_FrameSample],
        prev_idx: int,
        curr_idx: int,
    ) -> dict[str, float]:
        """Collect valid ball trajectory samples around rim crossing and evaluate kinematics."""
        window_pts: list[tuple[float, float, float]] = []
        cross_pos = -1
        lo = max(0, prev_idx - 3)
        hi = min(len(samples), curr_idx + 4)
        for k in range(lo, hi):
            pt = samples[k].ball_center_px
            if pt is not None:
                if k == curr_idx:
                    cross_pos = len(window_pts)
                window_pts.append((pt[0], pt[1], samples[k].t))
        if cross_pos <= 0:
            return compute_rim_crossing_kinematics([], 0)
        return compute_rim_crossing_kinematics(window_pts, cross_pos)

    def _crossed_rim_downward(
        self,
        samples: list[_FrameSample],
        prev_idx: int,
        curr_idx: int,
    ) -> tuple[bool, float]:
        """Check whether the ball crossed upper-to-lower rim plane inside rim X-bounds.

        On oblique cameras (``left`` / ``right``), also evaluates vertical deceleration
        and lateral deflection across the rim plane alongside ``net_flow_scores`` to
        reject false swishes when a ball flies cleanly in front of or behind the hoop.
        """
        p_prev = samples[prev_idx].ball_center_px
        p_curr = samples[curr_idx].ball_center_px
        if p_prev is None or p_curr is None:
            return (False, 0.0)

        x0, y0 = p_prev
        x1, y1 = p_curr
        if y1 <= y0:
            return (False, 0.0)

        # Do not interpolate a direct rim-plane crossing across a long occlusion gap (>0.45s)
        # or a large jump (>150px) to a player resetting elsewhere; occluded swishes are handled
        # by Net-Swish Occlusion Confirmation stamped at the exact peak net_flow timestamp.
        if (samples[curr_idx].t - samples[prev_idx].t) > 0.45:
            return (False, 0.0)

        rx1, ry1, rx2, ry2 = self._resolve_rim_bbox(samples[curr_idx].rim_bbox)
        rw = max(rx2 - rx1, 12.0)
        rh = max(ry2 - ry1, 6.0)
        if math.hypot(x1 - x0, y1 - y0) > max(3.0 * rw, 150.0):
            return (False, 0.0)
        rim_plane_y = 0.5 * (ry1 + ry2)
        # Partition rim plane without a dead band so a slow-dropping ball cannot land in a gap
        plane_thresh = rim_plane_y + 0.18 * rh

        if not (y0 <= plane_thresh and y1 > plane_thresh):
            return (False, 0.0)

        # Reject flat lateral ricochets glancing sideways across the rim
        dx_abs = abs(x1 - x0)
        dy_pos = y1 - y0
        if dx_abs > max(1.60 * dy_pos, 0.75 * rw):
            return (False, 0.0)

        # Interpolate X at rim_plane_y
        alpha = _clamp((rim_plane_y - y0) / max(dy_pos, 1e-6), 0.0, 1.0)
        x_cross = x0 + alpha * (x1 - x0)

        # Check peak net optical flow around the crossing
        lo_i = max(0, curr_idx - 2)
        hi_i = min(len(samples), curr_idx + 4)
        peak_flow = max((samples[k].net_flow for k in range(lo_i, hi_i)), default=0.0)
        has_any_flow_signal = any(samples[k].net_flow > 0.0 for k in range(lo_i, hi_i))

        strict_inside = rx1 <= x_cross <= rx2
        margin = self.config.rim_score_x_margin_ratio * rw
        margin_inside = (rx1 - margin) <= x_cross <= (rx2 + margin)

        if not margin_inside:
            return (False, 0.0)

        # Verify ball continues descending through/below the rim+net (time-based lookahead
        # so 30fps slow net drops through tall rim+net bboxes aren't cut short after 3 frames)
        continues_down = y1 >= ry2 - 0.05 * rh
        below_rim_target = ry2 + min(0.15 * rh, 6.0)
        t_curr = samples[curr_idx].t
        for k in range(curr_idx + 1, len(samples)):
            if samples[k].t - t_curr > 0.35:
                break
            pk = samples[k].ball_center_px
            if pk is not None:
                if pk[1] >= below_rim_target:
                    continues_down = True
                    break
                if pk[1] < ry1 - 0.3 * rh:
                    continues_down = False
                    break

        if not continues_down:
            return (False, 0.0)

        # Evaluate vertical deceleration / lateral deflection across the rim plane
        kin = self._rim_crossing_kinematics(samples, prev_idx, curr_idx)
        has_net_flow = peak_flow >= self.config.net_flow_boost_threshold
        has_post = kin["has_post"] > 0.5
        has_vy_decel = (
            has_post
            and kin["vy_before"] > 15.0
            and kin["vy_ratio"] <= self.config.oblique_vy_decel_ratio
        )
        has_deflection = has_post and (
            kin["vx_delta"] >= self.config.oblique_vx_deflect_px_s
            or (abs(kin["vx_before"]) >= 30.0 and abs(kin["vx_after"]) <= 0.62 * abs(kin["vx_before"]))
        )

        # Oblique camera discrimination: require corroborating swish evidence
        # (net optical flow OR vertical deceleration OR lateral funnel deflection)
        # to reject false scores when a ball flies cleanly in front/behind the rim.
        if self._is_oblique:
            if not (has_net_flow or has_vy_decel or has_deflection):
                return (False, 0.0)
            if strict_inside:
                conf = 0.84
                if has_net_flow:
                    conf += 0.12
                if has_vy_decel or has_deflection:
                    conf += 0.04
                return (True, min(conf, 0.98))
            if has_net_flow or (has_vy_decel and has_deflection):
                return (True, 0.84 if has_net_flow else 0.78)
            return (False, 0.0)

        # Standard center camera logic
        if strict_inside:
            conf = 0.86 + (0.12 if has_net_flow else 0.0) + (0.04 if has_vy_decel else 0.0)
            return (True, min(conf, 0.98))

        # Margin crossing: require net optical flow boost (or lack of flow signal + centered closely)
        if has_net_flow:
            return (True, 0.84)
        if not has_any_flow_signal and abs(x_cross - 0.5 * (rx1 + rx2)) <= 0.62 * rw:
            return (True, 0.76)
        return (False, 0.0)

    def _lookahead_release_intent(
        self,
        samples: list[_FrameSample],
        owners: list[Optional[str]],
        start_idx: int,
        former_owner: str,
    ) -> tuple[str, int, Optional[str]]:
        """Look ahead from release frame to classify SHOT vs PASS vs LOOSE."""
        t0 = samples[start_idx].t
        cfg = self.config

        # Check upward velocity near release
        upward_shot_cue = False
        p0 = samples[start_idx].ball_center_px
        if p0 is not None:
            for k in range(start_idx + 1, min(len(samples), start_idx + 5)):
                pk = samples[k].ball_center_px
                dt = samples[k].t - t0
                if pk is not None and dt > 1e-4:
                    vy = (pk[1] - p0[1]) / dt
                    if vy < -cfg.shot_min_upward_vel_px_s:
                        upward_shot_cue = True
                    break

        first_other_owner: Optional[str] = None
        first_other_idx: Optional[int] = None

        def _persists(k0: int, pid: str) -> bool:
            """Receiver must keep the ball >= catch_hold_sec AND the ball must stop moving
            relative to them (rejects passes that merely skim past a player's chest)."""
            t_start = samples[k0].t
            for kk in range(k0, len(samples)):
                if owners[kk] != pid:
                    return False
                if samples[kk].t - t_start >= cfg.catch_hold_sec and self._ball_attached(samples, kk, pid):
                    return True
            return False

        for k in range(start_idx + 1, len(samples)):
            dt = samples[k].t - t0
            if dt > max(cfg.shot_lookahead_sec, cfg.pass_lookahead_sec):
                break
            pk = samples[k].ball_center_px
            if pk is not None and dt <= cfg.shot_lookahead_sec and self._in_rim_core(pk, samples[k].rim_bbox):
                return ("SHOT", k, None)

            cand = owners[k]
            if cand is not None and cand != former_owner and dt <= cfg.pass_lookahead_sec:
                if first_other_owner is None and _persists(k, cand):
                    first_other_owner = cand
                    first_other_idx = k
                    return ("PASS", first_other_idx, first_other_owner)
            if cand == former_owner and dt > 0.35:
                # Self-dribble recovery
                return ("LOOSE", k, None)

        if upward_shot_cue:
            # Shot that missed short / lost tracking near rim
            end_k = min(len(samples) - 1, start_idx + 10)
            return ("SHOT", end_k, None)

        return ("LOOSE", start_idx, None)

    # -- Frame building ----------------------------------------------------

    def _assemble_samples(
        self,
        raw_tracks: Any,
        players: Sequence[PlayerInfo],
        track_to_player: dict[int, str],
        games: list[GameSegment],
    ) -> list[_FrameSample]:
        width = int(getattr(raw_tracks, "width", self._img_w) or self._img_w)
        height = int(getattr(raw_tracks, "height", self._img_h) or self._img_h)
        fps = float(getattr(raw_tracks, "fps", 30.0) or 30.0)

        ball_dets: dict[int, Any] = getattr(raw_tracks, "ball_dets", {}) or {}
        person_tracks: dict[int, list[Any]] = getattr(raw_tracks, "person_tracks", {}) or {}
        net_flow_scores: dict[int, float] = getattr(raw_tracks, "net_flow_scores", {}) or {}
        raw_rim_bboxes: dict[int, Sequence[float]] = getattr(raw_tracks, "rim_bboxes", None) or {}

        # Bucket ALL mapped candidate person detections per (frame_idx, pid) so overlapping
        # merged tracks are disambiguated by 2D spatial continuity rather than raw max(conf).
        # Also record raw track IDs per frame across ALL tracks to detect scene jump-cuts.
        by_frame_candidates: dict[int, dict[str, list[tuple[float, Any]]]] = {}
        raw_tids_by_fidx: dict[int, set[int]] = {}
        track_lengths: dict[int, int] = {}
        frame_times: dict[int, float] = {}

        for det_list in person_tracks.values():
            for det in det_list:
                fidx = int(getattr(det, "frame_idx"))
                t = float(getattr(det, "t", fidx / max(fps, 1.0)))
                frame_times[fidx] = t
                tid = int(getattr(det, "track_id"))
                raw_tids_by_fidx.setdefault(fidx, set()).add(tid)
                pid = track_to_player.get(tid)
                if pid is None:
                    # Exclude unmapped / spectator tracks
                    continue
                # Retain all detections of confirmed on-court players even if in_court=False
                # on jump or near-baseline frames; projected 2D coords are softly clamped below.
                conf = float(getattr(det, "conf", 1.0))
                track_lengths[tid] = track_lengths.get(tid, 0) + 1
                by_frame_candidates.setdefault(fidx, {}).setdefault(pid, []).append((conf, det))

        for fidx_key, bdet in ball_dets.items():
            fidx = int(getattr(bdet, "frame_idx", fidx_key))
            t = float(getattr(bdet, "t", fidx / max(fps, 1.0)))
            frame_times.setdefault(fidx, t)

        sorted_fidxs = sorted(frame_times.keys())
        if not sorted_fidxs:
            return []

        # Detect scene jump-cuts where >= 65% of active raw track_ids replace abruptly
        # (verified against a 4-frame lookahead so transient 1-frame dropouts don't trigger).
        cut_fidxs: set[int] = set()
        n_fidxs = len(sorted_fidxs)
        for idx_f in range(n_fidxs - 1):
            f0 = sorted_fidxs[idx_f]
            f1 = sorted_fidxs[idx_f + 1]
            s0 = raw_tids_by_fidx.get(f0)
            if not s0 or len(s0) < 3:
                continue
            s1 = raw_tids_by_fidx.get(f1, set())
            s_ahead: set[int] = set()
            for off in range(4):
                if idx_f + 1 + off < n_fidxs:
                    s_ahead.update(raw_tids_by_fidx.get(sorted_fidxs[idx_f + 1 + off], set()))
            if not s_ahead:
                continue
            if (len(s0 & s1) / len(s0)) < 0.35 and (len(s0 & s_ahead) / len(s0)) < 0.35:
                cut_fidxs.add(f1)

        by_frame_persons = self._disambiguate_and_damp_player_tracks(
            by_frame_candidates=by_frame_candidates,
            sorted_fidxs=sorted_fidxs,
            frame_times=frame_times,
            track_lengths=track_lengths,
            width=width,
            height=height,
        )

        # Pre-compute jump & leg-occlusion stabilized ground foot pixels per confirmed player
        # (keeps raw det.bbox completely untouched for AR rendering and ball-proximity checks).
        stabilized_feet: dict[tuple[str, int], tuple[float, float]] = {}
        if self.config.enable_foot_stabilization:
            per_pid_seq: dict[str, list[tuple[int, float, list[float], tuple[float, float]]]] = {}
            for fidx in sorted_fidxs:
                t = frame_times[fidx]
                for pid, (_, det) in by_frame_persons.get(fidx, {}).items():
                    bbox_px = _ensure_pixel_bbox(getattr(det, "bbox"), width, height)
                    foot_px = getattr(det, "foot_px", None)
                    if foot_px is None or len(foot_px) < 2:
                        raw_foot = (0.5 * (bbox_px[0] + bbox_px[2]), bbox_px[3])
                    else:
                        raw_foot = (float(foot_px[0]), float(foot_px[1]))
                    per_pid_seq.setdefault(pid, []).append((fidx, t, bbox_px, raw_foot))
            for pid, seq in per_pid_seq.items():
                stab = self._stabilize_player_foot_px(seq, width, height)
                for (fidx, _, _, _), sfoot in zip(seq, stab):
                    stabilized_feet[(pid, fidx)] = sfoot

        # Per-player OneEuroFilter2D smoothers
        filters: dict[str, OneEuroFilter2D] = {}
        samples: list[_FrameSample] = []
        last_seen: dict[str, tuple[float, list[float], FramePlayerState]] = {}
        cur_rim_bbox = list(self._rim_bbox)

        for fidx in sorted_fidxs:
            is_cut = fidx in cut_fidxs
            if is_cut:
                filters.clear()
                last_seen.clear()
            t = frame_times[fidx]
            gid = _resolve_game_id_at(games, t)
            players_px: dict[str, list[float]] = {}
            players_norm: dict[str, FramePlayerState] = {}

            frame_persons = by_frame_persons.get(fidx, {})
            if not frame_persons:
                # Adaptive sampling yields ball-only frames (e.g. 30fps near rim vs 15fps persons).
                # Carry recent player boxes forward so possession is not falsely dropped.
                for pid, (lt, lbox, lstate) in last_seen.items():
                    if 0.0 <= t - lt <= self.config.person_carry_sec:
                        players_px[pid] = lbox
                        players_norm[pid] = lstate

            for pid, (_, det) in sorted(frame_persons.items()):
                bbox_px = _ensure_pixel_bbox(getattr(det, "bbox"), width, height)
                if (pid, fidx) in stabilized_feet:
                    fx, fy = stabilized_feet[(pid, fidx)]
                else:
                    foot_px = getattr(det, "foot_px", None)
                    if foot_px is None or len(foot_px) < 2:
                        fx, fy = (0.5 * (bbox_px[0] + bbox_px[2]), bbox_px[3])
                    else:
                        fx, fy = float(foot_px[0]), float(foot_px[1])

                nx_raw, ny_raw = project_px_to_norm(
                    self.calibration.homography,
                    fx,
                    fy,
                    court_size_m=self.court_size_m,
                    clamp=True,
                )
                flt = filters.get(pid)
                if flt is None:
                    flt = OneEuroFilter2D(
                        min_cutoff=self.config.filter_min_cutoff,
                        beta=self.config.filter_beta,
                        d_cutoff=self.config.filter_d_cutoff,
                    )
                    filters[pid] = flt
                nx, ny = flt.filter(nx_raw, ny_raw, t)
                nx, ny = _clamp(nx, 0.02, 0.98), _clamp(ny, 0.02, 0.98)

                players_px[pid] = bbox_px
                players_norm[pid] = FramePlayerState(
                    id=pid,
                    x=round(nx, 5),
                    y=round(ny, 5),
                    bbox=[round(v, 5) for v in _norm_bbox(bbox_px, width, height)],
                )
                last_seen[pid] = (t, bbox_px, players_norm[pid])

            bdet = ball_dets.get(fidx)
            ball_px: Optional[list[float]] = None
            ball_center_px: Optional[tuple[float, float]] = None
            ball_conf = 0.0
            ball_interp = False
            if bdet is not None and getattr(bdet, "bbox", None) is not None:
                ball_px = _ensure_pixel_bbox(getattr(bdet, "bbox"), width, height)
                ball_center_px = _bbox_center(ball_px)
                ball_conf = float(getattr(bdet, "conf", 1.0))
                ball_interp = bool(getattr(bdet, "interpolated", False))

            rb_raw = raw_rim_bboxes.get(fidx)
            if rb_raw is not None and len(rb_raw) >= 4:
                cur_rim_bbox = _ensure_pixel_bbox(rb_raw, width, height)

            samples.append(
                _FrameSample(
                    frame_idx=fidx,
                    t=t,
                    game_id=gid,
                    players_px=players_px,
                    players_norm=players_norm,
                    ball_px=ball_px,
                    ball_center_px=ball_center_px,
                    net_flow=float(net_flow_scores.get(fidx, 0.0)),
                    rim_bbox=list(cur_rim_bbox),
                    ball_conf=ball_conf,
                    ball_interpolated=ball_interp,
                    is_scene_cut=is_cut,
                )
            )

        self._clean_ball_track(samples)
        return samples

    # -- Main pipeline -----------------------------------------------------

    def analyze(
        self,
        raw_tracks: Any,
        players: list[PlayerInfo],
        track_to_player: dict[int, str],
        games: list[GameSegment],
        video_path: str = "",
    ) -> AnalysisResult:
        """Run 2D mapping, event state machine, and stats aggregation."""
        fps = float(getattr(raw_tracks, "fps", 30.0) or 30.0)
        duration_sec = float(getattr(raw_tracks, "duration_sec", 0.0) or 0.0)
        sampled_fps = float(getattr(raw_tracks, "sampled_fps", self.config.telemetry_hz) or self.config.telemetry_hz)
        width = int(getattr(raw_tracks, "width", self._img_w) or self._img_w)
        height = int(getattr(raw_tracks, "height", self._img_h) or self._img_h)

        # Ensure at least one game segment exists
        active_games = list(games)
        if not active_games:
            active_games = [
                GameSegment(
                    game_id="game_1",
                    index=1,
                    start_sec=0.0,
                    end_sec=max(duration_sec, 1.0),
                    roster=[p.id for p in players],
                )
            ]

        samples = self._assemble_samples(raw_tracks, players, track_to_player, active_games)
        if samples and duration_sec <= 0.0:
            duration_sec = samples[-1].t

        player_names = {p.id: p.name for p in players}
        n = len(samples)
        if n == 0:
            game_stats, total_stats = aggregate_stats(active_games, players, [])
            meta = ProjectMeta(
                video_path=video_path,
                fps=fps,
                telemetry_hz=min(sampled_fps, self.config.telemetry_hz),
                duration_sec=duration_sec,
                scoring_rule=self.scoring_rule,
                court_size_m=[self.court_size_m[0], self.court_size_m[1]],
            )
            return AnalysisResult(
                version="1.0",
                meta=meta,
                calibration=self.calibration,
                players=list(players),
                games=active_games,
                events=[],
                frames=[],
                game_stats=game_stats,
                total_stats=total_stats,
            )

        # Pass 1: per-frame raw candidate owner
        candidate_owners: list[Optional[str]] = [
            self._detect_candidate_owner(s) for s in samples
        ]
        # Fill isolated single-sample owner blips (A, B, A -> A, A, A): real-video player
        # boxes overlap and swap for one frame, which would otherwise reset hold timers.
        for k in range(1, len(candidate_owners) - 1):
            prev_o, cur_o, next_o = candidate_owners[k - 1], candidate_owners[k], candidate_owners[k + 1]
            if prev_o is not None and prev_o == next_o and cur_o != prev_o and samples[k].ball_center_px is not None:
                candidate_owners[k] = prev_o

        # Pass 2: basketball event state machine
        cfg = self.config
        state = "IDLE"  # IDLE, POSSESSION, PASS, SHOT, RIM, MADE, MISSED, REBOUND_CONTEST
        current_owner: Optional[str] = None
        owner_acquire_t: float = 0.0
        owner_last_seen_t: float = 0.0
        owner_last_xy: tuple[float, float] = (0.5, 0.5)

        pending_owner: Optional[str] = None
        pending_owner_since: float = 0.0

        passer_id: Optional[str] = None
        pass_release_t: float = 0.0
        pass_start_idx: int = 0
        pass_start_xy: tuple[float, float] = (0.5, 0.5)
        pass_expected_receiver: Optional[str] = None
        last_completed_pass: Optional[_CompletedPass] = None

        shooter_id: Optional[str] = None
        shot_release_t: float = 0.0
        shot_release_xy: tuple[float, float] = (0.5, 0.5)
        shot_start_idx: int = 0
        rim_enter_t: float = 0.0
        last_score_t: float = -1e9
        missed_t: float = -1e9
        missed_game_id: Optional[str] = None

        events: list[GameEvent] = []
        ev_counter = 0

        frame_ball_state_name: list[str] = ["LOOSE"] * n
        frame_ball_owner: list[Optional[str]] = [None] * n
        segment_plans: list[_BallSegmentPlan] = []
        last_ball_valid_idx: Optional[int] = None

        def _next_event_id() -> str:
            nonlocal ev_counter
            ev_counter += 1
            return f"ev_{ev_counter:04d}"

        def _player_xy(s: _FrameSample, pid: Optional[str], fallback: tuple[float, float]) -> tuple[float, float]:
            if pid and pid in s.players_norm:
                ps = s.players_norm[pid]
                return (ps.x, ps.y)
            return fallback

        for i, s in enumerate(samples):
            t = s.t
            cand = candidate_owners[i]
            ball_pt = s.ball_center_px
            in_rim = ball_pt is not None and self._in_rim_core(ball_pt, s.rim_bbox)

            # Reset pending candidate if it changed
            if cand != pending_owner:
                pending_owner = cand
                pending_owner_since = t

            if state == "IDLE":
                if cand is not None and (t - pending_owner_since) >= cfg.possession_hold_sec:
                    state = "POSSESSION"
                    current_owner = cand
                    owner_acquire_t = pending_owner_since
                    owner_last_seen_t = t
                    owner_last_xy = _player_xy(s, cand, owner_last_xy)
                elif in_rim and (t - last_score_t) >= cfg.score_cooldown_sec:
                    state = "RIM"
                    rim_enter_t = t

            elif state == "POSSESSION":
                assert current_owner is not None
                if cand == current_owner:
                    owner_last_seen_t = t
                    owner_last_xy = _player_xy(s, current_owner, owner_last_xy)
                else:
                    owner_present = current_owner in s.players_norm
                    # Check if ball was visibly released into SHOT / PASS or merely body-occluded
                    should_leave = False
                    if ball_pt is None:
                        # Body-occluded dribble: stay in POSSESSION while owner stays on court
                        # up to possession_occluded_hold_sec (2.5s); never drop the ball mid-dribble.
                        if owner_present and (t - owner_last_seen_t) <= cfg.possession_occluded_hold_sec:
                            owner_last_xy = _player_xy(s, current_owner, owner_last_xy)
                        elif (not owner_present and (t - owner_last_seen_t) >= cfg.possession_grace_sec) or (
                            (t - owner_last_seen_t) > cfg.possession_occluded_hold_sec
                        ):
                            should_leave = True
                    elif cand is None:
                        should_leave = True
                    elif (t - pending_owner_since) >= cfg.possession_hold_sec:
                        # Another player has held the ball long enough (not a 1-frame box flicker)
                        should_leave = True
                    elif (t - owner_last_seen_t) >= cfg.possession_grace_sec:
                        should_leave = True

                    if should_leave:
                        intent, target_idx, target_pid = self._lookahead_release_intent(
                            samples, candidate_owners, i, current_owner
                        )
                        release_t = samples[max(0, i - 1)].t if (t - owner_last_seen_t) > cfg.possession_grace_sec else owner_last_seen_t
                        if intent == "SHOT":
                            shooter_id = current_owner
                            shot_release_t = release_t
                            shot_release_xy = _player_xy(s, current_owner, owner_last_xy)
                            shot_start_idx = i
                            state = "SHOT"
                            segment_plans.append(
                                _BallSegmentPlan(
                                    kind="SHOT",
                                    start_idx=i,
                                    end_idx=max(i + 1, target_idx),
                                    start_xy=shot_release_xy,
                                    end_xy=self._rim_xy,
                                )
                            )
                            current_owner = None
                        elif intent == "PASS" and target_pid is not None:
                            passer_id = current_owner
                            pass_release_t = release_t
                            pass_start_idx = i
                            pass_start_xy = _player_xy(s, current_owner, owner_last_xy)
                            pass_expected_receiver = target_pid
                            end_xy = _player_xy(samples[target_idx], target_pid, pass_start_xy)
                            segment_plans.append(
                                _BallSegmentPlan(
                                    kind="PASS",
                                    start_idx=i,
                                    end_idx=max(i + 1, target_idx),
                                    start_xy=pass_start_xy,
                                    end_xy=end_xy,
                                )
                            )
                            state = "PASS"
                            current_owner = None
                        elif cand is not None and cand != current_owner:
                            # Steal / handoff
                            if (t - pending_owner_since) >= cfg.possession_hold_sec:
                                current_owner = cand
                                owner_acquire_t = pending_owner_since
                                owner_last_seen_t = t
                                owner_last_xy = _player_xy(s, cand, owner_last_xy)
                                last_completed_pass = None
                        elif (
                            (ball_pt is not None and (t - owner_last_seen_t) >= cfg.possession_grace_sec)
                            or (ball_pt is None and (not owner_present and (t - owner_last_seen_t) >= cfg.possession_grace_sec))
                            or ((t - owner_last_seen_t) > cfg.possession_occluded_hold_sec)
                        ):
                            state = "IDLE"
                            current_owner = None

            elif state == "PASS":
                if in_rim:
                    # Turned out to be a shot/lob toward the rim
                    shooter_id = passer_id
                    shot_release_t = pass_release_t
                    shot_release_xy = pass_start_xy
                    shot_start_idx = pass_start_idx
                    state = "RIM"
                    rim_enter_t = t
                elif cand is not None and cand != passer_id:
                    # Catch completed
                    catch_hold_req = cfg.catch_hold_sec
                    if (t - pending_owner_since) >= catch_hold_req and self._ball_attached(samples, i, cand):
                        if passer_id is not None:
                            last_completed_pass = _CompletedPass(
                                passer_id=passer_id,
                                receiver_id=cand,
                                pass_release_t=pass_release_t,
                                catch_t=pending_owner_since,
                                game_id=s.game_id,
                            )
                        state = "POSSESSION"
                        current_owner = cand
                        owner_acquire_t = pending_owner_since
                        owner_last_seen_t = t
                        owner_last_xy = _player_xy(s, cand, owner_last_xy)
                        passer_id = None
                        pass_expected_receiver = None
                elif (t - pass_release_t) > cfg.pass_lookahead_sec:
                    state = "IDLE"
                    passer_id = None
                    pass_expected_receiver = None

            elif state == "SHOT":
                # Check direct crossing even on first rim-entry frame
                crossed = False
                score_conf = 0.0
                if last_ball_valid_idx is not None and ball_pt is not None:
                    crossed, score_conf = self._crossed_rim_downward(samples, last_ball_valid_idx, i)

                if crossed and (t - last_score_t) >= cfg.score_cooldown_sec:
                    state = "MADE"
                    last_score_t = t
                    resolved_shot_xy = (
                        self._resolve_shot_takeoff_xy(samples, shooter_id, shot_start_idx)
                        if shooter_id is not None
                        else shot_release_xy
                    )
                    self._record_score_and_assist(
                        events=events,
                        next_event_id=_next_event_id,
                        game_id=s.game_id,
                        t=t,
                        shooter_id=shooter_id,
                        shot_release_t=shot_release_t,
                        shot_release_xy=resolved_shot_xy,
                        last_completed_pass=last_completed_pass,
                        score_conf=score_conf,
                        player_names=player_names,
                    )
                    last_completed_pass = None
                    shooter_id = None
                elif in_rim:
                    # Guard oblique ascending arcs passing in front of backboard on the way up to apex
                    prev_pt = samples[last_ball_valid_idx].ball_center_px if last_ball_valid_idx is not None else None
                    ascending_past_bb = (
                        prev_pt is not None
                        and ball_pt is not None
                        and (ball_pt[1] < prev_pt[1] - 2.0)
                    )
                    if not ascending_past_bb:
                        state = "RIM"
                        rim_enter_t = t
                elif (t - shot_release_t) > cfg.shot_lookahead_sec:
                    state = "IDLE"
                    shooter_id = None

            elif state == "RIM":
                crossed = False
                score_conf = 0.0
                if last_ball_valid_idx is not None and ball_pt is not None:
                    crossed, score_conf = self._crossed_rim_downward(samples, last_ball_valid_idx, i)

                if crossed and (t - last_score_t) >= cfg.score_cooldown_sec:
                    state = "MADE"
                    last_score_t = t
                    resolved_shot_xy = (
                        self._resolve_shot_takeoff_xy(samples, shooter_id, shot_start_idx)
                        if shooter_id is not None
                        else shot_release_xy
                    )
                    self._record_score_and_assist(
                        events=events,
                        next_event_id=_next_event_id,
                        game_id=s.game_id,
                        t=t,
                        shooter_id=shooter_id,
                        shot_release_t=shot_release_t,
                        shot_release_xy=resolved_shot_xy,
                        last_completed_pass=last_completed_pass,
                        score_conf=score_conf,
                        player_names=player_names,
                    )
                    last_completed_pass = None
                    shooter_id = None
                else:
                    # Detect missed shot leaving rim without scoring (a missing detection while
                    # the ball is occluded by rim/net/backboard is NOT evidence of leaving)
                    left_rim = ball_pt is not None and (not in_rim) and ((t - rim_enter_t) >= 0.15)
                    timed_out = (t - rim_enter_t) >= cfg.rim_resolve_window_sec
                    if left_rim or timed_out:
                        # Transition RIM -> MISSED -> REBOUND_CONTEST
                        state = "REBOUND_CONTEST"
                        missed_t = t
                        missed_game_id = s.game_id
                        last_completed_pass = None
                        shooter_id = None
                        # If a player already caught the rebound on this frame, start timer now
                        if cand is not None:
                            pending_owner = cand
                            pending_owner_since = t

            elif state == "MADE":
                # Brief cooldown while ball drops out of net
                if cand is not None and (t - last_score_t) >= 0.45 and (t - pending_owner_since) >= cfg.possession_hold_sec:
                    state = "POSSESSION"
                    current_owner = cand
                    owner_acquire_t = pending_owner_since
                    owner_last_seen_t = t
                    owner_last_xy = _player_xy(s, cand, owner_last_xy)
                elif (t - last_score_t) >= 0.65:
                    state = "IDLE"

            elif state == "REBOUND_CONTEST":
                if cand is not None and (t - pending_owner_since) >= cfg.rebound_hold_sec:
                    ev_id = _next_event_id()
                    pname = player_names.get(cand, cand)
                    events.append(
                        GameEvent(
                            id=ev_id,
                            game_id=missed_game_id or s.game_id,
                            t=round(t, 3),
                            type="REBOUND",
                            player_id=cand,
                            points=0,
                            shot_xy=None,
                            linked_event_id=None,
                            confidence=0.88,
                            description=f"{pname} 抢下篮板",
                        )
                    )
                    state = "POSSESSION"
                    current_owner = cand
                    owner_acquire_t = pending_owner_since
                    owner_last_seen_t = t
                    owner_last_xy = _player_xy(s, cand, owner_last_xy)
                    missed_game_id = None
                elif (t - missed_t) > cfg.rebound_window_sec:
                    state = "IDLE"
                    missed_game_id = None

            # Record semantic ball state for anti-drift 2D mapping
            if state == "POSSESSION":
                frame_ball_state_name[i] = "POSSESSION"
                frame_ball_owner[i] = current_owner
            elif state == "PASS":
                frame_ball_state_name[i] = "PASS"
                frame_ball_owner[i] = None
            elif state == "SHOT":
                frame_ball_state_name[i] = "SHOT"
                frame_ball_owner[i] = None
            elif state in ("RIM", "MADE"):
                frame_ball_state_name[i] = "RIM"
                frame_ball_owner[i] = None
            else:
                frame_ball_state_name[i] = "LOOSE"
                frame_ball_owner[i] = None

            if ball_pt is not None:
                last_ball_valid_idx = i

        # Layer 1 + Layer 2: Rim-Anchored Backward Possession Window (<= 24s) event attribution.
        # Runs independently of Pass 2's sticky 2.5s dribble-occlusion hold so quick catch-and-finish
        # plays, rapid multi-pass assist chains, and missed shots are attributed accurately while
        # keeping Pass 2 + Pass 3's smooth 2D visualization intact.
        if cfg.enable_backward_possession_window:
            rim_anchors = self._detect_rim_anchors(samples)
            events = self._attribute_possession_events(
                samples=samples,
                raw_owners=candidate_owners,
                anchors=rim_anchors,
                games=active_games,
                player_names=player_names,
                frame_ball_state_name=frame_ball_state_name,
                frame_ball_owner=frame_ball_owner,
                segment_plans=segment_plans,
            )

        # Pass 2.5: 2D occlusion frame interpolation for confirmed players so on-court players
        # never suddenly vanish during paint screens/crowds or brief start/end delays.
        self._interpolate_occluded_players(samples, players, width, height)

        # Pass 3: Segment-aware anti-drift 2D ball projection
        # Avoids phantom unseen balls, raw airborne homography explosions, and 1-frame teleports.
        telemetry_frames = self._build_smooth_ball_telemetry(
            samples=samples,
            players=players,
            frame_ball_state_name=frame_ball_state_name,
            frame_ball_owner=frame_ball_owner,
            segment_plans=segment_plans,
            width=width,
            height=height,
        )

        game_stats, total_stats = aggregate_stats(active_games, players, events)
        meta = ProjectMeta(
            video_path=video_path,
            fps=fps,
            telemetry_hz=sampled_fps,
            duration_sec=duration_sec,
            scoring_rule=self.scoring_rule,
            court_size_m=[self.court_size_m[0], self.court_size_m[1]],
        )
        return AnalysisResult(
            version="1.0",
            meta=meta,
            calibration=self.calibration,
            players=list(players),
            games=active_games,
            events=events,
            frames=telemetry_frames,
            game_stats=game_stats,
            total_stats=total_stats,
        )

    def _nearest_player_ground_xy(
        self,
        sample: _FrameSample,
    ) -> Optional[tuple[float, float]]:
        """Estimate a grounded 2D court position for a LOOSE ball using the nearest active player.

        Never projects high airborne ball pixels directly through ground-plane H (which causes
        wild perspective overshoot); instead anchors to the nearest player's ground plane.
        """
        if sample.ball_center_px is None or not sample.players_px:
            return None
        bcx, bcy = sample.ball_center_px
        best_pid: Optional[str] = None
        best_d = float("inf")
        for pid, pbox in sample.players_px.items():
            if pid not in sample.players_norm:
                continue
            cx = 0.5 * (pbox[0] + pbox[2])
            cy = pbox[1] + 0.45 * max(pbox[3] - pbox[1], 1.0)
            d = math.hypot(bcx - cx, bcy - cy)
            if d < best_d:
                best_d = d
                best_pid = pid
        if best_pid is None:
            return None

        p_state = sample.players_norm[best_pid]
        pbox = sample.players_px[best_pid]
        ph = max(pbox[3] - pbox[1], 1.0)
        # If ball is near torso/floor height of nearest player, project at player's ground foot Y
        # and clamp within 1.8m of that player so it never teleports across court.
        if bcy >= pbox[1] + 0.25 * ph:
            try:
                rx, ry = project_px_to_norm(
                    self.calibration.homography,
                    bcx,
                    max(bcy, pbox[3]),
                    court_size_m=self.court_size_m,
                    clamp=False,
                )
                if -0.05 <= rx <= 1.05 and -0.05 <= ry <= 1.05:
                    gx, gy = _clamp(rx, 0.02, 0.98), _clamp(ry, 0.02, 0.98)
                    dx_m = (gx - p_state.x) * self.court_size_m[0]
                    dy_m = (gy - p_state.y) * self.court_size_m[1]
                    if math.hypot(dx_m, dy_m) <= 2.2:
                        return (gx, gy)
            except Exception:
                pass
        return (_clamp(p_state.x, 0.02, 0.98), _clamp(p_state.y, 0.02, 0.98))

    @staticmethod
    def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
        ix1 = max(float(a[0]), float(b[0]))
        iy1 = max(float(a[1]), float(b[1]))
        ix2 = min(float(a[2]), float(b[2]))
        iy2 = min(float(a[3]), float(b[3]))
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
        area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
        union = area_a + area_b - inter
        return inter / union if union > 1e-6 else 0.0

    def _disambiguate_and_damp_player_tracks(
        self,
        by_frame_candidates: dict[int, dict[str, list[tuple[float, Any]]]],
        sorted_fidxs: list[int],
        frame_times: dict[int, float],
        track_lengths: dict[int, int],
        width: int,
        height: int,
    ) -> dict[int, dict[str, tuple[float, Any]]]:
        """Continuity-first disambiguation for overlapping merged tracks + 2D outlier damper.

        When multiple detections map to the same ``player_id`` on the same frame, selects the
        detection closest in 2D court space (with bbox IoU tie-break) to that player's previous
        position instead of blindly picking ``max(conf)``. Also rejects transient single/few-frame
        cross-court teleports (``> player_outlier_jump_norm`` in ``< 0.12s`` or ``> 21 m/s``)
        unless sustained consistently for ``>= player_outlier_sustain_frames`` frames.
        """
        cfg = self.config
        by_frame_persons: dict[int, dict[str, tuple[float, Any]]] = {}

        # Gather all player IDs present in candidates
        all_pids: set[str] = set()
        for fdict in by_frame_candidates.values():
            all_pids.update(fdict.keys())

        def _cand_xy_and_box(det: Any) -> tuple[tuple[float, float], list[float]]:
            bbox_px = _ensure_pixel_bbox(getattr(det, "bbox"), width, height)
            foot_px = getattr(det, "foot_px", None)
            if foot_px is None or len(foot_px) < 2:
                fx, fy = (0.5 * (bbox_px[0] + bbox_px[2]), bbox_px[3])
            else:
                fx, fy = float(foot_px[0]), float(foot_px[1])
            nx, ny = project_px_to_norm(
                self.calibration.homography,
                fx,
                fy,
                court_size_m=self.court_size_m,
                clamp=True,
            )
            return ((_clamp(nx, 0.02, 0.98), _clamp(ny, 0.02, 0.98)), bbox_px)

        for pid in sorted(all_pids):
            prev_xy: Optional[tuple[float, float]] = None
            prev_box: Optional[list[float]] = None
            prev_t: Optional[float] = None
            # Buffered frames for a potential sustained trajectory switch:
            # list of (fidx, t, conf, det, xy, box)
            pending_jump: list[tuple[int, float, float, Any, tuple[float, float], list[float]]] = []

            for fidx in sorted_fidxs:
                cands = by_frame_candidates.get(fidx, {}).get(pid)
                if not cands:
                    continue
                t = frame_times[fidx]

                # Pick best candidate for this frame
                if len(cands) == 1:
                    best_conf, best_det = cands[0]
                    best_xy, best_box = _cand_xy_and_box(best_det)
                elif prev_xy is None:
                    # Seed with the most dominant track (longest span, then highest conf)
                    def _seed_key(item: tuple[float, Any]) -> tuple[int, float]:
                        c_val, d_obj = item
                        tid = int(getattr(d_obj, "track_id", -1))
                        return (track_lengths.get(tid, 0), c_val)

                    best_conf, best_det = max(cands, key=_seed_key)
                    best_xy, best_box = _cand_xy_and_box(best_det)
                else:
                    best_score = float("inf")
                    best_conf, best_det = cands[0]
                    best_xy, best_box = _cand_xy_and_box(best_det)
                    for c_val, d_obj in cands:
                        c_xy, c_box = _cand_xy_and_box(d_obj)
                        d_court = math.hypot(c_xy[0] - prev_xy[0], c_xy[1] - prev_xy[1])
                        iou = self._bbox_iou(c_box, prev_box) if prev_box is not None else 0.0
                        score = d_court - 0.04 * iou - 0.005 * c_val
                        if score < best_score:
                            best_score = score
                            best_conf, best_det = c_val, d_obj
                            best_xy, best_box = c_xy, c_box

                if prev_xy is None or prev_t is None:
                    by_frame_persons.setdefault(fidx, {})[pid] = (best_conf, best_det)
                    prev_xy, prev_box, prev_t = best_xy, best_box, t
                    pending_jump = []
                    continue

                dt = max(t - prev_t, 1e-3)
                jump_d = math.hypot(best_xy[0] - prev_xy[0], best_xy[1] - prev_xy[1])
                is_teleport = (
                    (dt <= 0.12 and jump_d > cfg.player_outlier_jump_norm)
                    or (
                        dt <= 0.40
                        and jump_d > max(cfg.player_outlier_jump_norm, cfg.player_outlier_max_speed_norm_s * dt + 0.08)
                    )
                )

                if not is_teleport:
                    # Normal continuous observation: discard any transient outlier buffer
                    pending_jump = []
                    by_frame_persons.setdefault(fidx, {})[pid] = (best_conf, best_det)
                    prev_xy, prev_box, prev_t = best_xy, best_box, t
                    continue

                # Outlier/teleport candidate: check whether it forms a consistent sustained shift
                if pending_jump:
                    last_p_xy = pending_jump[-1][4]
                    if math.hypot(best_xy[0] - last_p_xy[0], best_xy[1] - last_p_xy[1]) > 0.12:
                        pending_jump = []
                pending_jump.append((fidx, t, best_conf, best_det, best_xy, best_box))

                if len(pending_jump) >= cfg.player_outlier_sustain_frames:
                    # Sustained shift (>= 4 consistent frames): commit the buffered frames
                    for pfidx, pt_val, pconf, pdet, pxy, pbox in pending_jump:
                        by_frame_persons.setdefault(pfidx, {})[pid] = (pconf, pdet)
                        prev_xy, prev_box, prev_t = pxy, pbox, pt_val
                    pending_jump = []

        return by_frame_persons

    def _stabilize_player_foot_px(
        self,
        seq: Sequence[tuple[int, float, list[float], tuple[float, float]]],
        image_width: int,
        image_height: int,
    ) -> list[tuple[float, float]]:
        """Stabilize a player's projected ground foot point across vertical jumps and lower-leg occlusions.

        Parameters
        ----------
        seq : list of ``(frame_idx, t_sec, bbox_px, raw_foot_px)`` sorted chronologically for one player.
        image_width, image_height : frame pixel dimensions.

        Returns
        -------
        Stabilized ``(foot_x, foot_y)`` per detection, keeping raw ``bbox_px`` untouched elsewhere:
        - **Case A (Vertical Jump)**: ``y1`` and ``y2`` rise together relative to grounded ``ref_y2``
          while body height stays ``>= 0.72 * ref_h`` -> anchor ``foot_y`` to ``ref_y2`` (take-off floor)
          for up to ``foot_jump_max_sec`` (1.0s) while keeping horizontal ``cx`` motion.
        - **Case B (Lower-Leg Occlusion)**: ``y2`` rises significantly while ``h < 0.84 * ref_h`` and
          head ``y1`` remains near grounded head ``ref_y2 - ref_h`` -> reconstruct ground foot from
          ``y1 + ref_h`` blended smoothly with ``ref_y2`` without shrinking ``ref_h``.
        - **Grounded / Perspective Walking**: smoothly adapts ``(ref_y2, ref_h)`` via time-aware EMA
          so genuine depth walking along the court is never frozen.
        """
        if not seq:
            return []
        cfg = self.config
        w = max(float(image_width), 1.0)
        h_img = max(float(image_height), 1.0)

        def _is_edge_truncated(box: Sequence[float]) -> bool:
            return box[0] < 0.02 * w or box[2] > 0.98 * w or box[3] > 0.985 * h_img

        # Find first full-body (non-edge-truncated) anchor index to seed ref_h cleanly
        first_full_idx: Optional[int] = None
        for idx, (_, _, box, _) in enumerate(seq):
            if not _is_edge_truncated(box) and (box[3] - box[1]) > 10.0:
                first_full_idx = idx
                break

        ref_y2: Optional[float] = None
        ref_h: Optional[float] = None
        ref_cx: Optional[float] = None
        ref_t: Optional[float] = None

        in_jump = False
        jump_start_t = 0.0
        in_leg_occ = False
        leg_occ_start_t = 0.0

        results: list[tuple[float, float]] = []

        for idx, (_, t, box, raw_foot) in enumerate(seq):
            x1, y1, x2, y2 = box
            bh = max(y2 - y1, 1.0)
            cx = 0.5 * (x1 + x2)
            edge_trunc = _is_edge_truncated(box)

            # Initialize grounded reference once first full-body detection appears
            if ref_y2 is None or ref_h is None or ref_cx is None or ref_t is None:
                if first_full_idx is not None and idx < first_full_idx:
                    results.append(raw_foot)
                    continue
                # Robust initial height from up to 3 nearby full-body detections (guards against starting occluded)
                init_hs = [bh]
                for k in range(idx + 1, min(len(seq), idx + 4)):
                    _, tk, bk, _ = seq[k]
                    if tk - t <= 0.45 and not _is_edge_truncated(bk):
                        init_hs.append(max(bk[3] - bk[1], 1.0))
                ref_h = max(bh, float(np.median(init_hs)))
                ref_y2 = y2
                ref_cx = cx
                ref_t = t
                results.append(raw_foot)
                continue

            dt = max(t - ref_t, 0.0)
            # After a long absence (> 0.8s), reset reference to avoid anchoring to stale court depth
            if dt > 0.85 and not edge_trunc:
                ref_y2 = y2
                ref_h = bh
                ref_cx = cx
                ref_t = t
                in_jump = False
                in_leg_occ = False
                results.append(raw_foot)
                continue

            ref_y1 = ref_y2 - ref_h
            dy2_up = ref_y2 - y2        # positive when box bottom rose upward
            dy1_up = ref_y1 - y1        # positive when head rose upward
            h_ratio = bh / max(ref_h, 1.0)
            dx_from_ref = abs(cx - ref_cx)

            # Edge-truncated frame: do not update grounded ref, pass raw foot cleanly
            if edge_trunc:
                results.append(raw_foot)
                continue

            # Case A: Vertical Jump (both head & feet rose rapidly with full body height)
            jump_cond = (
                dy2_up > 0.08 * ref_h
                and dy1_up > 0.06 * ref_h
                and h_ratio >= 0.72
                and (dy1_up / max(dy2_up, 1.0)) >= 0.48
                and dx_from_ref <= 2.4 * ref_h
            )
            if in_jump:
                # Stay in jump until landed (within 0.06 * ref_h) or jump timeout (1.0s) or leg occlusion starts
                landed = dy2_up <= 0.06 * ref_h
                timed_out = (t - jump_start_t) > cfg.foot_jump_max_sec
                if landed or timed_out or not jump_cond:
                    in_jump = False
            elif jump_cond:
                in_jump = True
                jump_start_t = t
                in_leg_occ = False

            if in_jump:
                # Anchor ground foot to take-off floor plane while tracking horizontal cx
                results.append((cx, _clamp(ref_y2, 0.0, h_img - 1.0)))
                ref_t = t
                continue

            # Case B: Lower-Body / Leg Occlusion (head stayed near grounded head, legs cut off)
            leg_occ_cond = (
                dy2_up > 0.08 * ref_h
                and h_ratio < 0.84
                and abs(y1 - ref_y1) < 0.14 * ref_h
                and dx_from_ref <= 2.4 * ref_h
            )
            if in_leg_occ:
                if (not leg_occ_cond) or ((t - leg_occ_start_t) > cfg.foot_leg_occ_max_sec):
                    in_leg_occ = False
            elif leg_occ_cond:
                in_leg_occ = True
                leg_occ_start_t = t

            if in_leg_occ:
                recon_y2 = min(h_img - 1.0, y1 + ref_h)
                stab_y2 = 0.65 * recon_y2 + 0.35 * ref_y2
                results.append((cx, _clamp(stab_y2, 0.0, h_img - 1.0)))
                # Track horizontal movement gently without shrinking ref_h or raising ref_y2
                alpha_x = 1.0 - math.exp(-max(dt, 1e-3) / max(cfg.foot_ref_tau_sec, 1e-3))
                ref_cx = (1.0 - alpha_x) * ref_cx + alpha_x * cx
                ref_t = t
                continue

            # Grounded frame: smoothly adapt (ref_y2, ref_h, ref_cx) via time-aware EMA
            # (tau=0.18s -> alpha~0.17 at 30fps, ~0.31 at 15fps; tracks depth walks with minimal lag)
            alpha = 1.0 - math.exp(-max(dt, 1e-3) / max(cfg.foot_ref_tau_sec, 1e-3))
            alpha = _clamp(alpha, 0.12, 0.48)
            ref_y2 = (1.0 - alpha) * ref_y2 + alpha * y2
            ref_h = (1.0 - alpha) * ref_h + alpha * bh
            ref_cx = (1.0 - alpha) * ref_cx + alpha * cx
            ref_t = t
            results.append(raw_foot)

        return results

    def _interpolate_occluded_players(
        self,
        samples: list[_FrameSample],
        players: Sequence[PlayerInfo],
        width: int,
        height: int,
    ) -> int:
        """Smoothly bridge 2D occlusion gaps and brief interior start/end delays for players.

        - Interior gaps ``<= player_occlusion_bridge_sec`` within the same game segment are
          interpolated smoothly in both 2D court ``(x, y)`` and normalized ``bbox``.
        - Players first seen within ``<= player_interior_edge_hold_sec`` of a segment start
          while well inside the camera frame (``bbox[0] > 0.06 and bbox[2] < 0.94``) — or
          last seen within ``<= player_interior_tail_hold_sec`` of a segment end while well
          inside the frame — hold their position cleanly; players entering from screen edges
          are never falsely pre-filled.
        Returns total number of interpolated player-frame entries added.
        """
        n = len(samples)
        if n == 0:
            return 0
        cfg = self.config
        w = max(float(width), 1.0)
        h = max(float(height), 1.0)

        # Partition sample indices into contiguous segments, splitting on game_id changes,
        # detected scene jump-cuts, or simultaneous >= 3-player image jumps (> 0.14 norm).
        def _is_segment_break(k: int) -> bool:
            if samples[k].game_id != samples[k - 1].game_id:
                return True
            if samples[k].is_scene_cut:
                return True
            prev_map = samples[k - 1].players_norm
            curr_map = samples[k].players_norm
            jumped = 0
            for pid_j, p_prev in prev_map.items():
                p_curr = curr_map.get(pid_j)
                if p_curr is None or len(p_prev.bbox) < 4 or len(p_curr.bbox) < 4:
                    continue
                cx_p = 0.5 * (float(p_prev.bbox[0]) + float(p_prev.bbox[2]))
                cy_p = 0.5 * (float(p_prev.bbox[1]) + float(p_prev.bbox[3]))
                cx_c = 0.5 * (float(p_curr.bbox[0]) + float(p_curr.bbox[2]))
                cy_c = 0.5 * (float(p_curr.bbox[1]) + float(p_curr.bbox[3]))
                if math.hypot(cx_c - cx_p, cy_c - cy_p) > 0.14:
                    jumped += 1
                    if jumped >= 3:
                        return True
            return False

        seg_ranges: list[tuple[int, int]] = []
        idx = 0
        while idx < n:
            end = idx
            while end + 1 < n and not _is_segment_break(end + 1):
                end += 1
            seg_ranges.append((idx, end))
            idx = end + 1

        # Collect all known player IDs preserving confirmed roster order
        seen_pids: list[str] = [p.id for p in players]
        seen_set = set(seen_pids)
        for s in samples:
            for pid in s.players_norm:
                if pid not in seen_set:
                    seen_set.add(pid)
                    seen_pids.append(pid)

        filled = 0

        def _is_interior_bbox(bbox_norm: Sequence[float]) -> bool:
            return len(bbox_norm) >= 4 and float(bbox_norm[0]) > 0.06 and float(bbox_norm[2]) < 0.94

        def _is_bridge_interior(bbox_norm: Sequence[float]) -> bool:
            return len(bbox_norm) >= 4 and float(bbox_norm[0]) > 0.04 and float(bbox_norm[2]) < 0.96

        def _store_player(k: int, pid: str, x: float, y: float, bbox_norm: list[float]) -> None:
            nonlocal filled
            clamped_bbox = [_clamp(v, 0.0, 1.0) for v in bbox_norm[:4]]
            samples[k].players_norm[pid] = FramePlayerState(
                id=pid,
                x=round(_clamp(x, 0.02, 0.98), 5),
                y=round(_clamp(y, 0.02, 0.98), 5),
                bbox=[round(v, 5) for v in clamped_bbox],
            )
            samples[k].players_px[pid] = [
                clamped_bbox[0] * w,
                clamped_bbox[1] * h,
                clamped_bbox[2] * w,
                clamped_bbox[3] * h,
            ]
            filled += 1

        for pid in seen_pids:
            for seg_lo, seg_hi in seg_ranges:
                obs = [i for i in range(seg_lo, seg_hi + 1) if pid in samples[i].players_norm]
                if not obs:
                    continue

                # 1) Interior occlusion gaps within the same continuous scene/game segment
                for i0, i1 in zip(obs, obs[1:]):
                    if i1 - i0 <= 1:
                        continue
                    dt_gap = samples[i1].t - samples[i0].t
                    if dt_gap > cfg.player_occlusion_bridge_sec:
                        continue
                    p0 = samples[i0].players_norm[pid]
                    p1 = samples[i1].players_norm[pid]
                    cx0 = 0.5 * (float(p0.bbox[0]) + float(p0.bbox[2]))
                    cy0 = 0.5 * (float(p0.bbox[1]) + float(p0.bbox[3]))
                    cx1 = 0.5 * (float(p1.bbox[0]) + float(p1.bbox[2]))
                    cy1 = 0.5 * (float(p1.bbox[1]) + float(p1.bbox[3]))
                    img_dist = math.hypot(cx1 - cx0, cy1 - cy0)
                    court_dist = math.hypot(p1.x - p0.x, p1.y - p0.y)
                    # Screen-edge guard: skip off-camera exit/re-entry unless tiny static flicker
                    if not (_is_bridge_interior(p0.bbox) and _is_bridge_interior(p1.bbox)):
                        if not (dt_gap <= 0.35 and img_dist <= 0.06):
                            continue
                    # Physical displacement & speed cap: reject impossible cross-court teleports
                    if img_dist > 0.32 or court_dist > 0.42 or (dt_gap >= 0.4 and (img_dist / max(dt_gap, 1e-6)) > 0.28):
                        continue
                    for k in range(i0 + 1, i1):
                        u = _clamp((samples[k].t - samples[i0].t) / max(dt_gap, 1e-6), 0.0, 1.0)
                        # Blend linear and smoothstep for gentle, monotonic glide through occlusion
                        s_u = 0.5 * u + 0.5 * (u * u * (3.0 - 2.0 * u))
                        ix = p0.x + (p1.x - p0.x) * s_u
                        iy = p0.y + (p1.y - p0.y) * s_u
                        ibbox = [p0.bbox[m] + (p1.bbox[m] - p0.bbox[m]) * s_u for m in range(4)]
                        _store_player(k, pid, ix, iy, ibbox)

                # 2) Leading interior hold (only if well inside camera frame and within <= hold_sec)
                i_first = obs[0]
                if i_first > seg_lo:
                    lead_gap = samples[i_first].t - samples[seg_lo].t
                    p_first = samples[i_first].players_norm[pid]
                    if lead_gap <= cfg.player_interior_edge_hold_sec and _is_interior_bbox(p_first.bbox):
                        for k in range(seg_lo, i_first):
                            _store_player(k, pid, p_first.x, p_first.y, list(p_first.bbox))

                # 3) Trailing interior hold (only if well inside camera frame and within <= tail_hold_sec)
                i_last = obs[-1]
                if i_last < seg_hi:
                    tail_gap = samples[seg_hi].t - samples[i_last].t
                    p_last = samples[i_last].players_norm[pid]
                    if tail_gap <= cfg.player_interior_tail_hold_sec and _is_interior_bbox(p_last.bbox):
                        for k in range(i_last + 1, seg_hi + 1):
                            _store_player(k, pid, p_last.x, p_last.y, list(p_last.bbox))

        return filled

    def _build_smooth_ball_telemetry(
        self,
        samples: list[_FrameSample],
        players: Sequence[PlayerInfo],
        frame_ball_state_name: list[str],
        frame_ball_owner: list[Optional[str]],
        segment_plans: list[_BallSegmentPlan],
        width: int,
        height: int,
    ) -> list[TelemetryFrame]:
        """Build 2D ball telemetry with segment-exact PASS/SHOT interpolation, unseen suppression,
        inter-possession LOOSE bridging, and velocity-capped post-smoothing.
        """
        n = len(samples)
        cfg = self.config

        # Index fallback segment plans by start_idx in case a PASS/SHOT does not end in a known anchor
        plan_by_start: dict[int, _BallSegmentPlan] = {p.start_idx: p for p in segment_plans}

        # Precompute last-seen raw ball detection timestamp per frame
        first_det_idx: Optional[int] = None
        last_det_t_at: list[Optional[float]] = [None] * n
        cur_det_t: Optional[float] = None
        for i, s in enumerate(samples):
            if s.ball_center_px is not None:
                if first_det_idx is None:
                    first_det_idx = i
                cur_det_t = s.t
            last_det_t_at[i] = cur_det_t

        # Step 1: Partition into contiguous (state, owner) runs
        # First work on mutable copies so Pass 3 can promote occluded same-owner dribble gaps
        # and inter-possession gaps cleanly without mutating caller inputs.
        st_names = list(frame_ball_state_name)
        st_owners = list(frame_ball_owner)

        def _partition_runs() -> list[tuple[int, int, str, Optional[str]]]:
            out: list[tuple[int, int, str, Optional[str]]] = []
            pos = 0
            while pos < n:
                s_val = st_names[pos]
                o_val = st_owners[pos]
                end = pos
                while end + 1 < n and st_names[end + 1] == s_val and st_owners[end + 1] == o_val:
                    end += 1
                out.append((pos, end, s_val, o_val))
                pos = end + 1
            return out

        runs = _partition_runs()

        # Step 1.5: Promote unseen/LOOSE gaps flanked by POSSESSION:
        # - Same owner P on both sides (<= same_owner_bridge_max_sec, no SHOT/RIM) -> POSSESSION P
        # - Different owners P1 -> P2 (<= diff_owner_bridge_max_sec) -> PASS P1 -> P2
        promoted_any = False
        for r_idx, (r0, r1, st, _) in enumerate(runs):
            if st != "LOOSE" or r_idx == 0 or r_idx == len(runs) - 1:
                continue
            prev_r = runs[r_idx - 1]
            next_r = runs[r_idx + 1]
            gap_dur = samples[r1].t - samples[r0].t
            if prev_r[2] == "POSSESSION" and next_r[2] == "POSSESSION":
                if prev_r[3] is not None and prev_r[3] == next_r[3] and gap_dur <= cfg.same_owner_bridge_max_sec:
                    for k in range(r0, r1 + 1):
                        st_names[k] = "POSSESSION"
                        st_owners[k] = prev_r[3]
                    promoted_any = True
                elif (
                    prev_r[3] is not None
                    and next_r[3] is not None
                    and prev_r[3] != next_r[3]
                    and gap_dur <= cfg.diff_owner_bridge_max_sec
                ):
                    for k in range(r0, r1 + 1):
                        st_names[k] = "PASS"
                        st_owners[k] = None
                    promoted_any = True

        if promoted_any:
            runs = _partition_runs()

        # Step 2: Compute exact grounded anchor coordinates for POSSESSION and RIM runs first
        ball_xyh: list[Optional[tuple[float, float, float]]] = [None] * n
        for r0, r1, st, ow in runs:
            if st == "POSSESSION" and ow is not None:
                fallback = self._rim_xy
                for k in range(r0, r1 + 1):
                    ps = samples[k].players_norm.get(ow)
                    oxy = (ps.x, ps.y) if ps is not None else fallback
                    fallback = oxy
                    ball_xyh[k] = project_ball_possession(oxy, self._rim_xy, samples[k].t)
            elif st == "RIM":
                span = max(r1 - r0, 1)
                for k in range(r0, r1 + 1):
                    prog = (k - r0) / span
                    # Gently descend height while inside rim/net
                    h_rim = 0.46 - 0.16 * prog
                    ball_xyh[k] = (
                        _clamp(self._rim_xy[0], 0.02, 0.98),
                        _clamp(self._rim_xy[1], 0.02, 0.98),
                        _clamp(h_rim, 0.18, 0.50),
                    )

        def _prev_anchor(r0: int) -> Optional[tuple[float, float]]:
            if r0 > 0 and ball_xyh[r0 - 1] is not None:
                v = ball_xyh[r0 - 1]
                assert v is not None
                return (v[0], v[1])
            return None

        def _next_anchor(r1: int) -> Optional[tuple[float, float]]:
            if r1 + 1 < n and ball_xyh[r1 + 1] is not None:
                v = ball_xyh[r1 + 1]
                assert v is not None
                return (v[0], v[1])
            return None

        # Step 3: Fill PASS and SHOT runs strictly across their FULL actual contiguous range
        for r0, r1, st, _ in runs:
            if st == "PASS":
                plan = plan_by_start.get(r0)
                start_xy = _prev_anchor(r0) or (plan.start_xy if plan else None) or self._nearest_player_ground_xy(samples[r0])
                end_xy = _next_anchor(r1) or (plan.end_xy if plan else None) or self._nearest_player_ground_xy(samples[r1]) or start_xy
                if start_xy is None:
                    start_xy = end_xy
                if start_xy is not None and end_xy is not None:
                    # Use (r1 - r0 + 2) denominator so k=r0 leaves prev_anchor smoothly and k=r1 lands right before next_anchor
                    denom = float(r1 - r0 + 2)
                    for k in range(r0, r1 + 1):
                        prog = (k - r0 + 1) / denom
                        ball_xyh[k] = interpolate_ball_pass(start_xy, end_xy, prog)
            elif st == "SHOT":
                plan = plan_by_start.get(r0)
                start_xy = _prev_anchor(r0) or (plan.start_xy if plan else None) or self._nearest_player_ground_xy(samples[r0])
                if start_xy is not None:
                    denom = float(r1 - r0 + 1)
                    for k in range(r0, r1 + 1):
                        prog = (k - r0 + 1) / denom
                        ball_xyh[k] = interpolate_ball_shot(start_xy, self._rim_xy, prog)

        # Step 4: Fill LOOSE runs (unseen -> None; short inter-anchor gap -> smooth bridge; else grounded)
        for r0, r1, st, _ in runs:
            if st != "LOOSE":
                continue

            # Never emit a phantom placeholder ball before the first ball detection in the video
            if first_det_idx is None or r1 < first_det_idx:
                continue

            run_dur = samples[r1].t - samples[r0].t
            prev_xy = _prev_anchor(r0)
            next_xy = _next_anchor(r1)

            # Case A: Short LOOSE gap between two known play anchors -> bridge smoothly (no airborne homography drift)
            if prev_xy is not None and next_xy is not None and run_dur <= cfg.loose_bridge_max_sec:
                prev_was_rim = r0 > 0 and st_names[r0 - 1] == "RIM"
                denom = float(r1 - r0 + 2)
                for k in range(r0, r1 + 1):
                    u = (k - r0 + 1) / denom
                    x = prev_xy[0] + (next_xy[0] - prev_xy[0]) * u
                    y = prev_xy[1] + (next_xy[1] - prev_xy[1]) * u
                    h = (0.34 * (1.0 - u) + 0.14 * u) if prev_was_rim else (0.16 + 0.18 * 4.0 * u * (1.0 - u))
                    ball_xyh[k] = (_clamp(x, 0.02, 0.98), _clamp(y, 0.02, 0.98), _clamp(h, 0.08, 0.45))
                continue

            # Case B: Unbridged LOOSE frames (e.g. initial entry after first detection or trailing loose ball)
            # Only emit ball when recently seen (<= ball_unseen_timeout_sec); anchor gently to nearest player.
            run_last_xy: Optional[tuple[float, float]] = prev_xy
            # If this is the opening visible LOOSE run right before a known possession, seed smoothly toward next_xy
            valid_start = max(r0, first_det_idx)
            if prev_xy is None and next_xy is not None and (samples[r1].t - samples[valid_start].t) <= cfg.loose_bridge_max_sec:
                seed_xy = self._nearest_player_ground_xy(samples[valid_start]) or next_xy
                denom = float(r1 - valid_start + 2)
                for k in range(valid_start, r1 + 1):
                    det_t = last_det_t_at[k]
                    if det_t is None or (samples[k].t - det_t) > cfg.ball_unseen_timeout_sec:
                        continue
                    u = (k - valid_start + 1) / denom
                    x = seed_xy[0] + (next_xy[0] - seed_xy[0]) * u
                    y = seed_xy[1] + (next_xy[1] - seed_xy[1]) * u
                    ball_xyh[k] = (_clamp(x, 0.02, 0.98), _clamp(y, 0.02, 0.98), 0.22)
                continue

            for k in range(valid_start, r1 + 1):
                det_t = last_det_t_at[k]
                if det_t is None or (samples[k].t - det_t) > cfg.ball_unseen_timeout_sec:
                    run_last_xy = None
                    continue
                cand_xy = self._nearest_player_ground_xy(samples[k])
                if cand_xy is None and run_last_xy is None:
                    # Fallback only if ball pixel projects cleanly inside court bounds
                    if samples[k].ball_center_px is not None:
                        rx, ry = project_px_to_norm(
                            self.calibration.homography,
                            samples[k].ball_center_px[0],
                            samples[k].ball_center_px[1],
                            court_size_m=self.court_size_m,
                            clamp=False,
                        )
                        if 0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0:
                            cand_xy = (_clamp(rx, 0.02, 0.98), _clamp(ry, 0.02, 0.98))
                if cand_xy is None and run_last_xy is None:
                    continue
                if run_last_xy is None:
                    assert cand_xy is not None
                    bx, by = cand_xy
                elif cand_xy is None:
                    bx, by = run_last_xy
                else:
                    bx = 0.30 * cand_xy[0] + 0.70 * run_last_xy[0]
                    by = 0.30 * cand_xy[1] + 0.70 * run_last_xy[1]
                run_last_xy = (_clamp(bx, 0.02, 0.98), _clamp(by, 0.02, 0.98))
                ball_xyh[k] = (run_last_xy[0], run_last_xy[1], 0.16)

        # Step 5: Assemble TelemetryFrame objects (preserving exact user-confirmed players order)
        ordered_pids = [p.id for p in players]
        ordered_set = set(ordered_pids)
        telemetry_frames: list[TelemetryFrame] = []
        for i, s in enumerate(samples):
            xyh = ball_xyh[i]
            ball_bbox_norm = (
                [round(v, 5) for v in _norm_bbox(s.ball_px, width, height)]
                if s.ball_px is not None
                else None
            )
            ball_obj: Optional[FrameBallState] = None
            if xyh is not None:
                ball_obj = FrameBallState(
                    x=round(xyh[0], 5),
                    y=round(xyh[1], 5),
                    h=round(xyh[2], 4),
                    state=st_names[i],
                    owner=st_owners[i],
                    bbox=ball_bbox_norm,
                )
            frame_players = [s.players_norm[pid] for pid in ordered_pids if pid in s.players_norm]
            for pid, ps in s.players_norm.items():
                if pid not in ordered_set:
                    frame_players.append(ps)
            telemetry_frames.append(
                TelemetryFrame(
                    t=round(s.t, 4),
                    game_id=s.game_id,
                    ball=ball_obj,
                    players=frame_players,
                )
            )

        # Step 6: Post-pass velocity-capped smoothing across contiguous non-None ball segments
        self._smooth_ball_trajectory(telemetry_frames)
        return telemetry_frames

    def _smooth_ball_trajectory(self, frames: list[TelemetryFrame]) -> None:
        """Velocity-cap and lightly smooth 2D ball trajectories across contiguous non-None runs."""
        n = len(frames)
        cfg = self.config
        i = 0
        while i < n:
            if frames[i].ball is None:
                i += 1
                continue
            j = i
            while j + 1 < n and frames[j + 1].ball is not None:
                j += 1
            if j > i:
                # 1) Velocity cap: prevents any single-frame 2D teleport
                xs = [frames[k].ball.x for k in range(i, j + 1)]  # type: ignore[union-attr]
                ys = [frames[k].ball.y for k in range(i, j + 1)]  # type: ignore[union-attr]
                hs = [frames[k].ball.h for k in range(i, j + 1)]  # type: ignore[union-attr]
                for m in range(1, len(xs)):
                    dt = max(frames[i + m].t - frames[i + m - 1].t, 1e-3)
                    max_step = min(cfg.ball_max_step_norm, max(0.015, cfg.ball_max_speed_norm_s * dt))
                    dx = xs[m] - xs[m - 1]
                    dy = ys[m] - ys[m - 1]
                    dist = math.hypot(dx, dy)
                    if dist > max_step:
                        scale = max_step / dist
                        xs[m] = _clamp(xs[m - 1] + dx * scale, 0.01, 0.99)
                        ys[m] = _clamp(ys[m - 1] + dy * scale, 0.01, 0.99)

                # 2) Light 3-tap [0.25, 0.50, 0.25] moving-average smoothing (preserves endpoints & step cap)
                sm_x = list(xs)
                sm_y = list(ys)
                sm_h = list(hs)
                for m in range(1, len(xs) - 1):
                    sm_x[m] = 0.25 * xs[m - 1] + 0.50 * xs[m] + 0.25 * xs[m + 1]
                    sm_y[m] = 0.25 * ys[m - 1] + 0.50 * ys[m] + 0.25 * ys[m + 1]
                    sm_h[m] = 0.25 * hs[m - 1] + 0.50 * hs[m] + 0.25 * hs[m + 1]

                for m in range(len(xs)):
                    b = frames[i + m].ball
                    assert b is not None
                    b.x = round(_clamp(sm_x[m], 0.01, 0.99), 5)
                    b.y = round(_clamp(sm_y[m], 0.01, 0.99), 5)
                    b.h = round(_clamp(sm_h[m], 0.0, 1.0), 4)
            i = j + 1

    # -- Layer 1 & Layer 2: Rim-Anchored Backward Possession Attribution ---

    def _detect_rim_anchors(self, samples: list[_FrameSample]) -> list[_RimAnchor]:
        """Scan cleaned ball trajectory directly for genuine rim interaction episodes (MADE / MISSED).

        Uses each frame's live ``sample.rim_bbox`` (supporting tripod/zoom drift), operates
        independently of forward-state ``SHOT`` transitions, and confirms occluded swishes
        via sustained high ``net_flow`` surges when a player's head blocks the net exit.
        """
        n = len(samples)
        if n == 0:
            return []

        cfg = self.config

        # Collect raw rim-activity hits: (frame_idx, crossed_downward, score_conf)
        hits: list[tuple[int, bool, float]] = []
        prev_valid_idx: Optional[int] = None
        for i, s in enumerate(samples):
            pt = s.ball_center_px
            if pt is None:
                continue
            in_core = self._in_rim_core(pt, s.rim_bbox)
            crossed = False
            score_conf = 0.0
            if prev_valid_idx is not None:
                crossed, score_conf = self._crossed_rim_downward(samples, prev_valid_idx, i)
            if in_core or crossed:
                hits.append((i, crossed, score_conf))
            prev_valid_idx = i

        anchors: list[_RimAnchor] = []
        if not hits:
            self._augment_net_exit_drop_anchors(samples, anchors)
            return anchors

        # Group hits into rim episodes (merging rim rolls + brief occlusion gaps <= min_rim_anchor_gap_sec
        # unless a player clearly handled the ball below the rim in between, e.g. offensive rebound + putback).
        raw_episodes: list[list[tuple[int, bool, float]]] = [[hits[0]]]
        for h in hits[1:]:
            prev_i = raw_episodes[-1][-1][0]
            cur_i = h[0]
            dt_gap = samples[cur_i].t - samples[prev_i].t
            should_split = dt_gap > cfg.min_rim_anchor_gap_sec
            if not should_split and dt_gap > 0.70:
                for k in range(prev_i + 1, cur_i):
                    pk = samples[k].ball_center_px
                    if pk is not None:
                        _, ry1_k, _, ry2_k = self._resolve_rim_bbox(samples[k].rim_bbox)
                        rh_k = max(ry2_k - ry1_k, 6.0)
                        if pk[1] > ry2_k + max(0.35 * rh_k, 20.0):
                            if self._detect_candidate_owner(samples[k]) is not None:
                                should_split = True
                                break
            if should_split:
                raw_episodes.append([h])
            else:
                raw_episodes[-1].append(h)

        # Split long rim episodes (> 1.0s) when the ball drops below the rim cylinder for >= 3 frames
        # and then rises back upward (vy < -40 px/s for >= 2 frames) before scoring (miss -> putback).
        episodes: list[tuple[list[tuple[int, bool, float]], bool]] = []
        for ep in raw_episodes:
            episodes.extend(self._split_putback_episode(samples, ep))

        last_made_t = -1e9

        for ep, forced_missed in episodes:
            i_enter = ep[0][0]
            i_exit = ep[-1][0]
            made_hits = [h for h in ep if h[1]]
            if made_hits and not forced_missed:
                best_hit = max(made_hits, key=lambda h: (h[2], -h[0]))
                i_score = best_hit[0]
                t_score = samples[i_score].t
                if (t_score - last_made_t) < cfg.min_rim_anchor_gap_sec:
                    continue
                last_made_t = t_score
                # When a fast shot crosses a thin rim in 1 step (i_enter == i_score), anchor
                # i_enter one frame earlier at the rim-approach frame so shot flight ends at the rim.
                eff_enter = max(0, i_score - 1) if i_enter == i_score and i_score > 0 else i_enter
                anchors.append(
                    _RimAnchor(
                        i_enter=eff_enter,
                        i_exit=max(i_exit, i_score),
                        i_score=i_score,
                        outcome="MADE",
                        confidence=best_hit[2],
                    )
                )
                continue

            # Reject post-made bounces / inbound activity within < post_made_miss_suppress_sec
            if (samples[i_enter].t - last_made_t) < cfg.post_made_miss_suppress_sec:
                continue

            # Net-Swish Occlusion Confirmation: when the ball enters the rim X-cylinder from
            # above/rim-top and then disappears behind a player's head or jumps to a distractor
            # while net_flow surges strongly (>= 1.35 peak & >= 4 frames >= 0.70) without bouncing
            # high upward above the rim, confirm as MADE.
            ep_rim = self._resolve_rim_bbox(samples[i_enter].rim_bbox)
            rx1_e, ry1_e, rx2_e, ry2_e = ep_rim
            rw_e = max(rx2_e - rx1_e, 12.0)
            rh_e = max(ry2_e - ry1_e, 6.0)
            rim_plane_e = 0.5 * (ry1_e + ry2_e)

            entered_rim_cyl = False
            arrived_from_top = False
            last_cyl_idx = i_enter
            for h_idx, _, _ in ep:
                hp = samples[h_idx].ball_center_px
                if hp is None:
                    continue
                r_h = self._resolve_rim_bbox(samples[h_idx].rim_bbox)
                rw_h = max(r_h[2] - r_h[0], 12.0)
                rh_h = max(r_h[3] - r_h[1], 6.0)
                if (r_h[0] - 0.35 * rw_h) <= hp[0] <= (r_h[2] + 0.35 * rw_h) and (
                    r_h[1] - 0.15 * rh_h
                ) <= hp[1] <= (r_h[3] + 0.20 * rh_h):
                    entered_rim_cyl = True
                    last_cyl_idx = h_idx
                    if hp[1] <= r_h[1] + 0.55 * rh_h:
                        arrived_from_top = True
            if not arrived_from_top:
                for k in range(max(0, i_enter - 4), i_enter + 1):
                    pk = samples[k].ball_center_px
                    if pk is not None and pk[1] <= ry1_e + 0.35 * rh_e:
                        arrived_from_top = True
                        break

            # Compute vertical motion across rim entry so an ascending missed shot flying straight UP
            # past the rim never gets falsely promoted to MADE by Net-Swish Occlusion Confirmation.
            ep_pts = [
                samples[h_idx].ball_center_px
                for h_idx, _, _ in ep
                if samples[h_idx].ball_center_px is not None
            ]
            entry_vys: list[float] = []
            prev_ep_pt: Optional[tuple[float, float]] = None
            prev_ep_t = 0.0
            for k in range(max(0, i_enter - 2), min(n, i_exit + 1)):
                pk = samples[k].ball_center_px
                if pk is None:
                    continue
                if prev_ep_pt is not None:
                    dt_e = samples[k].t - prev_ep_t
                    if 1e-4 < dt_e <= 0.45:
                        entry_vys.append((pk[1] - prev_ep_pt[1]) / dt_e)
                prev_ep_pt = pk
                prev_ep_t = samples[k].t
            ascending_entry = (
                len(ep_pts) >= 2
                and (ep_pts[-1][1] - ep_pts[0][1]) <= -30.0
                and not any(vy > 25.0 for vy in entry_vys)
            ) or (bool(entry_vys) and all(vy < -30.0 for vy in entry_vys))

            if (not forced_missed) and (not ascending_entry) and entered_rim_cyl and arrived_from_top:
                t_flow_end = samples[i_exit].t + cfg.swish_occlusion_lookahead_sec
                max_flow_swish = 0.0
                peak_flow_idx = last_cyl_idx
                high_flow_count = 0
                for k in range(i_enter, n):
                    if samples[k].t > t_flow_end:
                        break
                    fl = samples[k].net_flow
                    if fl >= 0.70:
                        high_flow_count += 1
                    if fl > max_flow_swish:
                        max_flow_swish = fl
                        peak_flow_idx = k

                if (
                    max_flow_swish >= cfg.swish_occlusion_min_flow
                    and high_flow_count >= cfg.swish_occlusion_min_frames
                ):
                    bounced_high_up = False
                    went_missing = False
                    jumped_away = False
                    dropped_below_plane = False
                    prev_p = samples[last_cyl_idx].ball_center_px
                    t_post_end = samples[i_exit].t + min(cfg.swish_occlusion_lookahead_sec, 0.50)

                    for k in range(last_cyl_idx, n):
                        if samples[k].t > t_post_end:
                            break
                        pk = samples[k].ball_center_px
                        if pk is None:
                            if k > last_cyl_idx:
                                went_missing = True
                            continue
                        if pk[1] >= rim_plane_e:
                            dropped_below_plane = True
                        if k > last_cyl_idx and prev_p is not None:
                            step_px = math.hypot(pk[0] - prev_p[0], pk[1] - prev_p[1])
                            if step_px > 150.0:
                                jumped_away = True
                                break
                            r_k = self._resolve_rim_bbox(samples[k].rim_bbox)
                            rh_k = max(r_k[3] - r_k[1], 6.0)
                            if pk[1] < r_k[1] - 0.35 * rh_k and pk[1] < prev_p[1] - 4.0:
                                bounced_high_up = True
                                break
                        prev_p = pk

                    if (not bounced_high_up) and (went_missing or jumped_away or dropped_below_plane):
                        t_score = samples[peak_flow_idx].t
                        if (t_score - last_made_t) >= cfg.min_rim_anchor_gap_sec:
                            last_made_t = t_score
                            anchors.append(
                                _RimAnchor(
                                    i_enter=i_enter,
                                    i_exit=max(i_exit, peak_flow_idx),
                                    i_score=peak_flow_idx,
                                    outcome="MADE",
                                    confidence=0.86,
                                )
                            )
                            continue

            # No clean downward crossing or occluded swish: verify genuine MISSED rim interaction
            # (rejecting unobstructed ascending-past-backboard transits).
            win_pts: list[tuple[float, float, float]] = []
            lo = max(0, i_enter - 2)
            hi = min(n, i_exit + 4)
            peak_flow = 0.0
            for k in range(lo, hi):
                peak_flow = max(peak_flow, samples[k].net_flow)
                pk = samples[k].ball_center_px
                if pk is not None:
                    win_pts.append((pk[0], pk[1], samples[k].t))

            vxs: list[float] = []
            vys: list[float] = []
            for p0, p1 in zip(win_pts, win_pts[1:]):
                dt = p1[2] - p0[2]
                if 1e-4 < dt <= 0.45:
                    vxs.append((p1[0] - p0[0]) / dt)
                    vys.append((p1[1] - p0[1]) / dt)

            purely_ascending = bool(vys) and all(vy < -30.0 for vy in vys)
            if purely_ascending and not forced_missed:
                continue

            hit_tight_rim = any(
                samples[h_idx].ball_center_px is not None
                and self._in_tight_rim_hit_zone(samples[h_idx].ball_center_px, samples[h_idx].rim_bbox)
                for h_idx, _, _ in ep
            )
            had_flow = peak_flow >= 0.25
            had_vy_turn = False
            for a, b in zip(vys, vys[1:]):
                if (a >= -20.0 and b < -20.0) or (a < -25.0 and b > 25.0):
                    had_vy_turn = True
                    break
            had_vx_deflect = any(abs(b - a) >= 60.0 for a, b in zip(vxs, vxs[1:]))

            # Reject purely horizontal bullet passes flying straight across in front of the hoop
            # (e.g. vx ~ -1150..-1615 px/s with 1px y-jitter, net_flow triggered by the ball itself).
            if (not forced_missed) and self._is_horizontal_passby_velocities(vxs, vys):
                continue

            # Require genuine tight-rim contact plus flow or velocity turn/deflection;
            # never emit a phantom MISSED anchor from a pass lingering beside the rim.
            if forced_missed or (hit_tight_rim and (had_flow or had_vy_turn or had_vx_deflect)):
                anchors.append(
                    _RimAnchor(
                        i_enter=i_enter,
                        i_exit=i_exit,
                        i_score=None,
                        outcome="MISSED",
                        confidence=0.80,
                    )
                )

        # Secondary check: Net-Exit Drop Confirmation for shots that had a brief distractor detour
        # at rim entry and then emerged cleanly inside the net-exit corridor falling straight down.
        self._augment_net_exit_drop_anchors(samples, anchors)
        return anchors

    @staticmethod
    def _is_horizontal_passby_velocities(vxs: Sequence[float], vys: Sequence[float]) -> bool:
        """True when ball velocity samples describe a fast, purely horizontal cross-court pass
        (same vx sign, median |vx| >= 450 px/s and >= 3.0 * median |vy|, with no real vertical
        rim bounce >= 120 px/s — ignoring 1-pixel +/-25 px/s detection jitter)."""
        if not vxs or not vys:
            return False
        same_vx_sign = all(vx > 0.0 for vx in vxs) or all(vx < 0.0 for vx in vxs)
        if not same_vx_sign:
            return False
        med_abs_vx = float(np.median([abs(vx) for vx in vxs]))
        med_abs_vy = float(np.median([abs(vy) for vy in vys]))
        if not (med_abs_vx >= 450.0 and med_abs_vx >= 3.0 * max(med_abs_vy, 1.0)):
            return False
        for a, b in zip(vys, vys[1:]):
            if (a >= 80.0 and b <= -120.0) or (a <= -120.0 and b >= 80.0):
                return False
        return True

    def _is_horizontal_passby_span(self, samples: list[_FrameSample], lo: int, hi: int) -> bool:
        """Check whether ball motion across ``samples[lo:hi]`` is a purely horizontal bullet pass
        with no genuine vertical rim bounce."""
        pts: list[tuple[float, float, float]] = []
        for k in range(max(0, lo), min(len(samples), hi)):
            pk = samples[k].ball_center_px
            if pk is not None:
                pts.append((pk[0], pk[1], samples[k].t))
        vxs: list[float] = []
        vys: list[float] = []
        for p0, p1 in zip(pts, pts[1:]):
            dt = p1[2] - p0[2]
            if 1e-4 < dt <= 0.45:
                vxs.append((p1[0] - p0[0]) / dt)
                vys.append((p1[1] - p0[1]) / dt)
        return self._is_horizontal_passby_velocities(vxs, vys)

    def _split_putback_episode(
        self,
        samples: list[_FrameSample],
        ep: list[tuple[int, bool, float]],
    ) -> list[tuple[list[tuple[int, bool, float]], bool]]:
        """Split a long (> 1.0s) rim episode into ``[(miss_ep, True), (putback_ep, False)]``
        whenever the ball drops below the rim cylinder for >= 3 frames and then rises back upward
        (``vy < -40 px/s`` for >= 2 consecutive valid steps) before re-entering the rim."""
        if len(ep) < 2:
            return [(ep, False)]
        if (samples[ep[-1][0]].t - samples[ep[0][0]].t) <= 1.0:
            return [(ep, False)]

        below_count = 0
        rise_count = 0
        rise_start_idx: Optional[int] = None
        prev_pt: Optional[tuple[float, float]] = None
        prev_t = 0.0

        for f in range(ep[0][0], ep[-1][0] + 1):
            pt = samples[f].ball_center_px
            if pt is None:
                continue
            _, ry1_f, _, ry2_f = self._resolve_rim_bbox(samples[f].rim_bbox)
            rh_f = max(ry2_f - ry1_f, 6.0)
            if f > ep[0][0] and pt[1] > ry2_f + max(0.25 * rh_f, 8.0):
                below_count += 1

            if below_count >= 3 and prev_pt is not None:
                dt = samples[f].t - prev_t
                if 1e-4 < dt <= 0.35:
                    vy = (pt[1] - prev_pt[1]) / dt
                    if vy < -40.0:
                        if rise_count == 0:
                            rise_start_idx = f
                        rise_count += 1
                    elif rise_count < 2:
                        rise_count = 0
                        rise_start_idx = None

            if below_count >= 3 and rise_count >= 2 and rise_start_idx is not None:
                pre_ep = [h for h in ep if h[0] < rise_start_idx]
                post_ep = [h for h in ep if h[0] >= rise_start_idx]
                if pre_ep and post_ep and not any(h[1] for h in pre_ep):
                    return [(pre_ep, True)] + self._split_putback_episode(samples, post_ep)

            prev_pt = pt
            prev_t = samples[f].t

        return [(ep, False)]

    def _augment_net_exit_drop_anchors(
        self,
        samples: list[_FrameSample],
        anchors: list[_RimAnchor],
    ) -> None:
        """Detect high-confidence strictly-vertical net-exit drops confirmed by net optical flow
        for windows not already covered by a confirmed MADE anchor.
        """
        n = len(samples)
        if n < 5:
            return
        cfg = self.config

        def _near_existing_made(t_val: float) -> bool:
            for a in anchors:
                if a.outcome == "MADE":
                    t_m = samples[a.i_score if a.i_score is not None else a.i_enter].t
                    if abs(t_val - t_m) < cfg.score_cooldown_sec:
                        return True
            return False

        i = 0
        added: list[_RimAnchor] = []
        while i < n:
            s = samples[i]
            pt = s.ball_center_px
            if pt is None or s.ball_interpolated or s.ball_conf < cfg.net_exit_min_conf:
                i += 1
                continue
            if _near_existing_made(s.t):
                i += 1
                continue

            rx1, ry1, rx2, ry2 = self._resolve_rim_bbox(s.rim_bbox)
            rw = max(rx2 - rx1, 12.0)
            rh = max(ry2 - ry1, 6.0)
            in_x_corr = (rx1 - 0.30 * rw) <= pt[0] <= (rx2 + 0.30 * rw)
            in_y_corr = ry1 <= pt[1] <= (ry2 + 1.45 * rh)
            if not (in_x_corr and in_y_corr):
                i += 1
                continue

            # Collect consecutive non-interpolated downward frames within <= net_exit_max_dur_sec
            run: list[int] = [i]
            prev_pt = pt
            for k in range(i + 1, n):
                if (samples[k].t - s.t) > cfg.net_exit_max_dur_sec:
                    break
                pk = samples[k].ball_center_px
                if pk is None or samples[k].ball_interpolated:
                    break
                if math.hypot(pk[0] - prev_pt[0], pk[1] - prev_pt[1]) > 90.0:
                    break
                if pk[1] < prev_pt[1] - 3.0:
                    break
                run.append(k)
                prev_pt = pk

            if len(run) < (1 + cfg.net_exit_min_follow_frames):
                i += 1
                continue

            p_start = samples[run[0]].ball_center_px
            p_end = samples[run[-1]].ball_center_px
            assert p_start is not None and p_end is not None
            total_dy = p_end[1] - p_start[1]
            total_dx = abs(p_end[0] - p_start[0])
            peak_conf = max(samples[m].ball_conf for m in run)
            down_steps = sum(
                1
                for a_idx, b_idx in zip(run, run[1:])
                if (samples[b_idx].ball_center_px[1] - samples[a_idx].ball_center_px[1]) >= 3.0  # type: ignore[index]
            )
            majority_down = down_steps > 0.5 * (len(run) - 1)

            if not (
                total_dy >= cfg.net_exit_min_dy_px
                and (total_dy / max(total_dx, 1.0)) >= cfg.net_exit_min_vertical_ratio
                and peak_conf >= cfg.net_exit_peak_conf
                and majority_down
            ):
                i += 1
                continue

            # Simultaneous net motion confirmation within [t_start - 0.35s .. t_start + 0.25s]
            t_start = s.t
            max_flow = 0.0
            for k in range(n):
                tk = samples[k].t
                if tk < t_start - 0.35:
                    continue
                if tk > t_start + 0.25:
                    break
                if samples[k].net_flow > max_flow:
                    max_flow = samples[k].net_flow

            if max_flow < cfg.net_exit_min_flow:
                i += 1
                continue

            new_anchor = _RimAnchor(
                i_enter=i,
                i_exit=run[-1],
                i_score=i,
                outcome="MADE",
                confidence=0.88,
            )
            anchors.append(new_anchor)
            added.append(new_anchor)
            i = run[-1] + 1

        if added:
            # Remove any MISSED anchors overlapping or within post_made_miss_suppress_sec after new MADE anchors
            made_times = [
                samples[a.i_score if a.i_score is not None else a.i_enter].t
                for a in anchors
                if a.outcome == "MADE"
            ]
            filtered: list[_RimAnchor] = []
            for a in anchors:
                if a.outcome == "MISSED":
                    t_ent = samples[a.i_enter].t
                    t_ex = samples[a.i_exit].t
                    if any(
                        (-1.20 <= (t_ent - tm) < cfg.post_made_miss_suppress_sec)
                        or (-1.20 <= (t_ex - tm) < cfg.post_made_miss_suppress_sec)
                        for tm in made_times
                    ):
                        continue
                filtered.append(a)
            filtered.sort(key=lambda a: a.i_enter)
            anchors[:] = filtered

    def _detect_release_candidate(
        self,
        samples: list[_FrameSample],
        idx: int,
    ) -> Optional[tuple[str, float]]:
        """Detect player in upper-body / raised-hands shot-release proximity at frame ``idx``."""
        s = samples[idx]
        if s.ball_center_px is None or not s.players_px:
            return None
        bcx, bcy = s.ball_center_px
        # Find next valid ball point (for backward trajectory alignment cue)
        next_pt: Optional[tuple[float, float]] = None
        for k in range(idx + 1, min(len(samples), idx + 4)):
            if samples[k].ball_center_px is not None:
                next_pt = samples[k].ball_center_px
                break

        best_pid: Optional[str] = None
        best_score = float("inf")
        for pid, pbox in s.players_px.items():
            x1, y1, x2, y2 = pbox
            pw = max(x2 - x1, 1e-4)
            ph = max(y2 - y1, 1e-4)
            # Reject foreground runners far closer to camera than the ball in 3D depth
            if not self._passes_depth_scale_gate(s.ball_px, ph):
                continue
            # Upper 72% of body + raised shooting hands above head (up to 0.42*ph above y1)
            if bcy < y1 - 0.42 * ph or bcy > y1 + 0.72 * ph:
                continue
            cx = 0.5 * (x1 + x2)
            if abs(bcx - cx) > max(0.85 * pw, 0.55 * ph):
                continue

            hand_y = y1 + 0.22 * ph
            img_norm = math.hypot(bcx - cx, bcy - hand_y) / ph

            court_norm = img_norm
            p_norm = s.players_norm.get(pid)
            if p_norm is not None:
                try:
                    rx, ry = project_px_to_norm(
                        self.calibration.homography,
                        bcx,
                        max(bcy, y2),
                        court_size_m=self.court_size_m,
                        clamp=False,
                    )
                    if -0.15 <= rx <= 1.15 and -0.15 <= ry <= 1.15:
                        dx_m = (_clamp(rx, 0.0, 1.0) - p_norm.x) * self.court_size_m[0]
                        dy_m = (_clamp(ry, 0.0, 1.0) - p_norm.y) * self.court_size_m[1]
                        court_norm = min(math.hypot(dx_m, dy_m) / max(self.config.possession_court_scale_m, 1e-4), 1.8)
                except Exception:
                    pass

            score = 0.78 * img_norm + 0.22 * court_norm

            # Jumping / rising shooting motion bonus (head y1 rising vs 2-4 frames earlier)
            for back in range(2, 5):
                if idx - back >= 0 and pid in samples[idx - back].players_px:
                    prev_y1 = samples[idx - back].players_px[pid][1]
                    if prev_y1 - y1 >= 0.04 * ph:
                        score -= 0.06
                    break

            # Trajectory alignment bonus: ball moving away from player's torso toward rim
            if next_pt is not None:
                vx_b = next_pt[0] - bcx
                vy_b = next_pt[1] - bcy
                if vy_b < -2.0 and (vx_b * (bcx - cx) + vy_b * (bcy - (y1 + 0.45 * ph))) > 0.0:
                    score -= 0.04

            if score <= 0.72 and score < best_score:
                best_score = score
                best_pid = pid

        return (best_pid, best_score) if best_pid is not None else None

    def _local_ball_velocity(
        self,
        samples: list[_FrameSample],
        idx: int,
        direction: int,
    ) -> Optional[tuple[float, float]]:
        """Estimate local ball velocity (px/s) entering (``direction=-1``) or leaving
        (``direction=+1``) frame ``idx``, preferring a 2-frame baseline to damp jitter."""
        p_idx = samples[idx].ball_center_px
        if p_idx is None:
            return None
        t_idx = samples[idx].t
        n = len(samples)
        for step in (2, 3, 1):
            j = idx + direction * step
            if 0 <= j < n:
                p_j = samples[j].ball_center_px
                if p_j is None:
                    continue
                dt = (samples[j].t - t_idx) if direction > 0 else (t_idx - samples[j].t)
                if 1e-4 < dt <= 0.30:
                    if direction > 0:
                        return ((p_j[0] - p_idx[0]) / dt, (p_j[1] - p_idx[1]) / dt)
                    return ((p_idx[0] - p_j[0]) / dt, (p_idx[1] - p_j[1]) / dt)
        return None

    def _is_ballistic_flyover(
        self,
        samples: list[_FrameSample],
        k: int,
        cand_pid: str,
        touch_indices: Sequence[int],
        attached_touch: bool,
        touch_span: float,
    ) -> tuple[bool, float, float]:
        """Detect an unperturbed fast airborne shot/pass flying straight over a bystander.

        Measures incoming velocity at ``in_idx = min(touch_indices)`` for brief ``<= 2``-frame
        touches (avoiding self-measurement inside a 2-frame jumping release) and at ``k`` for
        ``>= 3``-frame catch-and-shoots (preserving catch deceleration before release), while
        measuring outgoing velocity leaving ``k``. Returns ``(is_flyover, speed_in, speed_out)``.
        """
        in_idx = min(touch_indices) if (touch_indices and len(touch_indices) <= 2) else k
        v_in = self._local_ball_velocity(samples, in_idx, -1)
        v_out = self._local_ball_velocity(samples, k, +1)
        speed_in = math.hypot(v_in[0], v_in[1]) if v_in is not None else 0.0
        speed_out = math.hypot(v_out[0], v_out[1]) if v_out is not None else 0.0

        # If the ball emerged directly from an occlusion/switch gap at in_idx, it is not
        # a continuous airborne ballistic flyover.
        if in_idx > 0 and samples[in_idx - 1].ball_center_px is None:
            return (False, speed_in, speed_out)

        if v_in is None or v_out is None or speed_in < 170.0 or speed_out <= 1e-3:
            return (False, speed_in, speed_out)

        cos_sim = (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / (speed_in * speed_out)
        speed_consistent = abs(speed_out - speed_in) <= 0.48 * speed_in
        if cos_sim < 0.70 or not speed_consistent:
            return (False, speed_in, speed_out)

        if attached_touch:
            pbox = samples[k].players_px.get(cand_pid)
            pt = samples[k].ball_center_px
            if pbox is not None and pt is not None:
                ph = max(pbox[3] - pbox[1], 1e-4)
                # Never reject a genuinely attached shooter holding/releasing at body/head height;
                # only reject when the ball is super-high strictly above the player's head.
                if pt[1] >= pbox[1] - 0.15 * ph:
                    return (False, speed_in, speed_out)
            else:
                return (False, speed_in, speed_out)

        return (True, speed_in, speed_out)

    def _trace_shot_origin_ray(
        self,
        samples: list[_FrameSample],
        arc_start_idx: int,
        arc_indices: Sequence[int],
    ) -> Optional[tuple[str, int]]:
        """Back-project a clean rising jump-shot arc across a pre-shot teleport/gap discontinuity
        to recover the true shooter's raised hands.

        Returns ``(player_id, release_frame_idx)`` if the best normalized hand distance is
        ``<= 0.65``, else ``None``.
        """
        n = len(samples)
        clean = [
            idx
            for idx in arc_indices
            if 0 <= idx < n
            and samples[idx].ball_center_px is not None
            and not samples[idx].ball_interpolated
            and samples[idx].ball_conf >= 0.45
        ]
        if len(clean) < 3:
            return None
        arc_start_idx = clean[0]
        p0 = samples[arc_start_idx].ball_center_px
        if p0 is None:
            return None
        x0, y0 = p0
        t0 = samples[arc_start_idx].t

        # Estimate initial launch velocity (vx, vy) from the first 2-4 clean airborne frames
        vx: Optional[float] = None
        vy: Optional[float] = None
        for m in (min(3, len(clean) - 1), min(2, len(clean) - 1), 1):
            k_m = clean[m]
            dt_v = samples[k_m].t - t0
            p_m = samples[k_m].ball_center_px
            if p_m is not None and 0.03 <= dt_v <= 0.20:
                vx = (p_m[0] - x0) / dt_v
                vy = (p_m[1] - y0) / dt_v
                break
        if vx is None or vy is None:
            return None

        speed = math.hypot(vx, vy)
        if vy > -100.0 or speed < 140.0 or speed > 1100.0:
            return None

        ball_px_0 = samples[arc_start_idx].ball_px
        best_score = float("inf")
        best_hand_dist = float("inf")
        best_pid: Optional[str] = None
        best_j = arc_start_idx

        for dt in (0.03, 0.06, 0.10, 0.14, 0.18, 0.24, 0.30, 0.38):
            t_target = t0 - dt
            if t_target < samples[0].t - 0.15:
                break
            px = x0 - vx * dt
            py = y0 - vy * dt + 0.5 * 850.0 * (dt * dt)

            # Find sample index closest in time to t_target at or before arc_start_idx
            j_base = arc_start_idx
            while j_base > 0 and samples[j_base].t > t_target:
                j_base -= 1
            if j_base + 1 <= arc_start_idx and abs(samples[j_base + 1].t - t_target) < abs(samples[j_base].t - t_target):
                j_base += 1

            lo_j = max(0, j_base - 3)
            hi_j = min(arc_start_idx, j_base + 3)
            for j in range(lo_j, hi_j + 1):
                if abs(samples[j].t - t_target) > 0.15:
                    continue
                for pid, pbox in samples[j].players_px.items():
                    x1, y1, x2, y2 = pbox
                    pw = max(x2 - x1, 1e-4)
                    ph = max(y2 - y1, 1e-4)
                    if not self._passes_depth_scale_gate(ball_px_0, ph):
                        continue
                    if py < y1 - 0.38 * ph or py > y1 + 0.72 * ph:
                        continue
                    cx = 0.5 * (x1 + x2)
                    if abs(px - cx) > max(0.85 * pw, 0.55 * ph):
                        continue
                    hand_dist = math.hypot(px - cx, py - (y1 + 0.18 * ph)) / ph
                    if hand_dist > 0.65:
                        continue
                    jump_bonus = 0.0
                    for back_j in range(2, 7):
                        if j - back_j >= 0 and pid in samples[j - back_j].players_px:
                            prev_y1 = samples[j - back_j].players_px[pid][1]
                            if (prev_y1 - y1) >= 0.08 * ph:
                                jump_bonus = 0.12
                                break
                    score = hand_dist + 0.90 * dt - jump_bonus
                    if score < best_score:
                        best_score = score
                        best_hand_dist = hand_dist
                        best_pid = pid
                        best_j = j

        if best_pid is not None and best_hand_dist <= 0.65:
            return (best_pid, best_j)
        return None

    def _trace_shot_release_backward(
        self,
        samples: list[_FrameSample],
        raw_owners: list[Optional[str]],
        anchor: _RimAnchor,
        t_win_start: float,
    ) -> Optional[tuple[str, int, tuple[float, float]]]:
        """Walk backward from ``anchor.i_enter`` to find the true shot-release player & frame.

        Supports quick catch-and-layup / tip-in finishes (>= ``quick_finish_min_touch_sec``)
        while ignoring unobstructed airborne flight frames and ballistic flyovers past bystanders.
        """
        cfg = self.config
        t_rim_start = samples[anchor.i_enter].t
        t_search_start = max(t_win_start, t_rim_start - cfg.shot_lookahead_sec)
        rx1, ry1, rx2, ry2 = self._rim_bbox

        def _player_ground_xy(idx: int, pid: str) -> tuple[float, float]:
            if pid in samples[idx].players_norm:
                ps = samples[idx].players_norm[pid]
                return (ps.x, ps.y)
            for off in range(1, 6):
                for j in (idx - off, idx + off):
                    if 0 <= j < len(samples) and pid in samples[j].players_norm:
                        ps = samples[j].players_norm[pid]
                        return (ps.x, ps.y)
            return self._rim_xy

        # Step 1: Primary backward scan from anchor.i_enter down to t_search_start
        start_k = min(anchor.i_enter, len(samples) - 1)
        clean_arc: list[int] = []  # descending clean airborne frames (clean_arc[-1] = earliest so far)
        for k in range(start_k, -1, -1):
            if samples[k].t < t_search_start:
                break
            pt = samples[k].ball_center_px
            if pt is None:
                continue

            # Before stepping across a genuine 1-2 frame teleport discontinuity (>= 180px in <= 0.08s)
            # out of a clean rising shot arc, try ballistic shot-origin ray back-projection.
            if len(clean_arc) >= 3:
                arc_start_idx = clean_arc[-1]
                arc_pt = samples[arc_start_idx].ball_center_px
                if arc_pt is not None:
                    dt_arc_gap = samples[arc_start_idx].t - samples[k].t
                    dist_arc_step = math.hypot(arc_pt[0] - pt[0], arc_pt[1] - pt[1])
                    if dt_arc_gap <= 0.08 and dist_arc_step >= 180.0:
                        ray_hit = self._trace_shot_origin_ray(samples, arc_start_idx, list(reversed(clean_arc)))
                        if ray_hit is not None:
                            ray_pid, ray_idx = ray_hit
                            return (ray_pid, ray_idx, _player_ground_xy(ray_idx, ray_pid))
                        clean_arc = []

            # Skip frames already descending inside rim core (not a shot release)
            if self._in_rim_core(pt, samples[k].rim_bbox) and k > 0:
                prev_pt = samples[k - 1].ball_center_px
                if prev_pt is not None and pt[1] >= prev_pt[1]:
                    continue

            if not samples[k].ball_interpolated and samples[k].ball_conf >= 0.45:
                clean_arc.append(k)

            rel = self._detect_release_candidate(samples, k)
            owner_k = raw_owners[k]
            cand_pid: Optional[str] = None
            cand_score = 1.0
            if rel is not None:
                cand_pid, cand_score = rel
            elif owner_k is not None:
                cand_pid, cand_score = owner_k, 0.50

            if cand_pid is None:
                continue

            # Confirm quick finish (>= quick_finish_min_touch_sec or >= 2 touching frames with
            # attachment/possession continuity) while rejecting passing bystander intersections.
            touch_indices: list[int] = [k]
            for back in range(k - 1, max(-1, k - 8), -1):
                if samples[k].t - samples[back].t > 0.30:
                    break
                r_b = self._detect_release_candidate(samples, back)
                if raw_owners[back] == cand_pid or (r_b is not None and r_b[0] == cand_pid):
                    touch_indices.append(back)
                elif samples[back].ball_center_px is not None:
                    break

            dt_frame = (samples[k].t - samples[k - 1].t) if k > 0 else 0.067
            touch_span = (samples[k].t - samples[touch_indices[-1]].t) + dt_frame
            attached_touch = any(self._ball_attached(samples, j, cand_pid) for j in touch_indices)

            # Ballistic Anti-Flyover Guard + Teleport-Distractor Guard:
            # reject fast airborne flyovers, unattached high-speed distractor detours,
            # and extreme single-step teleport jumps (no real shot accelerates to >=1500 px/s).
            k_entry = min(touch_indices) if touch_indices else k
            emerged_from_gap = k_entry > 0 and samples[k_entry - 1].ball_center_px is None
            is_flyover, speed_in, speed_out = self._is_ballistic_flyover(
                samples, k, cand_pid, touch_indices, attached_touch, touch_span
            )
            if is_flyover:
                continue

            pbox_k = samples[k].players_px.get(cand_pid)
            v_out_k = self._local_ball_velocity(samples, k, +1)
            jumping_release = False
            if (
                pbox_k is not None
                and v_out_k is not None
                and v_out_k[1] <= -120.0
                and speed_out <= 1100.0
            ):
                ph_k = max(pbox_k[3] - pbox_k[1], 1e-4)
                for back_j in range(2, 7):
                    if k - back_j >= 0 and cand_pid in samples[k - back_j].players_px:
                        prev_y1 = samples[k - back_j].players_px[cand_pid][1]
                        if (prev_y1 - pbox_k[1]) >= 0.08 * ph_k:
                            jumping_release = True
                            break

            ignore_pre_gap_speed_in = jumping_release and emerged_from_gap
            if (speed_out >= 1500.0 and len(touch_indices) <= 3) or (
                (not attached_touch)
                and ((speed_in >= 600.0 and not ignore_pre_gap_speed_in) or speed_out >= 950.0)
            ):
                continue

            allow_jumping_high_release = jumping_release and (emerged_from_gap or speed_in < 600.0)
            high_fast_passby = (
                (not allow_jumping_high_release)
                and pbox_k is not None
                and pt[1] < pbox_k[1] + 0.15 * max(pbox_k[3] - pbox_k[1], 1e-4)
                and max(speed_in, speed_out) >= 160.0
            )
            is_confirmed = (
                (
                    len(touch_indices) >= 2
                    and (
                        attached_touch
                        or owner_k == cand_pid
                        or (cand_score <= 0.56 and not high_fast_passby)
                    )
                )
                or (
                    touch_span >= cfg.quick_finish_min_touch_sec
                    and (attached_touch or (owner_k == cand_pid and cand_score <= 0.52))
                )
            )
            if is_confirmed:
                return (cand_pid, k, _player_ground_xy(k, cand_pid))

        # If Step 1 ended after a clean rising shot arc with no earlier ball inside t_search_start,
        # try ballistic shot-origin ray back-projection before falling back to Step 2.
        if len(clean_arc) >= 3:
            ray_hit = self._trace_shot_origin_ray(samples, clean_arc[-1], list(reversed(clean_arc)))
            if ray_hit is not None:
                ray_pid, ray_idx = ray_hit
                return (ray_pid, ray_idx, _player_ground_xy(ray_idx, ray_pid))

        # Step 2: Fallback within bounded possession window for the most recent non-flyover raw owner
        for k in range(start_k, -1, -1):
            if samples[k].t < t_win_start:
                break
            if raw_owners[k] is not None:
                pid = raw_owners[k]
                assert pid is not None
                att_k = self._ball_attached(samples, k, pid)
                is_fly, sp_in_k, sp_out_k = self._is_ballistic_flyover(samples, k, pid, [k], att_k, 0.067)
                if is_fly or sp_out_k >= 1500.0 or ((not att_k) and (sp_in_k >= 600.0 or sp_out_k >= 950.0)):
                    continue
                return (pid, k, _player_ground_xy(k, pid))
        return None

    def _is_shoe_or_teleport_distractor(
        self,
        samples: list[_FrameSample],
        p_start: int,
        p_end: int,
        pid: str,
        target_idx: int,
    ) -> bool:
        """True if candidate passer run ``[p_start..p_end]`` is a shoe/floor-only color distractor
        (all ball centers sit in the foot band ``bcy > y1 + 0.76*ph`` with zero upper-body touches)
        or immediately teleports ``>= 260 px`` in ``<= 0.12s`` toward ``target_idx``."""
        total_pts = 0
        valid_pts = 0
        upper_body_pts = 0
        for j in range(p_start, p_end + 1):
            pt = samples[j].ball_center_px
            pbox = samples[j].players_px.get(pid)
            if pt is None or pbox is None:
                continue
            total_pts += 1
            if samples[j].ball_interpolated:
                continue
            valid_pts += 1
            ph = max(pbox[3] - pbox[1], 1e-4)
            if pt[1] <= pbox[1] + 0.82 * ph:
                upper_body_pts += 1
        if (total_pts > 0 and valid_pts == 0) or (valid_pts > 0 and upper_body_pts == 0):
            return True

        # Check impossible teleport jump (>= 260 px in <= 0.12s) exiting p_end toward target_idx
        hi = min(len(samples) - 1, max(target_idx, p_end + 1))
        check_hi = min(hi, p_end + 3)
        pts_exit: list[tuple[int, tuple[float, float], float]] = []
        for j in range(p_end, check_hi + 1):
            pt = samples[j].ball_center_px
            if pt is not None:
                pts_exit.append((j, pt, samples[j].t))
        if target_idx > check_hi and target_idx < len(samples):
            pt_t = samples[target_idx].ball_center_px
            if pt_t is not None:
                pts_exit.append((target_idx, pt_t, samples[target_idx].t))

        for a_i in range(len(pts_exit)):
            _, pa, ta = pts_exit[a_i]
            for b_i in range(a_i + 1, len(pts_exit)):
                _, pb, tb = pts_exit[b_i]
                dt = tb - ta
                if dt > 0.12:
                    break
                if dt > 1e-4 and math.hypot(pb[0] - pa[0], pb[1] - pa[1]) >= 260.0:
                    return True
        return False

    def _trace_pass_origin_ray(
        self,
        samples: list[_FrameSample],
        raw_owners: list[Optional[str]],
        scorer_id: str,
        i_catch: int,
        t_win_start: float,
    ) -> Optional[tuple[str, float]]:
        """Fallback when no attached passer appears in ``raw_owners`` (e.g., highlight clip
        starts mid-pass): inspect the smooth incoming pass flight before ``i_catch``, extrapolate
        backward along the pass ray (0.05..0.38s, up to 320px), and credit the clearly closest
        distinct player on the origin side with ``conf = 0.72``."""
        cfg = self.config
        if i_catch < 4:
            return None

        t_catch = samples[i_catch].t
        t_min = max(t_win_start, t_catch - cfg.pass_flight_max_sec)

        # Determine scorer's catch point
        scorer_pt = samples[i_catch].ball_center_px
        if scorer_pt is None and scorer_id in samples[i_catch].players_px:
            sb = samples[i_catch].players_px[scorer_id]
            scorer_pt = (0.5 * (sb[0] + sb[2]), sb[1] + 0.35 * max(sb[3] - sb[1], 1e-4))
        if scorer_pt is None:
            return None

        # Walk backward from i_catch - 1 to collect a smooth continuous incoming flight
        # (skip ball_interpolated=True frames so pre-cut interpolated bridges cannot contaminate flight[0]).
        rev_flight: list[tuple[int, float, float, float]] = []
        last_dir: Optional[tuple[float, float]] = None
        main_dir: Optional[tuple[float, float]] = None
        for k in range(i_catch - 1, -1, -1):
            if samples[k].t < t_min:
                break
            if raw_owners[k] == scorer_id and len(rev_flight) >= 2:
                break
            if samples[k].ball_interpolated:
                continue
            pt = samples[k].ball_center_px
            if pt is None:
                continue
            if rev_flight:
                _, nx_x, nx_y, nx_t = rev_flight[-1]
                dt = nx_t - samples[k].t
                if dt <= 1e-4 or dt > 0.25:
                    break
                step_dx = nx_x - pt[0]
                step_dy = nx_y - pt[1]
                step_d = math.hypot(step_dx, step_dy)
                if step_d > 180.0:
                    break
                if step_d >= 3.0:
                    cur_dir = (step_dx / step_d, step_dy / step_d)
                    if last_dir is not None and (cur_dir[0] * last_dir[0] + cur_dir[1] * last_dir[1]) < 0.25:
                        break
                    if main_dir is not None and (cur_dir[0] * main_dir[0] + cur_dir[1] * main_dir[1]) < 0.0:
                        break
                    if main_dir is None:
                        main_dir = cur_dir
                    last_dir = cur_dir
            rev_flight.append((k, pt[0], pt[1], samples[k].t))

        if len(rev_flight) < 4:
            return None

        flight = list(reversed(rev_flight))
        idx_0, x_0, y_0, t_0 = flight[0]
        idx_m, x_m, y_m, t_m = flight[-1]
        dt_total = t_m - t_0
        if dt_total < 0.08:
            return None

        dx = x_m - x_0
        dy = y_m - y_0
        dist_total = math.hypot(dx, dy)
        avg_speed = dist_total / dt_total
        if avg_speed < 250.0 or dist_total < 80.0:
            return None

        path_len = sum(
            math.hypot(flight[i + 1][1] - flight[i][1], flight[i + 1][2] - flight[i][2])
            for i in range(len(flight) - 1)
        )
        if dist_total / max(path_len, 1e-4) < 0.80:
            return None

        # Verify flight genuinely approaches scorer_id and terminates near i_catch
        d_start = math.hypot(scorer_pt[0] - x_0, scorer_pt[1] - y_0)
        d_end = math.hypot(scorer_pt[0] - x_m, scorer_pt[1] - y_m)
        if d_start <= d_end + 40.0 or d_end > 180.0:
            return None
        if d_start > 1e-4:
            align = ((dx / dist_total) * (scorer_pt[0] - x_0) + (dy / dist_total) * (scorer_pt[1] - y_0)) / d_start
            if align < 0.65:
                return None

        # Reject rebound flights coming off a tight-rim bounce (allow horizontal pass-bys)
        tight_rim_indices: list[int] = []
        rim_flow_hit = False
        for r_idx in range(idx_0, i_catch):
            r_pt = samples[r_idx].ball_center_px
            if r_pt is not None and self._in_tight_rim_hit_zone(r_pt, samples[r_idx].rim_bbox):
                tight_rim_indices.append(r_idx)
                if samples[r_idx].net_flow >= 0.35:
                    rim_flow_hit = True
        if len(tight_rim_indices) >= 2 or rim_flow_hit:
            r_lo = max(idx_0, tight_rim_indices[0] - 2)
            r_hi = min(i_catch, tight_rim_indices[-1] + 3)
            if not self._is_horizontal_passby_span(samples, r_lo, r_hi):
                return None

        # Initial forward pass velocity vector at the start of the flight
        k_tan = min(len(flight) - 1, 4)
        dt_tan = flight[k_tan][3] - t_0
        if dt_tan > 1e-4:
            vx_0 = (flight[k_tan][1] - x_0) / dt_tan
            vy_0 = (flight[k_tan][2] - y_0) / dt_tan
            v_speed = math.hypot(vx_0, vy_0)
        else:
            vx_0, vy_0, v_speed = dx / dt_total, dy / dt_total, avg_speed
        if v_speed < 200.0:
            vx_0, vy_0, v_speed = dx / dt_total, dy / dt_total, avg_speed

        u_fwd_x = vx_0 / max(v_speed, 1e-4)
        u_fwd_y = vy_0 / max(v_speed, 1e-4)
        max_back_dist = min(320.0, v_speed * 0.38)
        min_back_dist = min(max_back_dist, v_speed * 0.05)

        # Gather player boxes nearest to idx_0 (tolerant up to +-8 frames of release tracker flicker)
        cand_boxes: dict[str, list[float]] = {}
        offsets = [0]
        for d in range(1, 9):
            offsets.extend((-d, d))
        for off in offsets:
            f_idx = idx_0 + off
            if 0 <= f_idx < i_catch:
                for pid, pbox in samples[f_idx].players_px.items():
                    if pid != scorer_id and pid not in cand_boxes:
                        cand_boxes[pid] = pbox

        scored: list[tuple[float, str]] = []
        ball_px_0 = samples[idx_0].ball_px
        ball_dim_0 = 0.0
        if ball_px_0 is not None and len(ball_px_0) >= 4:
            ball_dim_0 = max(
                abs(float(ball_px_0[2]) - float(ball_px_0[0])),
                abs(float(ball_px_0[3]) - float(ball_px_0[1])),
            )
        for pid, pbox in cand_boxes.items():
            x1, y1, x2, y2 = pbox
            ph = max(y2 - y1, 1e-4)
            # Softer depth-scale ratio (0.050) for airborne pass balls leaving a foreground passer
            if ball_dim_0 >= 6.0 and (ball_dim_0 / ph) < 0.050:
                continue
            hand_x = 0.5 * (x1 + x2)
            hand_y = y1 + 0.30 * ph

            # Must stand on the origin side (behind/at p_0, closer to pass start than to scorer)
            along_back = (hand_x - x_0) * (-u_fwd_x) + (hand_y - y_0) * (-u_fwd_y)
            if along_back < -0.45 * ph or along_back > max_back_dist + 0.45 * ph:
                continue
            if math.hypot(hand_x - x_0, hand_y - y_0) >= math.hypot(hand_x - scorer_pt[0], hand_y - scorer_pt[1]):
                continue

            # Distance from player's upper-body/hands to extrapolated backward ray [0.05..0.38s]
            s_ray = _clamp(along_back, min_back_dist, max_back_dist)
            ray_x = x_0 - u_fwd_x * s_ray
            ray_y = y_0 - u_fwd_y * s_ray
            dist_norm = math.hypot(hand_x - ray_x, hand_y - ray_y) / ph
            if dist_norm <= 0.95:
                scored.append((dist_norm, pid))

        if not scored:
            return None
        scored.sort(key=lambda item: item[0])
        best_dist, best_pid = scored[0]
        best_box = cand_boxes[best_pid]
        for other_dist, other_pid in scored[1:]:
            # Ignore overlapping tracker-flicker boxes occupying the same person across +-8 frames
            if self._bbox_iou(best_box, cand_boxes[other_pid]) >= 0.45:
                continue
            if (other_dist - best_dist) < 0.18:
                return None
            break
        return (best_pid, 0.72)

    def _trace_assist_backward(
        self,
        samples: list[_FrameSample],
        raw_owners: list[Optional[str]],
        scorer_id: str,
        i_release: int,
        t_win_start: float,
    ) -> Optional[tuple[str, float]]:
        """Walk backward on a sharp non-sticky touch timeline to find the true last passer."""
        cfg = self.config
        t_rel = samples[i_release].t
        t_search_min = max(t_win_start, t_rel - 5.5)

        def _has_genuine_other_possession(lo_idx: int, hi_idx: int) -> bool:
            """True if any non-scorer player has a genuine upper-body attached possession
            (>= 0.12s, not a shoe/floor-only or teleport distractor) in ``samples[lo_idx:hi_idx]``."""
            pos = lo_idx
            while pos < hi_idx:
                opid = raw_owners[pos]
                if opid is None or opid == scorer_id:
                    pos += 1
                    continue
                r_start = pos
                r_end = pos
                q = pos + 1
                while q < hi_idx:
                    if raw_owners[q] == opid:
                        r_end = q
                        q += 1
                    elif raw_owners[q] is None and (samples[q].t - samples[r_end].t) <= 0.08:
                        q += 1
                    else:
                        break
                dt_s = (samples[r_end].t - samples[r_end - 1].t) if r_end > 0 else 0.067
                eff_d = (samples[r_end].t - samples[r_start].t) + dt_s
                att_o = any(self._ball_attached(samples, r, opid) for r in range(r_start, r_end + 1))
                if (
                    eff_d >= 0.12
                    and att_o
                    and not self._is_shoe_or_teleport_distractor(samples, r_start, r_end, opid, hi_idx)
                ):
                    return True
                pos = r_end + 1
            return False

        # 1. Walk backward from i_release to find when scorer_id first caught the ball,
        # bridging brief missing-ball occlusions and self-gather distractor detours (<= 0.65s).
        i_catch = i_release
        k = i_release - 1
        while k >= 0 and samples[k].t >= t_search_min:
            rel_k = self._detect_release_candidate(samples, k)
            scorer_touch = (
                raw_owners[k] == scorer_id
                or (rel_k is not None and rel_k[0] == scorer_id and rel_k[1] <= 0.52)
            )
            if scorer_touch:
                i_catch = k
                k -= 1
                continue

            # Look backward up to 0.65s for an earlier attached hold by scorer_id
            # (or <= 0.35s for a pure missing-ball occlusion gap).
            found_prev_scorer: Optional[int] = None
            j = k - 1
            while j >= 0 and (samples[i_catch].t - samples[j].t) <= 0.65 and samples[j].t >= t_search_min:
                if raw_owners[j] == scorer_id:
                    dt_gap = samples[i_catch].t - samples[j].t
                    all_missing = all(samples[m].ball_center_px is None for m in range(j + 1, i_catch))
                    if (all_missing and dt_gap <= 0.35) or self._ball_attached(samples, j, scorer_id):
                        if not _has_genuine_other_possession(j + 1, i_catch):
                            found_prev_scorer = j
                            break
                j -= 1
            if found_prev_scorer is not None:
                i_catch = found_prev_scorer
                k = found_prev_scorer - 1
                continue
            break

        t_catch = samples[i_catch].t
        scorer_hold = t_rel - t_catch
        if scorer_hold < -0.05 or scorer_hold > cfg.assist_scorer_hold_max_sec:
            return None

        # 2. Walk backward from i_catch - 1 to find the most recent distinct attached passer
        t_pass_min = max(t_win_start, t_catch - cfg.pass_flight_max_sec - 0.6)
        k = i_catch - 1
        while k >= 0 and samples[k].t >= t_pass_min:
            pid = raw_owners[k]
            if pid is None or pid == scorer_id:
                k -= 1
                continue

            flight_sec = t_catch - samples[k].t
            if flight_sec > cfg.pass_flight_max_sec:
                break

            # Gather contiguous run [p_start .. p_end] of this candidate passer
            p_end = k
            p_start = k
            m = k - 1
            while m >= 0 and samples[m].t >= t_win_start:
                if raw_owners[m] == pid:
                    p_start = m
                    m -= 1
                elif samples[p_start].t - samples[m].t <= 0.08 and raw_owners[m] is None:
                    m -= 1
                else:
                    break

            hold_dur = samples[p_end].t - samples[p_start].t
            dt_step = (samples[p_end].t - samples[p_end - 1].t) if p_end > 0 else 0.067
            eff_dur = hold_dur + dt_step
            attached_any = any(
                self._ball_attached(samples, j, pid, allow_short_after_interp=True)
                for j in range(p_start, p_end + 1)
            )

            # Accept clean attached upper-body possession (>= 0.12s); reject fly-overs & shoe/teleport distractors
            if (
                eff_dur >= 0.12
                and attached_any
                and not self._is_shoe_or_teleport_distractor(samples, p_start, p_end, pid, i_catch)
            ):
                # Abort if the ball bounced off the tight rim zone between candidate passer and
                # scorer catch (a pass never bounces off the rim first — except a purely horizontal
                # cross-court bullet pass flying cleanly in front of the hoop in 2D image space).
                tight_rim_indices: list[int] = []
                rim_flow_hit = False
                for r_idx in range(p_end + 1, i_catch):
                    r_pt = samples[r_idx].ball_center_px
                    if r_pt is not None and self._in_tight_rim_hit_zone(r_pt, samples[r_idx].rim_bbox):
                        tight_rim_indices.append(r_idx)
                        if samples[r_idx].net_flow >= 0.35:
                            rim_flow_hit = True
                if len(tight_rim_indices) >= 2 or rim_flow_hit:
                    r_lo = max(p_end + 1, tight_rim_indices[0] - 2)
                    r_hi = min(i_catch, tight_rim_indices[-1] + 3)
                    if not self._is_horizontal_passby_span(samples, r_lo, r_hi):
                        break

                hold_ratio = _clamp(max(scorer_hold, 0.0) / max(cfg.assist_scorer_hold_max_sec, 1e-6), 0.0, 1.0)
                flight_ratio = _clamp(max(flight_sec, 0.0) / max(cfg.pass_flight_max_sec, 1e-6), 0.0, 1.0)
                conf = _clamp(0.95 - 0.20 * hold_ratio - 0.10 * flight_ratio, 0.65, 0.95)
                return (pid, conf)

            # Rejected (fly-over, shoe distractor, or teleport): keep searching earlier
            k = p_start - 1

        # 3. Fallback: Pass-Flight Origin Back-Projection for mid-pass clip starts
        return self._trace_pass_origin_ray(samples, raw_owners, scorer_id, i_catch, t_win_start)

    def _trace_rebound_forward(
        self,
        samples: list[_FrameSample],
        raw_owners: list[Optional[str]],
        anchor: _RimAnchor,
        next_anchor: Optional[_RimAnchor],
        next_release: Optional[tuple[str, int, tuple[float, float]]],
    ) -> Optional[tuple[str, int]]:
        """Walk forward after a MISSED rim anchor to credit the first rebounder."""
        cfg = self.config
        t_end = samples[anchor.i_exit].t
        t_limit = t_end + cfg.rebound_forward_window_sec
        idx_limit = next_anchor.i_enter if next_anchor is not None else len(samples)
        req_hold = min(cfg.rebound_hold_sec, 0.30)

        cur_pid: Optional[str] = None
        cur_start_t = 0.0
        last_seen_t = 0.0

        for k in range(anchor.i_exit + 1, idx_limit):
            t = samples[k].t
            if t > t_limit:
                break
            cand = raw_owners[k]
            if cand is None:
                # Allow tiny 1-frame dropout without resetting rebound hold
                if cur_pid is not None and (t - last_seen_t) > 0.10:
                    cur_pid = None
                continue
            if cand != cur_pid:
                cur_pid = cand
                cur_start_t = t
                last_seen_t = t
            else:
                last_seen_t = t
                if (t - cur_start_t) >= req_hold:
                    return (cand, k)

        # Quick offensive putback within < 1.8s of miss without a full 0.30s hold
        if (
            next_anchor is not None
            and next_release is not None
            and (samples[next_anchor.i_enter].t - t_end) < 1.8
            and next_release[1] > anchor.i_exit
        ):
            return (next_release[0], next_release[1])
        return None

    def _resolve_shot_takeoff_xy(
        self,
        samples: list[_FrameSample],
        shooter_id: str,
        i_release: int,
        is_putback: bool = False,
    ) -> tuple[float, float]:
        """Resolve normalized 2D court coordinates at the shooter's pre-jump planted takeoff spot.

        Under FIBA/NBA rules, 2PT vs 3PT is determined by the shooter's foot position at takeoff
        (before leaping forward into the shot), not airborne release drift or smoothed filter lag.
        Also enforces a rim-adjacent / putback guard so shots released right at the rim are never
        misclassified as 3-pointers due to foreground/zoom tracking glitches.
        """
        n = len(samples)
        if n == 0:
            return self._rim_xy
        i_rel = max(0, min(int(i_release), n - 1))
        t_rel = samples[i_rel].t

        # Collect frames in [t_rel - 0.45s .. t_rel] where shooter_id has a pixel bbox
        cand_js: list[int] = []
        for j in range(i_rel, -1, -1):
            if (t_rel - samples[j].t) > 0.45 + 1e-6:
                break
            if shooter_id in samples[j].players_px:
                cand_js.append(j)
        cand_js.reverse()

        # Check rim-adjacent release (ball within 2.0 * rim_w of rim center)
        rb = self._resolve_rim_bbox(samples[i_rel].rim_bbox)
        rim_w = max(rb[2] - rb[0], 24.0)
        rim_cx = 0.5 * (rb[0] + rb[2])
        rim_cy = 0.5 * (rb[1] + rb[3])
        b_pt = samples[i_rel].ball_center_px
        near_rim_release = (
            b_pt is not None and math.hypot(b_pt[0] - rim_cx, b_pt[1] - rim_cy) <= 2.0 * rim_w
        )

        if not cand_js:
            # Fallback to normalized player state if pixel bbox unavailable
            fallback_xy = self._rim_xy
            if shooter_id in samples[i_rel].players_norm:
                ps = samples[i_rel].players_norm[shooter_id]
                fallback_xy = (ps.x, ps.y)
            else:
                for off in range(1, 6):
                    for j_fb in (i_rel - off, i_rel + off):
                        if 0 <= j_fb < n and shooter_id in samples[j_fb].players_norm:
                            ps = samples[j_fb].players_norm[shooter_id]
                            fallback_xy = (ps.x, ps.y)
                            break
                    else:
                        continue
                    break
            if (is_putback or near_rim_release) and distance_to_rim_m(fallback_xy, self._rim_xy, self.court_size_m) > 4.5:
                return self._rim_xy
            return fallback_xy

        j_ref = i_rel if shooter_id in samples[i_rel].players_px else cand_js[-1]
        box_rel = samples[j_ref].players_px[shooter_id]
        y1_rel = float(box_rel[1])
        ph_rel = max(float(box_rel[3]) - y1_rel, 1e-4)

        # Find last grounded takeoff frame right before upward jump rise
        grounded_js = [
            j
            for j in cand_js
            if j < j_ref and (float(samples[j].players_px[shooter_id][1]) - y1_rel) >= 0.03 * ph_rel
        ]
        if grounded_js:
            max_y1 = max(float(samples[j].players_px[shooter_id][1]) for j in grounded_js)
            planted_js = [
                j
                for j in grounded_js
                if (max_y1 - float(samples[j].players_px[shooter_id][1])) <= 0.025 * ph_rel
            ]
            # Pick the latest planted frame right before lift-off (tie-break by lowest foot y2)
            i_takeoff = max(
                planted_js or grounded_js,
                key=lambda j: (j, float(samples[j].players_px[shooter_id][3])),
            )
        else:
            i_takeoff = j_ref

        # Median raw foot projection over up to 3 grounded frames [i_takeoff-1 .. i_takeoff+1]
        tk_box = samples[i_takeoff].players_px[shooter_id]
        tk_y1 = float(tk_box[1])
        tk_ph = max(float(tk_box[3]) - tk_y1, 1e-4)
        nxs: list[float] = []
        nys: list[float] = []
        for m in (i_takeoff - 1, i_takeoff, i_takeoff + 1):
            if 0 <= m <= j_ref and shooter_id in samples[m].players_px:
                mb = samples[m].players_px[shooter_id]
                # Skip mid-jump frame if already rising relative to i_takeoff
                if (tk_y1 - float(mb[1])) >= 0.03 * tk_ph:
                    continue
                fx = 0.5 * (float(mb[0]) + float(mb[2]))
                fy = float(mb[3])
                nx, ny = project_px_to_norm(
                    self.calibration.homography,
                    fx,
                    fy,
                    court_size_m=self.court_size_m,
                    clamp=True,
                )
                nxs.append(_clamp(nx, 0.02, 0.98))
                nys.append(_clamp(ny, 0.02, 0.98))

        if nxs:
            resolved_xy = (float(np.median(nxs)), float(np.median(nys)))
        else:
            fx = 0.5 * (float(tk_box[0]) + float(tk_box[2]))
            fy = float(tk_box[3])
            nx, ny = project_px_to_norm(
                self.calibration.homography,
                fx,
                fy,
                court_size_m=self.court_size_m,
                clamp=True,
            )
            resolved_xy = (_clamp(nx, 0.02, 0.98), _clamp(ny, 0.02, 0.98))

        if (is_putback or near_rim_release) and distance_to_rim_m(resolved_xy, self._rim_xy, self.court_size_m) > 4.5:
            return self._rim_xy
        return resolved_xy

    def _attribute_possession_events(
        self,
        samples: list[_FrameSample],
        raw_owners: list[Optional[str]],
        anchors: list[_RimAnchor],
        games: Sequence[GameSegment],
        player_names: dict[str, str],
        frame_ball_state_name: list[str],
        frame_ball_owner: list[Optional[str]],
        segment_plans: list[_BallSegmentPlan],
    ) -> list[GameEvent]:
        """Attribute SCORE, ASSIST, and REBOUND events via <=24s rim-anchored possession windows
        and align anchored SHOT / RIM intervals into Pass 3's 2D ball state timeline.
        """
        if not anchors:
            return []

        cfg = self.config
        # Pre-trace shot releases per anchor so missed->quick-putback rebound attribution can see next_release
        releases: list[Optional[tuple[str, int, tuple[float, float]]]] = []
        prev_rim_end_t = 0.0
        for anc in anchors:
            t_win_start = max(prev_rim_end_t, samples[anc.i_enter].t - cfg.max_possession_window_sec)
            rel = self._trace_shot_release_backward(samples, raw_owners, anc, t_win_start)
            releases.append(rel)
            prev_rim_end_t = samples[anc.i_exit].t

        events: list[GameEvent] = []
        ev_counter = 0

        def _next_id() -> str:
            nonlocal ev_counter
            ev_counter += 1
            return f"ev_{ev_counter:04d}"

        prev_rim_end_t = 0.0
        for idx_a, anc in enumerate(anchors):
            t_rim_start = samples[anc.i_enter].t
            t_win_start = max(prev_rim_end_t, t_rim_start - cfg.max_possession_window_sec)
            rel = releases[idx_a]

            # Sync anchored SHOT / RIM intervals into 2D ball state timeline for smooth Pass 3 rendering
            if rel is not None:
                _, i_rel, shot_xy = rel
                if i_rel + 1 < anc.i_enter:
                    for m in range(i_rel + 1, anc.i_enter):
                        frame_ball_state_name[m] = "SHOT"
                        frame_ball_owner[m] = None
                    segment_plans.append(
                        _BallSegmentPlan(
                            kind="SHOT",
                            start_idx=i_rel + 1,
                            end_idx=anc.i_enter,
                            start_xy=shot_xy,
                            end_xy=self._rim_xy,
                        )
                    )
            for m in range(anc.i_enter, anc.i_exit + 1):
                frame_ball_state_name[m] = "RIM"
                frame_ball_owner[m] = None

            if anc.outcome == "MADE" and rel is not None:
                scorer_id, i_rel, _ = rel
                score_idx = anc.i_score if anc.i_score is not None else anc.i_exit
                t_score = samples[score_idx].t
                gid = _resolve_game_id_at(games, t_score)

                # Suppress ASSIST on offensive-rebound putbacks immediately following a MISSED shot
                is_putback_after_miss = (
                    idx_a > 0
                    and anchors[idx_a - 1].outcome == "MISSED"
                    and (samples[i_rel].t - samples[anchors[idx_a - 1].i_exit].t) <= 2.2
                )
                shot_xy = self._resolve_shot_takeoff_xy(
                    samples, scorer_id, i_rel, is_putback=is_putback_after_miss
                )
                pts, outside_arc = score_points_for_shot(
                    shot_xy,
                    self._rim_xy,
                    scoring_rule=self.scoring_rule,
                    court_size_m=self.court_size_m,
                )
                scorer_name = player_names.get(scorer_id, scorer_id)
                rule_norm = str(self.scoring_rule).lower().strip()
                if rule_norm in ("1_2_pickup", "pickup", "1_2"):
                    shot_label = "远投" if outside_arc else "篮下/中投"
                else:
                    shot_label = "三分" if outside_arc else "两分"
                score_id = _next_id()
                events.append(
                    GameEvent(
                        id=score_id,
                        game_id=gid,
                        t=round(t_score, 3),
                        type="SCORE",
                        player_id=scorer_id,
                        points=pts,
                        shot_xy=[round(shot_xy[0], 4), round(shot_xy[1], 4)],
                        linked_event_id=None,
                        confidence=round(_clamp(anc.confidence, 0.5, 0.99), 3),
                        description=f"{scorer_name} {shot_label}命中 (+{pts}分)",
                    )
                )

                assist = (
                    None
                    if is_putback_after_miss
                    else self._trace_assist_backward(samples, raw_owners, scorer_id, i_rel, t_win_start)
                )
                if assist is not None:
                    passer_id, assist_conf = assist
                    passer_name = player_names.get(passer_id, passer_id)
                    events.append(
                        GameEvent(
                            id=_next_id(),
                            game_id=gid,
                            t=round(t_score, 3),
                            type="ASSIST",
                            player_id=passer_id,
                            points=0,
                            shot_xy=[round(shot_xy[0], 4), round(shot_xy[1], 4)],
                            linked_event_id=score_id,
                            confidence=round(assist_conf, 3),
                            description=f"{passer_name} 助攻 {scorer_name} 得分",
                        )
                    )

            elif anc.outcome == "MISSED":
                next_anc = anchors[idx_a + 1] if idx_a + 1 < len(anchors) else None
                next_rel = releases[idx_a + 1] if idx_a + 1 < len(releases) else None
                reb = self._trace_rebound_forward(samples, raw_owners, anc, next_anc, next_rel)
                if reb is not None:
                    reb_pid, reb_idx = reb
                    t_reb = samples[reb_idx].t
                    gid = _resolve_game_id_at(games, samples[anc.i_exit].t)
                    pname = player_names.get(reb_pid, reb_pid)
                    events.append(
                        GameEvent(
                            id=_next_id(),
                            game_id=gid,
                            t=round(t_reb, 3),
                            type="REBOUND",
                            player_id=reb_pid,
                            points=0,
                            shot_xy=None,
                            linked_event_id=None,
                            confidence=0.88,
                            description=f"{pname} 抢下篮板",
                        )
                    )

            prev_rim_end_t = samples[anc.i_exit].t

        # Sort chronologically (SCORE before linked ASSIST at identical timestamps)
        type_order = {"SCORE": 0, "ASSIST": 1, "REBOUND": 2}
        events.sort(key=lambda ev: (ev.t, type_order.get(ev.type, 9), ev.id))
        return events

    def _record_score_and_assist(
        self,
        events: list[GameEvent],
        next_event_id: Any,
        game_id: str,
        t: float,
        shooter_id: Optional[str],
        shot_release_t: float,
        shot_release_xy: tuple[float, float],
        last_completed_pass: Optional[_CompletedPass],
        score_conf: float,
        player_names: dict[str, str],
    ) -> None:
        if shooter_id is None:
            return
        pts, outside_arc = score_points_for_shot(
            shot_release_xy,
            self._rim_xy,
            scoring_rule=self.scoring_rule,
            court_size_m=self.court_size_m,
        )
        scorer_name = player_names.get(shooter_id, shooter_id)
        rule_norm = str(self.scoring_rule).lower().strip()
        if rule_norm in ("1_2_pickup", "pickup", "1_2"):
            shot_label = "远投" if outside_arc else "篮下/中投"
        else:
            shot_label = "三分" if outside_arc else "两分"
        score_id = next_event_id()
        events.append(
            GameEvent(
                id=score_id,
                game_id=game_id,
                t=round(t, 3),
                type="SCORE",
                player_id=shooter_id,
                points=pts,
                shot_xy=[round(shot_release_xy[0], 4), round(shot_release_xy[1], 4)],
                linked_event_id=None,
                confidence=round(_clamp(score_conf, 0.5, 0.99), 3),
                description=f"{scorer_name} {shot_label}命中 (+{pts}分)",
            )
        )

        # Backtrack up to assist_max_window_sec (4.0s) before shot release
        if last_completed_pass is None:
            return
        if last_completed_pass.game_id != game_id:
            return
        if last_completed_pass.passer_id == shooter_id:
            return
        if last_completed_pass.receiver_id != shooter_id:
            return

        total_elapsed = shot_release_t - last_completed_pass.pass_release_t
        scorer_hold = shot_release_t - last_completed_pass.catch_t
        cfg = self.config
        if total_elapsed < -0.05 or total_elapsed > cfg.assist_max_window_sec:
            return
        if scorer_hold < -0.05 or scorer_hold > cfg.assist_max_scorer_hold_sec:
            return

        # Confidence decays cleanly from 0.95 (instant catch-and-shoot) to 0.65 (near limits)
        hold_ratio = _clamp(max(scorer_hold, 0.0) / max(cfg.assist_max_scorer_hold_sec, 1e-6), 0.0, 1.0)
        win_ratio = _clamp(max(total_elapsed, 0.0) / max(cfg.assist_max_window_sec, 1e-6), 0.0, 1.0)
        assist_conf = 0.95 - 0.20 * hold_ratio - 0.10 * win_ratio
        assist_conf = _clamp(assist_conf, 0.65, 0.95)

        passer_name = player_names.get(last_completed_pass.passer_id, last_completed_pass.passer_id)
        events.append(
            GameEvent(
                id=next_event_id(),
                game_id=game_id,
                t=round(t, 3),
                type="ASSIST",
                player_id=last_completed_pass.passer_id,
                points=0,
                shot_xy=[round(shot_release_xy[0], 4), round(shot_release_xy[1], 4)],
                linked_event_id=score_id,
                confidence=round(assist_conf, 3),
                description=f"{passer_name} 助攻 {scorer_name} 得分",
            )
        )


__all__ = [
    "AnalyticsConfig",
    "BasketballAnalyticsEngine",
    "DEFAULT_COURT_SIZE_M",
    "FIBA_THREE_PT_RADIUS_M",
    "OneEuroFilter",
    "OneEuroFilter2D",
    "aggregate_stats",
    "compute_live_stats_at",
    "compute_rim_crossing_kinematics",
    "compute_scale_adaptive_proximity",
    "court_norm_to_meters",
    "distance_to_rim_m",
    "interpolate_ball_pass",
    "interpolate_ball_shot",
    "is_three_pointer",
    "project_ball_loose",
    "project_ball_possession",
    "project_px_to_court_m",
    "project_px_to_norm",
    "score_points_for_shot",
]
