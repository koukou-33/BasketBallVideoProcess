"""3D Court Modeling & Bullet-Time Shot Close-Up Highlight Generator (Scheme 1).

Builds a broadcast-grade 3D FIBA half-court scene on GPU via ModernGL 3.3+:
- Hero Focus Player: sculpted articulated 3D athlete wearing matched outfit colors
  with golden Fresnel rim-light and animated floor spotlight ring.
- Other Players: sleek faceless architectural clay mannequins ("无脸化素模")
  differentiating teammates vs. defenders without stealing visual focus.
- 3D Court & Hoop: FIBA half-court matching real court colors, translucent frosted
  glass backboard, metallic orange rim, and physics-animated 3D woven net.
- Ballistics & FX: gravity-true 3D parabolic shot trajectory, spinning textured
  basketball, glowing 3D shot ribbon, and swish shockwave ring.
- 4-Act Broadcast Edit: seamless cut from real 1080p video -> 3D 160° bullet-time
  hero orbit -> 3D ball-flight & rim-side swish close-up -> real video finish.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional

import cv2
import moderngl
import numpy as np
from PIL import Image, ImageDraw

from .renderer_9x16 import FontManager, _probe_nvenc
from .rigged_athlete import (
    DEFAULT_GLB_PATH,
    GPUSkinnedAthleteDrawer,
    evaluate_basketball_bones,
    extract_video_pose_cues,
)
from .smpl_reconstructor import (
    DEFAULT_NLF_PATH,
    DEFAULT_SMPL_FACES_PATH,
    GPUSMPLMeshDrawer,
    SMPLSceneData,
    reconstruct_shot_smpl_sequence,
)

# ---------------------------------------------------------------------------
# FIBA Half-Court 3D Constants (Right-handed Z-up, meters)
# ---------------------------------------------------------------------------
COURT_W = 15.0
COURT_L = 14.0
RIM_X = 7.50
RIM_Y = 1.575
RIM_Z = 3.05
RIM_RADIUS = 0.225
BACKBOARD_Y = 1.20
BACKBOARD_W = 1.80
BACKBOARD_H = 1.05
BACKBOARD_Z0 = 2.90
BALL_RADIUS = 0.12
GRAVITY = 9.81


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------
@dataclass
class ShotHighlightSpec:
    video_path: Path
    telemetry_path: Path
    output_path: Path
    event_id: Optional[str] = None
    focus_player_id: Optional[str] = None
    t_release: Optional[float] = None
    t_swish: Optional[float] = None
    layout: str = "cut_16x9"  # "cut_16x9" (4-act cut) or "split_9x16" (synced top/bottom split)
    body_model: str = "smpl"  # "smpl" (monocular NLF 6890-vert mesh), "xbot" (rigged GLB), or "capsule"
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    use_nvenc: bool = True


@dataclass
class PlayerAppearance3D:
    player_id: str
    name: str
    is_focus: bool
    is_teammate: bool
    jersey_rgb: tuple[float, float, float]
    shorts_rgb: tuple[float, float, float]
    accent_rgb: tuple[float, float, float]
    jersey_number: str = ""


@dataclass
class ShotTrajectory3D:
    release_pos: np.ndarray  # (3,)
    rim_pos: np.ndarray  # (3,)
    vel0: np.ndarray  # (3,)
    t_release: float
    t_swish: float
    apex_z: float
    distance_m: float
    launch_deg: float
    entry_deg: float
    points: int
    shooter_id: str
    shooter_name: str
    assist_name: Optional[str] = None
    # Optional two-segment bank-shot physics (release -> backboard glass -> rim)
    bank_pos: Optional[np.ndarray] = None
    t_bank: Optional[float] = None
    vel_rebound: Optional[np.ndarray] = None
    is_layup: bool = False

    @property
    def is_bank_shot(self) -> bool:
        return self.bank_pos is not None and self.t_bank is not None and self.vel_rebound is not None

    def ball_pos(self, t: float) -> np.ndarray:
        """Return 3D basketball position (m) at simulation time t (supports direct swish & bank shot)."""
        if t <= self.t_release:
            return self.release_pos.copy()

        if self.is_bank_shot:
            assert self.bank_pos is not None and self.t_bank is not None and self.vel_rebound is not None
            dt1 = max(0.25, self.t_bank - self.t_release)
            dt2 = max(0.10, self.t_swish - self.t_bank)
            if t <= self.t_bank:
                tau = t - self.t_release
                p = self.release_pos + self.vel0 * tau
                p[2] -= 0.5 * GRAVITY * (tau * tau)
                return p
            if t <= self.t_swish:
                tau2 = t - self.t_bank
                p = self.bank_pos + self.vel_rebound * tau2
                p[2] -= 0.5 * GRAVITY * (tau2 * tau2)
                return p
            # Post-swish drop through net + floor bounce
            post = t - self.t_swish
            vz_in = self.vel_rebound[2] - GRAVITY * dt2
            vx_post = self.vel_rebound[0] * 0.18
            vy_post = self.vel_rebound[1] * 0.18
            vz_post = vz_in * 0.65
        else:
            dt_flight = max(0.35, self.t_swish - self.t_release)
            tau = t - self.t_release
            if tau <= dt_flight:
                p = self.release_pos + self.vel0 * tau
                p[2] -= 0.5 * GRAVITY * (tau * tau)
                return p
            post = tau - dt_flight
            vz_in = self.vel0[2] - GRAVITY * dt_flight
            vx_post = self.vel0[0] * 0.16
            vy_post = self.vel0[1] * 0.16
            vz_post = vz_in * 0.62

        x = self.rim_pos[0] + vx_post * post
        y = self.rim_pos[1] + vy_post * post
        z = self.rim_pos[2] + vz_post * post - 0.5 * GRAVITY * (post * post)
        if z < BALL_RADIUS:
            a = 0.5 * GRAVITY
            b = -vz_post
            c = -(self.rim_pos[2] - BALL_RADIUS)
            disc = max(0.0, b * b - 4.0 * a * c)
            t_hit = (-b + math.sqrt(disc)) / (2.0 * a)
            tb = max(0.0, post - t_hit)
            v_bounce = abs(vz_post - GRAVITY * t_hit) * 0.62
            z = max(BALL_RADIUS, BALL_RADIUS + v_bounce * tb - 0.5 * GRAVITY * tb * tb)
        return np.array([x, y, z], dtype=np.float32)


# ---------------------------------------------------------------------------
# Linear Algebra Helpers
# ---------------------------------------------------------------------------
def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return (v / n).astype(np.float32)


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: Optional[np.ndarray] = None) -> np.ndarray:
    if up is None:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    f = _normalize(target - eye)
    s = _normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, 0:3] = s
    m[1, 0:3] = u
    m[2, 0:3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _smootherstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-8:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: Any, b: Any, t: float) -> Any:
    return a + (b - a) * t


# ---------------------------------------------------------------------------
# Procedural 3D Mesh Builder (12 floats/vertex: pos3, norm3, col3, mat3)
# mat3 = (roughness, rim_strength, emissive)
# ---------------------------------------------------------------------------
class MeshBuilder:
    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []

    def clear(self) -> None:
        self._chunks.clear()

    def add_triangles(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        color: tuple[float, float, float],
        roughness: float = 0.65,
        rim: float = 0.15,
        emissive: float = 0.0,
    ) -> None:
        """Append N*3 triangle vertices with per-vertex attributes."""
        n = verts.shape[0]
        if n == 0:
            return
        buf = np.empty((n, 12), dtype=np.float32)
        buf[:, 0:3] = verts
        buf[:, 3:6] = norms
        buf[:, 6:9] = color
        buf[:, 9] = roughness
        buf[:, 10] = rim
        buf[:, 11] = emissive
        self._chunks.append(buf)

    def add_colored_triangles(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        colors: np.ndarray,
        roughness: float = 0.65,
        rim: float = 0.15,
        emissive: float = 0.0,
    ) -> None:
        n = verts.shape[0]
        if n == 0:
            return
        buf = np.empty((n, 12), dtype=np.float32)
        buf[:, 0:3] = verts
        buf[:, 3:6] = norms
        buf[:, 6:9] = colors
        buf[:, 9] = roughness
        buf[:, 10] = rim
        buf[:, 11] = emissive
        self._chunks.append(buf)

    def build(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros((0, 12), dtype=np.float32)
        return np.vstack(self._chunks).astype(np.float32, copy=False)

    def add_quad(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        p3: np.ndarray,
        color: tuple[float, float, float],
        roughness: float = 0.5,
        rim: float = 0.0,
        emissive: float = 0.0,
        normal: Optional[np.ndarray] = None,
    ) -> None:
        p0 = np.asarray(p0, dtype=np.float32)
        p1 = np.asarray(p1, dtype=np.float32)
        p2 = np.asarray(p2, dtype=np.float32)
        p3 = np.asarray(p3, dtype=np.float32)
        nrm = _normalize(np.cross(p1 - p0, p2 - p0)) if normal is None else _normalize(np.asarray(normal, dtype=np.float32))
        verts = np.array([p0, p1, p2, p0, p2, p3], dtype=np.float32)
        norms = np.tile(nrm, (6, 1))
        self.add_triangles(verts, norms, color, roughness, rim, emissive)

    def add_box(
        self,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        color: tuple[float, float, float],
        roughness: float = 0.5,
        rim: float = 0.1,
        emissive: float = 0.0,
    ) -> None:
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        c = [
            np.array([cx - hx, cy - hy, cz - hz], dtype=np.float32),
            np.array([cx + hx, cy - hy, cz - hz], dtype=np.float32),
            np.array([cx + hx, cy + hy, cz - hz], dtype=np.float32),
            np.array([cx - hx, cy + hy, cz - hz], dtype=np.float32),
            np.array([cx - hx, cy - hy, cz + hz], dtype=np.float32),
            np.array([cx + hx, cy - hy, cz + hz], dtype=np.float32),
            np.array([cx + hx, cy + hy, cz + hz], dtype=np.float32),
            np.array([cx - hx, cy + hy, cz + hz], dtype=np.float32),
        ]
        faces = [
            (4, 5, 6, 7, (0, 0, 1)),
            (0, 3, 2, 1, (0, 0, -1)),
            (0, 1, 5, 4, (0, -1, 0)),
            (2, 3, 7, 6, (0, 1, 0)),
            (1, 2, 6, 5, (1, 0, 0)),
            (3, 0, 4, 7, (-1, 0, 0)),
        ]
        for i0, i1, i2, i3, nrm in faces:
            self.add_quad(c[i0], c[i1], c[i2], c[i3], color, roughness, rim, emissive, normal=np.array(nrm, dtype=np.float32))

    def add_ellipsoid(
        self,
        center: np.ndarray,
        radii: tuple[float, float, float],
        color: tuple[float, float, float],
        roughness: float = 0.65,
        rim: float = 0.25,
        emissive: float = 0.0,
        rot_mat: Optional[np.ndarray] = None,
        stacks: int = 10,
        slices: int = 16,
    ) -> None:
        center = np.asarray(center, dtype=np.float32)
        rx, ry, rz = radii
        phis = np.linspace(0.0, math.pi, stacks + 1, dtype=np.float32)
        thetas = np.linspace(0.0, 2.0 * math.pi, slices + 1, dtype=np.float32)
        sp, cp = np.sin(phis)[:, None], np.cos(phis)[:, None]
        st, ct = np.sin(thetas)[None, :], np.cos(thetas)[None, :]

        ux = sp * ct
        uy = sp * st
        uz = np.broadcast_to(cp, ux.shape)

        pts = np.stack([ux * rx, uy * ry, uz * rz], axis=-1)
        nrms = np.stack([ux / max(rx, 1e-4), uy / max(ry, 1e-4), uz / max(rz, 1e-4)], axis=-1)
        nrms /= np.maximum(np.linalg.norm(nrms, axis=-1, keepdims=True), 1e-6)

        if rot_mat is not None:
            pts = pts @ rot_mat.T
            nrms = nrms @ rot_mat.T
        pts = pts + center

        p00 = pts[:-1, :-1].reshape(-1, 3)
        p10 = pts[1:, :-1].reshape(-1, 3)
        p11 = pts[1:, 1:].reshape(-1, 3)
        p01 = pts[:-1, 1:].reshape(-1, 3)

        n00 = nrms[:-1, :-1].reshape(-1, 3)
        n10 = nrms[1:, :-1].reshape(-1, 3)
        n11 = nrms[1:, 1:].reshape(-1, 3)
        n01 = nrms[:-1, 1:].reshape(-1, 3)

        verts = np.concatenate([p00, p10, p11, p00, p11, p01], axis=0)
        norms = np.concatenate([n00, n10, n11, n00, n11, n01], axis=0)
        # Reorder into triangle interleaved blocks: [t0v0, t0v1, t0v2, ...]
        m = p00.shape[0]
        tri_v = np.empty((m * 6, 3), dtype=np.float32)
        tri_n = np.empty((m * 6, 3), dtype=np.float32)
        tri_v[0::6], tri_v[1::6], tri_v[2::6] = p00, p10, p11
        tri_v[3::6], tri_v[4::6], tri_v[5::6] = p00, p11, p01
        tri_n[0::6], tri_n[1::6], tri_n[2::6] = n00, n10, n11
        tri_n[3::6], tri_n[4::6], tri_n[5::6] = n00, n11, n01
        self.add_triangles(tri_v, tri_n, color, roughness, rim, emissive)

    def add_tapered_capsule(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        r0: float,
        r1: float,
        color: tuple[float, float, float],
        roughness: float = 0.65,
        rim: float = 0.25,
        emissive: float = 0.0,
        slices: int = 14,
        cap_stacks: int = 4,
    ) -> None:
        """Smooth tapered limb/segment with rounded hemisphere caps."""
        p0 = np.asarray(p0, dtype=np.float32)
        p1 = np.asarray(p1, dtype=np.float32)
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        if length < 1e-4:
            self.add_ellipsoid(p0, (r0, r0, r0), color, roughness, rim, emissive, stacks=6, slices=slices)
            return
        z_dir = axis / length
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(z_dir[2]) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        x_dir = _normalize(np.cross(ref, z_dir))
        y_dir = np.cross(z_dir, x_dir)
        rot = np.stack([x_dir, y_dir, z_dir], axis=1)  # columns are local basis

        thetas = np.linspace(0.0, 2.0 * math.pi, slices + 1, dtype=np.float32)
        ct, st = np.cos(thetas), np.sin(thetas)

        # Build profile rings along local z: bottom cap -> shaft -> top cap
        ring_z: list[float] = []
        ring_r: list[float] = []
        ring_nz: list[float] = []
        ring_nr: list[float] = []

        for k in range(cap_stacks + 1):
            a = -0.5 * math.pi + (0.5 * math.pi) * (k / cap_stacks)
            ring_z.append(r0 * math.sin(a))
            ring_r.append(max(1e-4, r0 * math.cos(a)))
            ring_nz.append(math.sin(a))
            ring_nr.append(math.cos(a))
        for k in range(cap_stacks + 1):
            a = (0.5 * math.pi) * (k / cap_stacks)
            ring_z.append(length + r1 * math.sin(a))
            ring_r.append(max(1e-4, r1 * math.cos(a)))
            ring_nz.append(math.sin(a))
            ring_nr.append(math.cos(a))

        rz = np.array(ring_z, dtype=np.float32)[:, None]
        rr = np.array(ring_r, dtype=np.float32)[:, None]
        rnz = np.array(ring_nz, dtype=np.float32)[:, None]
        rnr = np.array(ring_nr, dtype=np.float32)[:, None]

        lx = rr * ct[None, :]
        ly = rr * st[None, :]
        lz = np.broadcast_to(rz, lx.shape)
        pts_local = np.stack([lx, ly, lz], axis=-1)

        lnx = rnr * ct[None, :]
        lny = rnr * st[None, :]
        lnz = np.broadcast_to(rnz, lnx.shape)
        nrm_local = np.stack([lnx, lny, lnz], axis=-1)
        nrm_local /= np.maximum(np.linalg.norm(nrm_local, axis=-1, keepdims=True), 1e-6)

        pts = pts_local @ rot.T + p0
        nrms = nrm_local @ rot.T

        p00 = pts[:-1, :-1].reshape(-1, 3)
        p10 = pts[1:, :-1].reshape(-1, 3)
        p11 = pts[1:, 1:].reshape(-1, 3)
        p01 = pts[:-1, 1:].reshape(-1, 3)

        n00 = nrms[:-1, :-1].reshape(-1, 3)
        n10 = nrms[1:, :-1].reshape(-1, 3)
        n11 = nrms[1:, 1:].reshape(-1, 3)
        n01 = nrms[:-1, 1:].reshape(-1, 3)

        m = p00.shape[0]
        tri_v = np.empty((m * 6, 3), dtype=np.float32)
        tri_n = np.empty((m * 6, 3), dtype=np.float32)
        tri_v[0::6], tri_v[1::6], tri_v[2::6] = p00, p01, p11
        tri_v[3::6], tri_v[4::6], tri_v[5::6] = p00, p11, p10
        tri_n[0::6], tri_n[1::6], tri_n[2::6] = n00, n01, n11
        tri_n[3::6], tri_n[4::6], tri_n[5::6] = n00, n11, n10
        self.add_triangles(tri_v, tri_n, color, roughness, rim, emissive)

    def add_torus(
        self,
        center: tuple[float, float, float],
        major_r: float,
        minor_r: float,
        color: tuple[float, float, float],
        roughness: float = 0.28,
        rim: float = 0.35,
        emissive: float = 0.0,
        major_segs: int = 36,
        minor_segs: int = 12,
    ) -> None:
        cx, cy, cz = center
        u = np.linspace(0.0, 2.0 * math.pi, major_segs + 1, dtype=np.float32)[:, None]
        v = np.linspace(0.0, 2.0 * math.pi, minor_segs + 1, dtype=np.float32)[None, :]
        cu, su = np.cos(u), np.sin(u)
        cv, sv = np.cos(v), np.sin(v)

        r = major_r + minor_r * cv
        x = cx + r * cu
        y = cy + r * su
        z = cz + np.broadcast_to(minor_r * sv, x.shape)

        nx = cv * cu
        ny = cv * su
        nz = np.broadcast_to(sv, nx.shape)

        pts = np.stack([x, y, z], axis=-1)
        nrms = np.stack([nx, ny, nz], axis=-1)

        p00 = pts[:-1, :-1].reshape(-1, 3)
        p10 = pts[1:, :-1].reshape(-1, 3)
        p11 = pts[1:, 1:].reshape(-1, 3)
        p01 = pts[:-1, 1:].reshape(-1, 3)

        n00 = nrms[:-1, :-1].reshape(-1, 3)
        n10 = nrms[1:, :-1].reshape(-1, 3)
        n11 = nrms[1:, 1:].reshape(-1, 3)
        n01 = nrms[:-1, 1:].reshape(-1, 3)

        m = p00.shape[0]
        tri_v = np.empty((m * 6, 3), dtype=np.float32)
        tri_n = np.empty((m * 6, 3), dtype=np.float32)
        tri_v[0::6], tri_v[1::6], tri_v[2::6] = p00, p10, p11
        tri_v[3::6], tri_v[4::6], tri_v[5::6] = p00, p11, p01
        tri_n[0::6], tri_n[1::6], tri_n[2::6] = n00, n10, n11
        tri_n[3::6], tri_n[4::6], tri_n[5::6] = n00, n11, n01
        self.add_triangles(tri_v, tri_n, color, roughness, rim, emissive)

    def add_line_strip_3d(
        self,
        pts: np.ndarray,
        width: float,
        color: tuple[float, float, float],
        z_offset: float = 0.008,
        roughness: float = 0.45,
        emissive: float = 0.15,
    ) -> None:
        """Flat glowing/crisp ribbon line on the court floor (Z = z_offset)."""
        if pts.shape[0] < 2:
            return
        hw = width * 0.5
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        for i in range(pts.shape[0] - 1):
            a = np.array([pts[i, 0], pts[i, 1], z_offset], dtype=np.float32)
            b = np.array([pts[i + 1, 0], pts[i + 1, 1], z_offset], dtype=np.float32)
            d = b - a
            ln = float(np.linalg.norm(d))
            if ln < 1e-5:
                continue
            d /= ln
            perp = np.array([-d[1], d[0], 0.0], dtype=np.float32) * hw
            self.add_quad(a - perp, b - perp, b + perp, a + perp, color, roughness=roughness, rim=0.0, emissive=emissive, normal=up)

    def add_flat_disk(
        self,
        center: tuple[float, float, float],
        radius: float,
        color: tuple[float, float, float],
        roughness: float = 0.55,
        emissive: float = 0.0,
        segs: int = 36,
    ) -> None:
        cx, cy, cz = center
        ang = np.linspace(0.0, 2.0 * math.pi, segs + 1, dtype=np.float32)
        c = np.array([cx, cy, cz], dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        verts = np.empty((segs * 3, 3), dtype=np.float32)
        norms = np.tile(up, (segs * 3, 1))
        for i in range(segs):
            verts[i * 3 + 0] = c
            verts[i * 3 + 1] = [cx + radius * math.cos(float(ang[i])), cy + radius * math.sin(float(ang[i])), cz]
            verts[i * 3 + 2] = [cx + radius * math.cos(float(ang[i + 1])), cy + radius * math.sin(float(ang[i + 1])), cz]
        self.add_triangles(verts, norms, color, roughness, 0.0, emissive)

    def add_flat_ring(
        self,
        center: tuple[float, float, float],
        r_inner: float,
        r_outer: float,
        color: tuple[float, float, float],
        roughness: float = 0.4,
        emissive: float = 0.6,
        segs: int = 48,
        angle_start: float = 0.0,
        angle_end: float = 2.0 * math.pi,
    ) -> None:
        cx, cy, cz = center
        ang = np.linspace(angle_start, angle_end, segs + 1, dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        verts = np.empty((segs * 6, 3), dtype=np.float32)
        norms = np.tile(up, (segs * 6, 1))
        for i in range(segs):
            c0, s0 = math.cos(float(ang[i])), math.sin(float(ang[i]))
            c1, s1 = math.cos(float(ang[i + 1])), math.sin(float(ang[i + 1]))
            p0 = [cx + r_inner * c0, cy + r_inner * s0, cz]
            p1 = [cx + r_outer * c0, cy + r_outer * s0, cz]
            p2 = [cx + r_outer * c1, cy + r_outer * s1, cz]
            p3 = [cx + r_inner * c1, cy + r_inner * s1, cz]
            verts[i * 6 + 0], verts[i * 6 + 1], verts[i * 6 + 2] = p0, p1, p2
            verts[i * 6 + 3], verts[i * 6 + 4], verts[i * 6 + 5] = p0, p2, p3
        self.add_triangles(verts, norms, color, roughness, 0.0, emissive)

    def add_vertical_ring_y(
        self,
        center: tuple[float, float, float],
        r_inner: float,
        r_outer: float,
        color: tuple[float, float, float],
        roughness: float = 0.15,
        emissive: float = 1.2,
        segs: int = 40,
    ) -> None:
        """Glowing circular ring lying on vertical backboard glass plane (normal +Y)."""
        cx, cy, cz = center
        ang = np.linspace(0.0, 2.0 * math.pi, segs + 1, dtype=np.float32)
        nrm = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        verts = np.empty((segs * 6, 3), dtype=np.float32)
        norms = np.tile(nrm, (segs * 6, 1))
        for i in range(segs):
            c0, s0 = math.cos(float(ang[i])), math.sin(float(ang[i]))
            c1, s1 = math.cos(float(ang[i + 1])), math.sin(float(ang[i + 1]))
            p0 = [cx + r_inner * c0, cy, cz + r_inner * s0]
            p1 = [cx + r_outer * c0, cy, cz + r_outer * s0]
            p2 = [cx + r_outer * c1, cy, cz + r_outer * s1]
            p3 = [cx + r_inner * c1, cy, cz + r_inner * s1]
            verts[i * 6 + 0], verts[i * 6 + 1], verts[i * 6 + 2] = p0, p1, p2
            verts[i * 6 + 3], verts[i * 6 + 4], verts[i * 6 + 5] = p0, p2, p3
        self.add_triangles(verts, norms, color, roughness, 0.0, emissive)

    def add_basketball(
        self,
        center: np.ndarray,
        spin_angle: float,
        spin_axis: np.ndarray,
        radius: float = BALL_RADIUS,
        stacks: int = 16,
        slices: int = 24,
    ) -> None:
        """Textured-look pebbled orange 3D basketball with black FIBA seam grooves."""
        center = np.asarray(center, dtype=np.float32)
        ax = _normalize(spin_axis)
        ca, sa = math.cos(spin_angle), math.sin(spin_angle)
        # Rodrigues rotation matrix
        K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float32)
        rot = np.eye(3, dtype=np.float32) + sa * K + (1.0 - ca) * (K @ K)

        phis = np.linspace(0.0, math.pi, stacks + 1, dtype=np.float32)
        thetas = np.linspace(0.0, 2.0 * math.pi, slices + 1, dtype=np.float32)
        sp, cp = np.sin(phis)[:, None], np.cos(phis)[:, None]
        st, ct = np.sin(thetas)[None, :], np.cos(thetas)[None, :]
        ux, uy, uz = sp * ct, sp * st, np.broadcast_to(cp, (stacks + 1, slices + 1))

        # Local unit sphere coordinates for procedural seams
        seam_eq = np.abs(uz) < 0.075
        seam_mer1 = np.abs(ux) < 0.075
        seam_curve = np.abs(np.abs(uy) - 0.58 - 0.25 * (uz ** 2)) < 0.065
        is_seam = seam_eq | seam_mer1 | seam_curve

        col_grid = np.empty((stacks + 1, slices + 1, 3), dtype=np.float32)
        col_grid[:, :] = (0.93, 0.41, 0.11)  # Vibrant orange basketball leather
        col_grid[is_seam] = (0.12, 0.09, 0.08)

        nrm_local = np.stack([ux, uy, uz], axis=-1)
        pts = (nrm_local * radius) @ rot.T + center
        nrms = nrm_local @ rot.T

        p00 = pts[:-1, :-1].reshape(-1, 3)
        p10 = pts[1:, :-1].reshape(-1, 3)
        p11 = pts[1:, 1:].reshape(-1, 3)
        p01 = pts[:-1, 1:].reshape(-1, 3)
        n00 = nrms[:-1, :-1].reshape(-1, 3)
        n10 = nrms[1:, :-1].reshape(-1, 3)
        n11 = nrms[1:, 1:].reshape(-1, 3)
        n01 = nrms[:-1, 1:].reshape(-1, 3)
        c00 = col_grid[:-1, :-1].reshape(-1, 3)
        c10 = col_grid[1:, :-1].reshape(-1, 3)
        c11 = col_grid[1:, 1:].reshape(-1, 3)
        c01 = col_grid[:-1, 1:].reshape(-1, 3)

        m = p00.shape[0]
        tri_v = np.empty((m * 6, 3), dtype=np.float32)
        tri_n = np.empty((m * 6, 3), dtype=np.float32)
        tri_c = np.empty((m * 6, 3), dtype=np.float32)
        tri_v[0::6], tri_v[1::6], tri_v[2::6] = p00, p10, p11
        tri_v[3::6], tri_v[4::6], tri_v[5::6] = p00, p11, p01
        tri_n[0::6], tri_n[1::6], tri_n[2::6] = n00, n10, n11
        tri_n[3::6], tri_n[4::6], tri_n[5::6] = n00, n11, n01
        tri_c[0::6], tri_c[1::6], tri_c[2::6] = c00, c10, c11
        tri_c[3::6], tri_c[4::6], tri_c[5::6] = c00, c11, c01
        self.add_colored_triangles(tri_v, tri_n, tri_c, roughness=0.48, rim=0.45, emissive=0.05)


# ---------------------------------------------------------------------------
# 3D Court & Hoop Geometry Builders
# ---------------------------------------------------------------------------
def build_static_court_and_hoop(opaque: MeshBuilder, glass: MeshBuilder) -> None:
    """Build studio-lit FIBA 3D half-court matching real court colors + stanchion/backboard/rim."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # 1. Dark studio arena apron extending around the half-court
    opaque.add_quad(
        [-14.0, -10.0, -0.02],
        [COURT_W + 14.0, -10.0, -0.02],
        [COURT_W + 14.0, COURT_L + 16.0, -0.02],
        [-14.0, COURT_L + 16.0, -0.02],
        color=(0.055, 0.075, 0.115),
        roughness=0.78,
        rim=0.0,
        normal=up,
    )

    # 2. Outer Cobalt-Blue court surround (matching real court!)
    blue_col = (0.145, 0.345, 0.620)
    opaque.add_quad(
        [-1.6, -1.6, -0.005],
        [COURT_W + 1.6, -1.6, -0.005],
        [COURT_W + 1.6, COURT_L + 1.2, -0.005],
        [-1.6, COURT_L + 1.2, -0.005],
        color=blue_col,
        roughness=0.42,
        rim=0.0,
        normal=up,
    )

    # 3. Main half-court Cobalt Blue outer playing area (15x14) with subtle panel tone
    opaque.add_quad(
        [0.0, 0.0, 0.0],
        [COURT_W, 0.0, 0.0],
        [COURT_W, COURT_L, 0.0],
        [0.0, COURT_L, 0.0],
        color=(0.175, 0.405, 0.695),
        roughness=0.38,
        rim=0.0,
        normal=up,
    )

    # 4. Warm Terracotta 3-point interior fill (matches the real video's signature orange-red court!)
    terracotta = (0.765, 0.365, 0.225)
    # Build polygon: corner line x=0.90 (y=0..2.99) -> 6.75m arc -> corner line x=14.10 (y=2.99..0)
    corner_x_l, corner_x_r = 0.90, COURT_W - 0.90
    r_3pt = 6.75
    dy_corner = math.sqrt(max(0.0, r_3pt * r_3pt - (RIM_X - corner_x_l) ** 2))
    y_corner = RIM_Y + dy_corner  # ~2.99m
    a_start = math.atan2(y_corner - RIM_Y, corner_x_r - RIM_X)
    a_end = math.atan2(y_corner - RIM_Y, corner_x_l - RIM_X)
    arc_n = 64
    arc_angs = np.linspace(a_start, a_end, arc_n + 1, dtype=np.float32)
    poly_pts = [[corner_x_r, 0.0], [corner_x_r, y_corner]]
    for a in arc_angs:
        poly_pts.append([RIM_X + r_3pt * math.cos(float(a)), RIM_Y + r_3pt * math.sin(float(a))])
    poly_pts.extend([[corner_x_l, y_corner], [corner_x_l, 0.0]])
    # Fan triangulate from (RIM_X, 0.0)
    origin_fan = np.array([RIM_X, 0.0, 0.002], dtype=np.float32)
    fan_v = []
    for i in range(len(poly_pts) - 1):
        p_a = np.array([poly_pts[i][0], poly_pts[i][1], 0.002], dtype=np.float32)
        p_b = np.array([poly_pts[i + 1][0], poly_pts[i + 1][1], 0.002], dtype=np.float32)
        fan_v.extend([origin_fan, p_a, p_b])
    fan_v_arr = np.array(fan_v, dtype=np.float32)
    opaque.add_triangles(fan_v_arr, np.tile(up, (fan_v_arr.shape[0], 1)), terracotta, roughness=0.35, rim=0.0)

    # 5. Painted Key (4.9m wide x 5.8m long) + Emerald Green Free-Throw Semicircle (matching real court!)
    key_x0, key_x1, key_y1 = RIM_X - 2.45, RIM_X + 2.45, 5.80
    emerald = (0.145, 0.515, 0.385)
    opaque.add_quad(
        [key_x0, 0.0, 0.004],
        [key_x1, 0.0, 0.004],
        [key_x1, key_y1, 0.004],
        [key_x0, key_y1, 0.004],
        color=(0.135, 0.455, 0.355),
        roughness=0.36,
        rim=0.0,
        normal=up,
    )
    opaque.add_flat_disk((RIM_X, key_y1, 0.0045), 1.80, color=emerald, roughness=0.36, segs=48)

    # 6. Crisp White FIBA Court Markings (Z = 0.007m)
    line_col = (0.94, 0.96, 0.98)
    lw = 0.065
    # Outer boundary
    opaque.add_line_strip_3d(
        np.array([[0.0, 0.0], [COURT_W, 0.0], [COURT_W, COURT_L], [0.0, COURT_L], [0.0, 0.0]], dtype=np.float32),
        lw,
        line_col,
        z_offset=0.007,
    )
    # Key rectangle
    opaque.add_line_strip_3d(
        np.array([[key_x0, 0.0], [key_x0, key_y1], [key_x1, key_y1], [key_x1, 0.0]], dtype=np.float32),
        lw,
        line_col,
        z_offset=0.008,
    )
    # Free-throw circle
    opaque.add_flat_ring((RIM_X, key_y1, 0.008), 1.80 - lw * 0.5, 1.80 + lw * 0.5, line_col, roughness=0.4, emissive=0.18, segs=48)
    # Restricted area semicircle
    opaque.add_flat_ring((RIM_X, RIM_Y, 0.008), 1.25 - lw * 0.5, 1.25 + lw * 0.5, line_col, roughness=0.4, emissive=0.18, segs=32, angle_start=0.0, angle_end=math.pi)
    # 3-Point Line (corner straights + 6.75m arc)
    arc_pts = np.array(
        [[corner_x_r, 0.0], [corner_x_r, y_corner]]
        + [[RIM_X + r_3pt * math.cos(float(a)), RIM_Y + r_3pt * math.sin(float(a))] for a in arc_angs]
        + [[corner_x_l, y_corner], [corner_x_l, 0.0]],
        dtype=np.float32,
    )
    opaque.add_line_strip_3d(arc_pts, 0.075, (0.98, 0.98, 0.99), z_offset=0.009, emissive=0.22)
    # Center-court semicircle
    opaque.add_flat_ring((RIM_X, COURT_L, 0.008), 1.80 - lw * 0.5, 1.80 + lw * 0.5, line_col, roughness=0.4, emissive=0.15, segs=36, angle_start=math.pi, angle_end=2.0 * math.pi)

    # 7. 3D Hoop Assembly (Stanchion + Boom + Padding + Rim + Glass Backboard)
    steel_dark = (0.14, 0.16, 0.21)
    pad_blue = (0.12, 0.24, 0.44)
    # Base weight & vertical post behind baseline (Y = -0.95)
    opaque.add_box((RIM_X, -1.35, 0.45), (0.90, 1.30, 0.90), pad_blue, roughness=0.55, rim=0.2)
    opaque.add_box((RIM_X, -0.78, 1.65), (0.28, 0.28, 3.30), pad_blue, roughness=0.50, rim=0.22)
    # Angled support boom up to backboard rear
    opaque.add_tapered_capsule(
        np.array([RIM_X, -0.75, 3.20], dtype=np.float32),
        np.array([RIM_X, BACKBOARD_Y - 0.08, 3.38], dtype=np.float32),
        0.09,
        0.07,
        steel_dark,
        roughness=0.35,
        rim=0.25,
    )
    # Rear H-frame brace behind glass
    opaque.add_box((RIM_X, BACKBOARD_Y - 0.05, 3.22), (0.55, 0.06, 0.45), steel_dark, roughness=0.32, rim=0.2)

    # Backboard white outer frame (4 thin bars) + red shooter's square (opaque crisp edges!)
    frame_col = (0.95, 0.96, 0.98)
    sq_col = (0.92, 0.22, 0.18)
    bw2 = BACKBOARD_W * 0.5
    bz0, bz1 = BACKBOARD_Z0, BACKBOARD_Z0 + BACKBOARD_H
    ft = 0.042
    opaque.add_box((RIM_X, BACKBOARD_Y, bz0 + ft * 0.5), (BACKBOARD_W, 0.036, ft), frame_col, roughness=0.3, emissive=0.18)
    opaque.add_box((RIM_X, BACKBOARD_Y, bz1 - ft * 0.5), (BACKBOARD_W, 0.036, ft), frame_col, roughness=0.3, emissive=0.18)
    opaque.add_box((RIM_X - bw2 + ft * 0.5, BACKBOARD_Y, (bz0 + bz1) * 0.5), (ft, 0.036, BACKBOARD_H), frame_col, roughness=0.3, emissive=0.18)
    opaque.add_box((RIM_X + bw2 - ft * 0.5, BACKBOARD_Y, (bz0 + bz1) * 0.5), (ft, 0.036, BACKBOARD_H), frame_col, roughness=0.3, emissive=0.18)
    # Shooter's square (0.59m x 0.45m, bottom at z = 3.05m)
    sq_w, sq_h, sq_t = 0.59, 0.45, 0.032
    sq_z0, sq_z1 = RIM_Z, RIM_Z + sq_h
    opaque.add_box((RIM_X, BACKBOARD_Y + 0.012, sq_z0 + sq_t * 0.5), (sq_w, 0.018, sq_t), sq_col, roughness=0.3, emissive=0.25)
    opaque.add_box((RIM_X, BACKBOARD_Y + 0.012, sq_z1 - sq_t * 0.5), (sq_w, 0.018, sq_t), sq_col, roughness=0.3, emissive=0.25)
    opaque.add_box((RIM_X - sq_w * 0.5 + sq_t * 0.5, BACKBOARD_Y + 0.012, (sq_z0 + sq_z1) * 0.5), (sq_t, 0.018, sq_h), sq_col, roughness=0.3, emissive=0.25)
    opaque.add_box((RIM_X + sq_w * 0.5 - sq_t * 0.5, BACKBOARD_Y + 0.012, (sq_z0 + sq_z1) * 0.5), (sq_t, 0.018, sq_h), sq_col, roughness=0.3, emissive=0.25)

    # Translucent frosted glass pane (rendered in translucent pass!)
    glass_col = (0.76, 0.88, 1.00)
    glass.add_quad(
        [RIM_X - bw2 + ft, BACKBOARD_Y + 0.008, bz0 + ft],
        [RIM_X + bw2 - ft, BACKBOARD_Y + 0.008, bz0 + ft],
        [RIM_X + bw2 - ft, BACKBOARD_Y + 0.008, bz1 - ft],
        [RIM_X - bw2 + ft, BACKBOARD_Y + 0.008, bz1 - ft],
        color=glass_col,
        roughness=0.12,
        rim=0.85,
        emissive=0.06,
        normal=np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    glass.add_quad(
        [RIM_X + bw2 - ft, BACKBOARD_Y - 0.008, bz0 + ft],
        [RIM_X - bw2 + ft, BACKBOARD_Y - 0.008, bz0 + ft],
        [RIM_X - bw2 + ft, BACKBOARD_Y - 0.008, bz1 - ft],
        [RIM_X + bw2 - ft, BACKBOARD_Y - 0.008, bz1 - ft],
        color=glass_col,
        roughness=0.12,
        rim=0.85,
        emissive=0.06,
        normal=np.array([0.0, -1.0, 0.0], dtype=np.float32),
    )

    # Metallic Orange Rim & Bracket
    rim_col = (0.98, 0.34, 0.06)
    opaque.add_box((RIM_X, BACKBOARD_Y + 0.08, RIM_Z - 0.015), (0.14, 0.16, 0.05), rim_col, roughness=0.28, rim=0.3)
    opaque.add_torus((RIM_X, RIM_Y, RIM_Z), RIM_RADIUS, 0.014, rim_col, roughness=0.24, rim=0.45, emissive=0.08)


def add_animated_3d_net(builder: MeshBuilder, swish_dt: float) -> None:
    """Build 12-strand woven 3D diamond basketball net that whips & flares on swish."""
    n_strands = 12
    levels = 5
    base_radii = [RIM_RADIUS * 0.96, RIM_RADIUS * 0.80, RIM_RADIUS * 0.68, RIM_RADIUS * 0.60, RIM_RADIUS * 0.56]
    base_z = [RIM_Z - 0.015, RIM_Z - 0.11, RIM_Z - 0.21, RIM_Z - 0.31, RIM_Z - 0.42]

    # Physics-like damped whip wave triggered when swish_dt >= 0
    ring_pts: list[list[np.ndarray]] = []
    for lv in range(levels):
        frac = lv / (levels - 1)
        r = base_radii[lv]
        z = base_z[lv]
        flare = 0.0
        lift = 0.0
        sway_x = 0.0
        if 0.0 <= swish_dt <= 1.2:
            # Traveling bulge + whip as ball drops through cylinder
            wave_phase = swish_dt * 11.5 - frac * 2.2
            env = math.exp(-swish_dt * 3.0) * math.sin(min(math.pi, max(0.0, swish_dt * 6.5)))
            flare = 0.095 * (frac ** 0.8) * max(0.0, math.sin(wave_phase)) * math.exp(-swish_dt * 2.2)
            lift = 0.085 * (frac ** 1.3) * env * max(0.0, math.sin(swish_dt * 9.5 - frac * 1.4))
            sway_x = 0.035 * frac * math.sin(swish_dt * 14.0 - frac * 2.0) * math.exp(-swish_dt * 2.5)
        pts_lv: list[np.ndarray] = []
        ang_off = (math.pi / n_strands) * (lv % 2)
        for s in range(n_strands):
            a = 2.0 * math.pi * (s / n_strands) + ang_off
            rr = r + flare
            pts_lv.append(np.array([RIM_X + rr * math.cos(a) + sway_x, RIM_Y + rr * math.sin(a), z + lift], dtype=np.float32))
        ring_pts.append(pts_lv)

    net_col = (0.93, 0.94, 0.96)
    rope_r = 0.0055
    for lv in range(levels - 1):
        for s in range(n_strands):
            p_top = ring_pts[lv][s]
            p_b1 = ring_pts[lv + 1][s]
            p_b2 = ring_pts[lv + 1][(s + (1 if lv % 2 == 0 else -1)) % n_strands]
            builder.add_tapered_capsule(p_top, p_b1, rope_r, rope_r, net_col, roughness=0.75, rim=0.2, emissive=0.06, slices=6, cap_stacks=1)
            builder.add_tapered_capsule(p_top, p_b2, rope_r, rope_r, net_col, roughness=0.75, rim=0.2, emissive=0.06, slices=6, cap_stacks=1)


# ---------------------------------------------------------------------------
# Articulated 3D Humanoid Skeleton & Pose Kinematics (Hero vs Faceless Clay)
# ---------------------------------------------------------------------------
def add_3d_player(
    opaque: MeshBuilder,
    fx: MeshBuilder,
    app: PlayerAppearance3D,
    pos_xy: tuple[float, float],
    facing_yaw: float,
    pose_mode: str,
    phase: float,
    jump_z: float = 0.0,
    speed_mps: float = 0.0,
    sim_t: float = 0.0,
    ball_pos: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Build sculpted 3D humanoid at (x, y, jump_z) facing yaw (rad, +X=0, +Y=pi/2).

    Returns key world joint positions (e.g., right_hand, head) for ball attachment / HUD.
    """
    px, py = float(pos_xy[0]), float(pos_xy[1])
    fwd = np.array([math.cos(facing_yaw), math.sin(facing_yaw), 0.0], dtype=np.float32)
    right = np.array([math.sin(facing_yaw), -math.cos(facing_yaw), 0.0], dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    rot_body = np.stack([right, fwd, up], axis=1)  # local X=right, Y=forward, Z=up

    def to_world(lx: float, ly: float, lz: float) -> np.ndarray:
        return np.array([px, py, jump_z], dtype=np.float32) + right * lx + fwd * ly + up * lz

    # Humanoid proportions (~1.84m athletic basketball player)
    crouch = 0.0
    torso_lean = 0.05
    stride = 0.0
    arm_pose = "idle"

    if pose_mode == "shooter":
        # phase: <0 gather/dip, 0..0.35 rising & release, 0.35..1.0 follow-through & land
        if phase < 0.0:
            dip = _smoothstep(-1.0, -0.25, phase) * (1.0 - 0.65 * _smoothstep(-0.25, 0.0, phase))
            crouch = 0.22 * dip
            torso_lean = 0.16 * dip
            arm_pose = "gather"
        elif phase <= 0.65:
            # Airborne release & gooseneck follow-through!
            crouch = 0.0
            torso_lean = -0.04  # subtle graceful fade/balance
            arm_pose = "release"
        else:
            land = _smoothstep(0.65, 1.0, phase)
            crouch = 0.10 * math.sin(land * math.pi)
            torso_lean = 0.06 * land
            arm_pose = "follow_down"
    elif pose_mode == "layup":
        # Explosive driving layup: hard drive -> one-foot takeoff knee-drive -> skyward scoop extension -> landing
        if phase < -0.25:
            crouch = 0.14
            torso_lean = 0.22
            stride = 0.34 * math.sin(sim_t * 10.5)
            arm_pose = "layup_gather"
        elif phase <= 0.65:
            crouch = 0.0
            torso_lean = 0.10
            arm_pose = "layup_release"
        else:
            land = _smoothstep(0.65, 1.0, phase)
            crouch = 0.14 * math.sin(land * math.pi)
            torso_lean = 0.08 * land
            arm_pose = "follow_down"
    elif pose_mode == "contest":
        # Close-out defender raising right arm to contest shooter
        crouch = 0.10 * (1.0 - _smoothstep(0.0, 0.35, phase))
        torso_lean = 0.10
        stride = 0.18 * math.sin(sim_t * 7.5)
        arm_pose = "contest"
    else:
        # Teammates / off-ball defenders moving smoothly at real ground velocity
        crouch = 0.06 if speed_mps > 0.6 else 0.03
        torso_lean = 0.08 if speed_mps > 1.2 else 0.03
        stride = min(0.32, speed_mps * 0.11) * math.sin(sim_t * (5.5 + speed_mps * 1.4) + hash(app.player_id) % 7)
        arm_pose = "jog"

    # Key joint heights
    hip_z = 0.94 - crouch
    chest_z = hip_z + 0.44
    neck_z = chest_z + 0.13
    head_z = neck_z + 0.14

    pelvis = to_world(0.0, 0.0, hip_z)
    chest = to_world(0.0, torso_lean * 0.35, chest_z)
    neck = to_world(0.0, torso_lean * 0.42, neck_z)
    head = to_world(0.0, torso_lean * 0.46, head_z)

    # Shoulders & Hips
    l_hip = to_world(-0.11, 0.0, hip_z - 0.03)
    r_hip = to_world(+0.11, 0.0, hip_z - 0.03)
    l_sh = to_world(-0.21, torso_lean * 0.34, chest_z + 0.04)
    r_sh = to_world(+0.21, torso_lean * 0.34, chest_z + 0.04)

    # Legs (knees & ankles)
    if pose_mode == "layup" and jump_z > 0.06:
        # Classic high-flying layup pose: right knee driven high toward chest, left takeoff leg extended down-back!
        drive_k = min(1.0, jump_z / 0.45)
        r_knee = to_world(+0.13, 0.34 * drive_k, hip_z + 0.06 * drive_k)
        r_ankle = to_world(+0.13, 0.14 * drive_k, max(0.22, hip_z - 0.34))
        l_knee = to_world(-0.12, -0.10 * drive_k, hip_z - 0.44)
        l_ankle = to_world(-0.13, -0.24 * drive_k, 0.06)
    elif pose_mode == "shooter" and jump_z > 0.06:
        # Natural airborne jump-shot leg stance (slight athletic stagger)
        l_knee = to_world(-0.12, 0.09, hip_z - 0.43)
        r_knee = to_world(+0.12, 0.13, hip_z - 0.42)
        l_ankle = to_world(-0.12, 0.03, 0.08)
        r_ankle = to_world(+0.13, 0.10, 0.07)
    else:
        knee_fwd = 0.07 + crouch * 0.72
        l_knee = to_world(-0.12, knee_fwd + stride * 0.65, max(0.38, hip_z * 0.50))
        r_knee = to_world(+0.12, knee_fwd - stride * 0.65, max(0.38, hip_z * 0.50))
        l_ankle = to_world(-0.12, stride, 0.08 + max(0.0, stride * 0.25))
        r_ankle = to_world(+0.12, -stride, 0.08 + max(0.0, -stride * 0.25))

    l_toe = l_ankle + fwd * 0.15 - up * 0.045
    r_toe = r_ankle + fwd * 0.15 - up * 0.045

    # Arms (elbows & wrists)
    if arm_pose == "layup_gather":
        g = _smoothstep(-1.0, -0.25, phase)
        r_elb = to_world(+0.22, 0.24, chest_z - 0.14 + 0.20 * g)
        r_wri = to_world(+0.14, 0.36, chest_z - 0.04 + 0.28 * g)
        l_elb = to_world(-0.24, 0.20, chest_z - 0.14 + 0.14 * g)
        l_wri = to_world(-0.12, 0.34, chest_z - 0.04 + 0.22 * g)
    elif arm_pose == "layup_release":
        # Skyward finger-roll / scoop layup arm extension + protective off-arm
        ext = _smoothstep(-0.22, 0.10, phase)
        r_elb = to_world(+0.14, 0.24 + 0.08 * ext, chest_z + 0.26 + 0.22 * ext)
        r_wri = to_world(+0.08, 0.30 + 0.12 * ext, chest_z + 0.54 + 0.32 * ext)
        l_elb = to_world(-0.28, 0.16, chest_z - 0.06)
        l_wri = to_world(-0.34, 0.26, chest_z + 0.06)
    elif arm_pose == "gather":
        g = _smoothstep(-0.85, 0.0, phase)
        r_elb = to_world(+0.23, 0.22 + 0.08 * g, chest_z - 0.12 + 0.28 * g)
        r_wri = to_world(+0.14, 0.34 + 0.06 * g, chest_z + 0.02 + 0.38 * g)
        l_elb = to_world(-0.22, 0.20 + 0.08 * g, chest_z - 0.12 + 0.26 * g)
        l_wri = to_world(-0.08, 0.33 + 0.05 * g, chest_z + 0.02 + 0.36 * g)
    elif arm_pose == "release":
        ext = _smoothstep(0.0, 0.14, phase)
        r_elb = to_world(+0.17, 0.25 + 0.09 * ext, chest_z + 0.22 + 0.16 * ext)
        r_wri = to_world(+0.10, 0.34 + 0.14 * ext, chest_z + 0.42 + 0.26 * ext)
        # Guide left hand stays raised gracefully beside release window
        l_elb = to_world(-0.22, 0.24, chest_z + 0.16 + 0.08 * ext)
        l_wri = to_world(-0.16, 0.36, chest_z + 0.36 + 0.10 * ext)
    elif arm_pose == "follow_down":
        dn = _smoothstep(0.65, 1.0, phase)
        r_elb = to_world(+0.22, 0.28 * (1.0 - 0.5 * dn), chest_z + 0.34 * (1.0 - dn) - 0.15 * dn)
        r_wri = to_world(+0.16, 0.42 * (1.0 - 0.6 * dn), chest_z + 0.62 * (1.0 - dn) - 0.28 * dn)
        l_elb = to_world(-0.24, 0.18 * (1.0 - dn), chest_z + 0.16 * (1.0 - dn) - 0.18 * dn)
        l_wri = to_world(-0.22, 0.22 * (1.0 - dn), chest_z + 0.28 * (1.0 - dn) - 0.32 * dn)
    elif arm_pose == "contest":
        raise_k = _smoothstep(-0.3, 0.15, phase)
        r_elb = to_world(+0.22, 0.18 + 0.10 * raise_k, chest_z + 0.04 + 0.28 * raise_k)
        r_wri = to_world(+0.18, 0.26 + 0.10 * raise_k, chest_z + 0.22 + 0.44 * raise_k)
        l_elb = to_world(-0.28, 0.12, chest_z - 0.12)
        l_wri = to_world(-0.34, 0.24, chest_z - 0.04)
    else:
        r_elb = to_world(+0.26, -stride * 0.55 + 0.06, chest_z - 0.20)
        r_wri = to_world(+0.24, -stride * 0.80 + 0.18, chest_z - 0.34)
        l_elb = to_world(-0.26, +stride * 0.55 + 0.06, chest_z - 0.20)
        l_wri = to_world(-0.24, +stride * 0.80 + 0.18, chest_z - 0.34)

    # Material palette: HERO FOCUS PLAYER vs FACELESS ARCHITECTURAL CLAY MANNEQUIN
    if app.is_focus:
        jersey_col = app.jersey_rgb  # crisp off-white for 29号
        shorts_col = app.shorts_rgb  # jet black shorts
        sleeve_col = (0.11, 0.13, 0.17)  # black athletic knee sleeves
        skin_col = (0.84, 0.67, 0.55)  # clean matte stylized tone (no uncanny face!)
        shoe_col = (0.16, 0.19, 0.25)
        rough_body = 0.58
        rim_k = 0.78  # warm hero golden Fresnel rim!
    else:
        # 无脸化素模 (Faceless architectural clay mannequin)
        base_clay = (0.72, 0.76, 0.82) if app.is_teammate else (0.34, 0.39, 0.47)
        shade_clay = (0.63, 0.67, 0.74) if app.is_teammate else (0.27, 0.32, 0.39)
        jersey_col = base_clay
        shorts_col = shade_clay
        sleeve_col = base_clay
        skin_col = base_clay
        shoe_col = shade_clay
        rough_body = 0.86
        rim_k = 0.20

    # --- Sculpted Body Geometry ---
    # Head & Neck (pure smooth faceless sculpture)
    opaque.add_ellipsoid(head, (0.095, 0.105, 0.125), skin_col, roughness=rough_body, rim=rim_k, rot_mat=rot_body, stacks=10, slices=16)
    opaque.add_tapered_capsule(chest + up * 0.07, head - up * 0.09, 0.062, 0.055, skin_col, roughness=rough_body, rim=rim_k, slices=10, cap_stacks=2)

    # Torso (athletic chest + tapered waist + pelvis)
    opaque.add_tapered_capsule(pelvis + up * 0.04, chest + up * 0.03, 0.155, 0.195, jersey_col, roughness=rough_body, rim=rim_k, slices=16, cap_stacks=4)
    opaque.add_ellipsoid(chest + up * 0.02, (0.22, 0.125, 0.13), jersey_col, roughness=rough_body, rim=rim_k, rot_mat=rot_body, stacks=8, slices=16)
    opaque.add_ellipsoid(pelvis, (0.165, 0.125, 0.115), shorts_col, roughness=rough_body, rim=rim_k, rot_mat=rot_body, stacks=8, slices=14)

    # Hero jersey details: crisp athletic tank trim + geometric '29' back & chest digits!
    if app.is_focus:
        accent = app.accent_rgb
        # Subtle collar / armhole navy piping
        opaque.add_tapered_capsule(l_sh + up * 0.04, r_sh + up * 0.04, 0.022, 0.022, accent, roughness=0.45, rim=0.35, slices=8, cap_stacks=1)
        # Draw crisp geometric 3D digits on chest (+fwd) and back (-fwd)
        num_str = app.jersey_number or "29"
        if num_str == "29":
            for side_sign in (-1.0, 1.0):
                # Place cleanly just outside the tapered torso capsule surface (r ~ 0.175)
                y_surf = side_sign * 0.188
                # Mirror horizontal on back so '29' reads left-to-right from behind!
                x_dir = 1.0 if side_sign < 0 else -1.0
                z_mid = (pelvis[2] + chest[2]) * 0.52 - jump_z
                segs_2 = [
                    ((-0.095, +0.075), (-0.025, +0.075)),
                    ((-0.025, +0.075), (-0.025, +0.005)),
                    ((-0.025, +0.005), (-0.095, +0.005)),
                    ((-0.095, +0.005), (-0.095, -0.070)),
                    ((-0.095, -0.070), (-0.025, -0.070)),
                ]
                segs_9 = [
                    ((+0.025, +0.075), (+0.095, +0.075)),
                    ((+0.095, +0.075), (+0.095, -0.070)),
                    ((+0.025, +0.075), (+0.025, +0.005)),
                    ((+0.025, +0.005), (+0.095, +0.005)),
                    ((+0.025, -0.070), (+0.095, -0.070)),
                ]
                for (ax, az), (bx, bz) in segs_2 + segs_9:
                    pa = to_world(ax * x_dir, torso_lean * 0.25 + y_surf, z_mid + az)
                    pb = to_world(bx * x_dir, torso_lean * 0.25 + y_surf, z_mid + bz)
                    opaque.add_tapered_capsule(pa, pb, 0.012, 0.012, accent, roughness=0.42, rim=0.20, slices=6, cap_stacks=1)

    # Shoulders & Arms
    opaque.add_ellipsoid(l_sh, (0.068, 0.068, 0.068), jersey_col if app.is_focus else skin_col, roughness=rough_body, rim=rim_k, stacks=6, slices=10)
    opaque.add_ellipsoid(r_sh, (0.068, 0.068, 0.068), jersey_col if app.is_focus else skin_col, roughness=rough_body, rim=rim_k, stacks=6, slices=10)
    opaque.add_tapered_capsule(l_sh, l_elb, 0.056, 0.046, skin_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)
    opaque.add_tapered_capsule(l_elb, l_wri, 0.044, 0.034, skin_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)
    opaque.add_tapered_capsule(r_sh, r_elb, 0.056, 0.046, skin_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)
    opaque.add_tapered_capsule(r_elb, r_wri, 0.044, 0.034, skin_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)
    # Hands
    opaque.add_ellipsoid(l_wri + _normalize(l_wri - l_elb) * 0.055, (0.042, 0.048, 0.032), skin_col, roughness=rough_body, rim=rim_k, stacks=6, slices=10)
    opaque.add_ellipsoid(r_wri + _normalize(r_wri - r_elb) * 0.055, (0.042, 0.048, 0.032), skin_col, roughness=rough_body, rim=rim_k, stacks=6, slices=10)

    # Legs (Shorts upper thigh + knee sleeves for focus player + calves + shoes)
    l_mid_thigh = _lerp(l_hip, l_knee, 0.62)
    r_mid_thigh = _lerp(r_hip, r_knee, 0.62)
    opaque.add_tapered_capsule(l_hip, l_mid_thigh, 0.095, 0.082, shorts_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)
    opaque.add_tapered_capsule(r_hip, r_mid_thigh, 0.095, 0.082, shorts_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)

    l_below_knee = _lerp(l_knee, l_ankle, 0.30)
    r_below_knee = _lerp(r_knee, r_ankle, 0.30)
    opaque.add_tapered_capsule(l_mid_thigh, l_below_knee, 0.068, 0.060, sleeve_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)
    opaque.add_tapered_capsule(r_mid_thigh, r_below_knee, 0.068, 0.060, sleeve_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)

    opaque.add_tapered_capsule(l_below_knee, l_ankle, 0.056, 0.042, skin_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)
    opaque.add_tapered_capsule(r_below_knee, r_ankle, 0.056, 0.042, skin_col, roughness=rough_body, rim=rim_k, slices=12, cap_stacks=3)

    # Sneakers
    opaque.add_tapered_capsule(l_ankle - up * 0.03, l_toe, 0.050, 0.044, shoe_col, roughness=0.45, rim=rim_k * 0.5, slices=10, cap_stacks=2)
    opaque.add_tapered_capsule(r_ankle - up * 0.03, r_toe, 0.050, 0.044, shoe_col, roughness=0.45, rim=rim_k * 0.5, slices=10, cap_stacks=2)

    # Soft Contact Shadow on Court Floor (shrinks softly as player jumps!)
    sh_scale = max(0.55, 1.0 - jump_z * 0.55)
    fx.add_flat_disk((px, py, 0.011), 0.34 * sh_scale, color=(0.03, 0.05, 0.09), roughness=1.0, emissive=0.0, segs=24)

    # Hero Floor Spotlight Ring beneath focus player
    if app.is_focus:
        pulse = 0.04 * math.sin(sim_t * 6.0)
        fx.add_flat_ring((px, py, 0.014), 0.48 + pulse, 0.57 + pulse, (1.0, 0.72, 0.18), roughness=0.2, emissive=1.1, segs=48)
        fx.add_flat_ring((px, py, 0.013), 0.66 + pulse * 1.4, 0.70 + pulse * 1.4, (1.0, 0.56, 0.10), roughness=0.2, emissive=0.7, segs=48)

    return {"head": head, "right_hand": r_wri + up * 0.09, "chest": chest}


# ---------------------------------------------------------------------------
# 3D Shot Arc Ribbon Builder
# ---------------------------------------------------------------------------
def add_3d_shot_ribbon(
    ribbon_builder: MeshBuilder,
    traj: ShotTrajectory3D,
    t_current: float,
    camera_eye: np.ndarray,
    preview_full: bool = False,
) -> None:
    """Add glowing 3D parabolic shot ribbon behind the ball (and faint preview arc in bullet-time)."""
    is_three = traj.points >= 3
    core_col = (1.00, 0.86, 0.32) if is_three else (1.00, 0.58, 0.20)
    preview_col = (0.98, 0.74, 0.25) if is_three else (0.95, 0.50, 0.18)

    def _emit_arc(t0: float, t1: float, width: float, col: tuple[float, float, float], emissive: float, steps: int = 44) -> None:
        if t1 <= t0 + 1e-4:
            return
        ts = np.linspace(t0, t1, steps + 1)
        pts = np.array([traj.ball_pos(float(ti)) for ti in ts], dtype=np.float32)
        for i in range(steps):
            a, b = pts[i], pts[i + 1]
            tang = _normalize(b - a)
            view_dir = _normalize(camera_eye - (a + b) * 0.5)
            side = _normalize(np.cross(tang, view_dir))
            # Taper width at tail
            u0 = i / steps
            u1 = (i + 1) / steps
            w0 = width * (0.35 + 0.65 * u0)
            w1 = width * (0.35 + 0.65 * u1)
            ribbon_builder.add_quad(
                a - side * w0,
                b - side * w1,
                b + side * w1,
                a + side * w0,
                color=col,
                roughness=0.1,
                rim=0.0,
                emissive=emissive,
                normal=view_dir,
            )

    # During bullet-time orbit, show a dashed/segmented golden ballistic trajectory preview!
    if preview_full:
        if traj.is_bank_shot and traj.t_bank is not None:
            dt1 = traj.t_bank - traj.t_release
            for k in range(15):
                u_a = k / 15.0
                u_b = (k + 0.55) / 15.0
                _emit_arc(traj.t_release + u_a * dt1, traj.t_release + u_b * dt1, 0.036, preview_col, emissive=0.95, steps=3)
            # Highlight rebound preview segment from glass to rim in bright cyan-gold!
            _emit_arc(traj.t_bank, traj.t_swish - 0.005, 0.042, (0.62, 0.94, 1.00), emissive=1.15, steps=8)
        else:
            dt_f = traj.t_swish - traj.t_release
            n_dashes = 18
            for k in range(n_dashes):
                u_a = k / n_dashes
                u_b = (k + 0.55) / n_dashes
                _emit_arc(traj.t_release + u_a * dt_f, traj.t_release + u_b * dt_f, 0.036, preview_col, emissive=0.95, steps=3)

    # Solid glowing trail behind the live ball (breaks sharply at backboard glass on bank shots!)
    t_end = min(t_current, traj.t_swish - 0.008)
    if t_end > traj.t_release + 0.01:
        if traj.is_bank_shot and traj.t_bank is not None:
            t_seg1_end = min(t_end, traj.t_bank)
            if t_seg1_end > traj.t_release + 0.01:
                _emit_arc(traj.t_release, t_seg1_end, 0.055, core_col, emissive=1.35, steps=44)
            if t_end > traj.t_bank + 0.005:
                _emit_arc(traj.t_bank, t_end, 0.060, (0.68, 0.96, 1.00), emissive=1.45, steps=16)
        else:
            _emit_arc(traj.t_release, t_end, 0.055, core_col, emissive=1.35, steps=48)


# ---------------------------------------------------------------------------
# ModernGL GPU 3D Renderer (MSAA 4x, Studio Lighting + Fresnel + Glass + Glow)
# ---------------------------------------------------------------------------
BG_VERT_SHADER = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.999, 1.0);
}
"""

BG_FRAG_SHADER = """
#version 330
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 top_col = vec3(0.028, 0.045, 0.088);
    vec3 mid_col = vec3(0.062, 0.098, 0.172);
    vec3 bot_col = vec3(0.032, 0.048, 0.085);
    vec3 col = mix(bot_col, mid_col, smoothstep(0.0, 0.48, v_uv.y));
    col = mix(col, top_col, smoothstep(0.48, 1.0, v_uv.y));

    // Soft overhead arena floodlight halos
    vec2 g1 = (v_uv - vec2(0.24, 0.88)) * vec2(1.4, 2.2);
    vec2 g2 = (v_uv - vec2(0.52, 0.92)) * vec2(1.2, 2.0);
    vec2 g3 = (v_uv - vec2(0.78, 0.87)) * vec2(1.4, 2.2);
    float halo = exp(-dot(g1, g1) * 4.5) * 0.22
               + exp(-dot(g2, g2) * 3.8) * 0.26
               + exp(-dot(g3, g3) * 4.5) * 0.20;
    col += vec3(0.65, 0.78, 1.0) * halo;
    f_color = vec4(col, 1.0);
}
"""

SCENE_VERT_SHADER = """
#version 330
uniform mat4 u_mvp;
in vec3 in_pos;
in vec3 in_norm;
in vec3 in_col;
in vec3 in_mat; // roughness, rim_strength, emissive

out vec3 v_pos;
out vec3 v_norm;
out vec3 v_col;
out vec3 v_mat;

void main() {
    v_pos = in_pos;
    v_norm = normalize(in_norm);
    v_col = in_col;
    v_mat = in_mat;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

SCENE_FRAG_SHADER = """
#version 330
uniform vec3 u_eye;
uniform float u_alpha;
uniform vec3 u_rim_tint;

in vec3 v_pos;
in vec3 v_norm;
in vec3 v_col;
in vec3 v_mat;

out vec4 f_color;

void main() {
    vec3 N = normalize(v_norm);
    vec3 V = normalize(u_eye - v_pos);
    float rough = clamp(v_mat.x, 0.08, 1.0);
    float rim_k = v_mat.y;
    float emis = v_mat.z;

    // 3-point studio arena lighting
    vec3 L1 = normalize(vec3(7.5, 4.2, 11.5) - v_pos);   // Warm overhead main key
    vec3 L2 = normalize(vec3(-4.0, 11.5, 6.5) - v_pos);  // Cool arena fill
    vec3 L3 = normalize(vec3(18.0, 10.0, 5.5) - v_pos);  // Side rim fill

    // Soft wrapped diffuse for gallery-grade clay & athletic materials
    float d1 = max(dot(N, L1) * 0.72 + 0.28, 0.0);
    float d2 = max(dot(N, L2), 0.0);
    float d3 = max(dot(N, L3), 0.0);

    vec3 H1 = normalize(L1 + V);
    float spec_pow = mix(72.0, 6.0, rough);
    float spec_amp = mix(0.55, 0.04, rough);
    float s1 = pow(max(dot(N, H1), 0.0), spec_pow) * spec_amp;

    // Subtle ground-plane arena spotlight pool vignette
    float dist_court = length((v_pos.xy - vec2(6.5, 4.2)) * vec2(0.08, 0.09));
    float spot = clamp(1.12 - dist_court * 0.38, 0.42, 1.12);

    // Subtle upward hemisphere ambient occlusion
    float hemi = clamp(N.z * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = mix(vec3(0.11, 0.14, 0.20), vec3(0.24, 0.28, 0.36), hemi);

    vec3 lit = v_col * (
        ambient
        + vec3(0.95, 0.92, 0.87) * d1 * 0.82 * spot
        + vec3(0.55, 0.70, 0.96) * d2 * 0.28
        + vec3(0.85, 0.75, 0.68) * d3 * 0.18
    ) + vec3(1.0, 0.97, 0.92) * s1 * spot;

    // Fresnel Rim Lighting (Hero golden glow / Glass edge reflection)
    float fres = pow(1.0 - max(dot(N, V), 0.0), 2.8);
    lit += u_rim_tint * fres * rim_k;

    // Emissive boost (3PT line, glowing ribbon, spotlight ring)
    lit += v_col * emis;

    // Gentle Filmic tone-mapping & gamma lift
    lit = lit / (lit + vec3(0.85));
    lit = pow(clamp(lit, 0.0, 1.0), vec3(0.92));

    float out_a = u_alpha;
    if (u_alpha < 0.99) {
        out_a = clamp(u_alpha + fres * 0.42, 0.0, 0.92);
    }
    f_color = vec4(lit, out_a);
}
"""


class ModernGLShotRenderer:
    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height
        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.DEPTH_TEST)

        # 4x MSAA render target + resolve FBO
        self.msaa_color = self.ctx.renderbuffer((width, height), components=4, samples=4)
        self.msaa_depth = self.ctx.depth_renderbuffer((width, height), samples=4)
        self.fbo_msaa = self.ctx.framebuffer(color_attachments=[self.msaa_color], depth_attachment=self.msaa_depth)

        self.resolve_tex = self.ctx.texture((width, height), components=4)
        self.fbo_resolve = self.ctx.framebuffer(color_attachments=[self.resolve_tex])

        # Programs
        self.bg_prog = self.ctx.program(vertex_shader=BG_VERT_SHADER, fragment_shader=BG_FRAG_SHADER)
        self.scene_prog = self.ctx.program(vertex_shader=SCENE_VERT_SHADER, fragment_shader=SCENE_FRAG_SHADER)

        quad = np.array([-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        self.bg_vbo = self.ctx.buffer(quad.tobytes())
        self.bg_vao = self.ctx.simple_vertex_array(self.bg_prog, self.bg_vbo, "in_pos")

        # Build static 3D court + hoop geometry once
        static_opaque = MeshBuilder()
        static_glass = MeshBuilder()
        build_static_court_and_hoop(static_opaque, static_glass)

        opaque_arr = static_opaque.build()
        glass_arr = static_glass.build()
        self.court_vbo = self.ctx.buffer(opaque_arr.tobytes())
        self.court_vao = self.ctx.vertex_array(
            self.scene_prog,
            [(self.court_vbo, "3f 3f 3f 3f", "in_pos", "in_norm", "in_col", "in_mat")],
        )
        self.glass_vbo = self.ctx.buffer(glass_arr.tobytes())
        self.glass_vao = self.ctx.vertex_array(
            self.scene_prog,
            [(self.glass_vbo, "3f 3f 3f 3f", "in_pos", "in_norm", "in_col", "in_mat")],
        )

        # GPU-skinned Mixamo Xbot athlete drawer & continuous 6,890-vert SMPL drawer
        self.athlete_drawer: Optional[GPUSkinnedAthleteDrawer] = None
        if DEFAULT_GLB_PATH.is_file():
            self.athlete_drawer = GPUSkinnedAthleteDrawer(self.ctx, DEFAULT_GLB_PATH)
        self.smpl_drawer: Optional[GPUSMPLMeshDrawer] = None

    def init_smpl_drawer(self, v_template: np.ndarray, faces: np.ndarray) -> None:
        if self.smpl_drawer is not None:
            self.smpl_drawer.release()
        self.smpl_drawer = GPUSMPLMeshDrawer(self.ctx, v_template, faces)

    def _draw_dynamic(self, data: np.ndarray, alpha: float, rim_tint: tuple[float, float, float], additive: bool = False) -> None:
        if data.shape[0] == 0:
            return
        vbo = self.ctx.buffer(data.tobytes())
        vao = self.ctx.vertex_array(self.scene_prog, [(vbo, "3f 3f 3f 3f", "in_pos", "in_norm", "in_col", "in_mat")])
        self.scene_prog["u_alpha"].value = alpha
        self.scene_prog["u_rim_tint"].value = rim_tint
        if additive:
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        else:
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        vao.render(moderngl.TRIANGLES)
        vao.release()
        vbo.release()

    def render_frame(
        self,
        eye: np.ndarray,
        target: np.ndarray,
        fov_deg: float,
        dynamic_opaque: np.ndarray,
        shadows_data: np.ndarray,
        ribbon_data: np.ndarray,
        skinned_players: Optional[list[dict[str, Any]]] = None,
        smpl_players: Optional[list[dict[str, Any]]] = None,
    ) -> np.ndarray:
        """Render one RGB uint8 frame on GPU (with optional SMPL or Mixamo Xbot athletes)."""
        self.fbo_msaa.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.03, 0.05, 0.09, 1.0, depth=1.0)

        # Pass 1: Studio arena gradient background
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        self.bg_vao.render(moderngl.TRIANGLES)

        # Camera MVP
        proj = _perspective(fov_deg, self.width / self.height, 0.15, 120.0)
        view = _look_at(eye, target)
        mvp = (proj @ view).astype(np.float32)
        # OpenGL expects column-major matrices -> transpose before bytes
        self.scene_prog["u_mvp"].write(mvp.T.tobytes())
        self.scene_prog["u_eye"].value = (float(eye[0]), float(eye[1]), float(eye[2]))

        # Pass 2: Opaque Static Court + Dynamic Ball/Net + Real SMPL / Rigged Athletes
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)
        self.scene_prog["u_alpha"].value = 1.0
        self.scene_prog["u_rim_tint"].value = (0.75, 0.85, 1.0)
        self.court_vao.render(moderngl.TRIANGLES)

        self._draw_dynamic(dynamic_opaque, alpha=1.0, rim_tint=(1.00, 0.72, 0.28), additive=False)

        if smpl_players and self.smpl_drawer is not None:
            for sp in smpl_players:
                self.smpl_drawer.draw_smpl(
                    mvp=mvp,
                    eye=eye,
                    verts_local=sp["verts"],
                    world_offset=sp["offset"],
                    is_hero=sp["is_hero"],
                    is_teammate=sp["is_teammate"],
                    jersey_rgb=sp["jersey_rgb"],
                    shorts_rgb=sp["shorts_rgb"],
                    accent_rgb=sp["accent_rgb"],
                    has_num_29=sp["has_num_29"],
                )
        elif skinned_players and self.athlete_drawer is not None:
            for sp in skinned_players:
                self.athlete_drawer.draw_player(
                    mvp=mvp,
                    eye=eye,
                    px=sp["px"],
                    py=sp["py"],
                    jump_z=sp["jump_z"],
                    facing_yaw=sp["yaw"],
                    skin_mats=sp["bones"],
                    is_hero=sp["is_hero"],
                    is_teammate=sp["is_teammate"],
                    jersey_rgb=sp["jersey_rgb"],
                    shorts_rgb=sp["shorts_rgb"],
                    accent_rgb=sp["accent_rgb"],
                    has_num_29=sp["has_num_29"],
                )

        # Pass 3: Soft Floor Shadows + Translucent Glass Backboard + Glowing 3D FX
        self.ctx.enable(moderngl.BLEND)
        self.ctx.depth_mask = False

        # Soft shadows & floor rings
        self._draw_dynamic(shadows_data, alpha=0.58, rim_tint=(1.0, 0.75, 0.25), additive=False)

        # Translucent glass backboard
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.scene_prog["u_alpha"].value = 0.22
        self.scene_prog["u_rim_tint"].value = (0.85, 0.94, 1.0)
        self.glass_vao.render(moderngl.TRIANGLES)

        # Additive glowing shot arc ribbon & shockwave
        self._draw_dynamic(ribbon_data, alpha=0.82, rim_tint=(1.0, 0.85, 0.35), additive=True)

        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)

        # Resolve MSAA -> RGB numpy array (flip vertical OpenGL -> image top-down)
        self.ctx.copy_framebuffer(self.fbo_resolve, self.fbo_msaa)
        raw = self.resolve_tex.read()
        img = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 4))
        return np.ascontiguousarray(img[::-1, :, :3])

    def release(self) -> None:
        if self.smpl_drawer is not None:
            self.smpl_drawer.release()
        if self.athlete_drawer is not None:
            self.athlete_drawer.release()
        for obj in (
            self.court_vao,
            self.court_vbo,
            self.glass_vao,
            self.glass_vbo,
            self.bg_vao,
            self.bg_vbo,
            self.bg_prog,
            self.scene_prog,
            self.fbo_msaa,
            self.msaa_color,
            self.msaa_depth,
            self.fbo_resolve,
            self.resolve_tex,
            self.ctx,
        ):
            try:
                obj.release()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Telemetry Parsing, Player Track Interpolation & Ballistics Reconstruction
# ---------------------------------------------------------------------------
def _detect_bank_shot_from_telemetry(
    data: dict[str, Any],
    t_release: float,
    t_swish_hint: float,
) -> Optional[tuple[float, np.ndarray, float]]:
    """Automatically detect a backboard bank shot from ball detections + calibrated backboard/rim boxes.

    Returns ``(t_bank, bank_pos_3d, t_swish_refined)`` when a clear backboard kiss + rebound
    into the rim is observed, or ``None`` for a direct swish.
    """
    cal = data.get("calibration") or {}
    bb = cal.get("backboard_bbox")
    rim = cal.get("rim_bbox")
    if not bb or not rim or len(bb) < 4 or len(rim) < 4:
        return None
    img_w = float(cal.get("image_width") or 1920.0)
    img_h = float(cal.get("image_height") or 1080.0)
    bb_x0, bb_y0, bb_x1, bb_y1 = [float(v) for v in bb[:4]]
    r_x0, r_y0, r_x1, r_y1 = [float(v) for v in rim[:4]]
    bb_w = max(10.0, bb_x1 - bb_x0)
    bb_h = max(10.0, bb_y1 - bb_y0)
    rim_cx = 0.5 * (r_x0 + r_x1)
    rim_w = max(10.0, r_x1 - r_x0)

    # Gather ball bbox centers in pixel coordinates around the shot end window
    pts: list[tuple[float, float, float]] = []
    for fr in data.get("frames", []):
        ft = float(fr["t"])
        if ft < t_release + 0.25 or ft > t_swish_hint + 0.65:
            continue
        b = fr.get("ball")
        if not b or not b.get("bbox"):
            continue
        bx = b["bbox"]
        cx = 0.5 * (float(bx[0]) + float(bx[2])) * img_w
        cy = 0.5 * (float(bx[1]) + float(bx[3])) * img_h
        pts.append((ft, cx, cy))

    if len(pts) < 5:
        return None

    # Find candidate frame inside backboard box & above rim top where the ball hits glass
    # Case A (Jump-shot bank): descending off-center into backboard & rebounding horizontally toward rim.
    # Case B (Soft bank layup): rising up into backboard above rim, kissing glass at vertical peak (vy flips <0 -> >0) and dropping into rim!
    best_score = 0.0
    best_idx = -1
    for i in range(2, len(pts) - 2):
        ti, cxi, cyi = pts[i]
        # Must be inside backboard region (slight 10px margin) and clearly above rim lip
        if not (bb_x0 - 10.0 <= cxi <= bb_x1 + 10.0 and bb_y0 - 8.0 <= cyi <= r_y0 - 10.0):
            continue
        dt_prev = max(0.02, ti - pts[i - 2][0])
        dt_next = max(0.02, pts[i + 2][0] - ti)
        vx_pre = (cxi - pts[i - 2][1]) / dt_prev
        vy_pre = (cyi - pts[i - 2][2]) / dt_prev
        vx_post = (pts[i + 2][1] - cxi) / dt_next
        vy_post = (pts[i + 2][2] - cyi) / dt_next

        drops_in = any(
            (0.06 <= pts[j][0] - ti <= 0.42) and (pts[j][2] >= r_y0 - 4.0) and (abs(pts[j][1] - rim_cx) <= rim_w * 1.05)
            for j in range(i + 1, min(len(pts), i + 12))
        )
        if not drops_in:
            continue

        lat_off = abs(cxi - rim_cx)
        toward_rim = (rim_cx - cxi) * vx_post > 0.0
        dvx = abs(vx_post - vx_pre)
        v1 = np.array([vx_pre, vy_pre], dtype=np.float32)
        v2 = np.array([vx_post, vy_post], dtype=np.float32)
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        cos_a = float(np.dot(v1, v2) / max(n1 * n2, 1e-4))
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))

        score = 0.0
        # Case A: Descending bank shot off glass
        if vy_pre >= 60.0 and lat_off >= 0.35 * rim_w and toward_rim and (dvx >= 90.0 or ang_deg >= 12.0):
            score = (dvx / 120.0) + (ang_deg / 15.0) + (lat_off / rim_w) + 2.0
        # Case B: Rising soft bank layup kissing the glass near apex & reversing downward into rim
        elif vy_pre <= 25.0 and vy_post >= 45.0 and (ang_deg >= 25.0 or (vx_pre * vx_post < 0.0)):
            score = 3.2 + (ang_deg / 30.0) + (max(0.0, vy_post - vy_pre) / 200.0)

        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx < 0 or best_score < 2.8:
        return None

    t_bank, hit_x, hit_y = pts[best_idx]
    # Find refined rim-entry moment right after backboard kiss (ball crossing center of rim cylinder)
    t_swish_ref = t_bank + 0.17
    rim_mid_y = r_y0 + 0.45 * max(12.0, r_y1 - r_y0)
    for j in range(best_idx + 1, min(len(pts), best_idx + 12)):
        if pts[j][2] >= rim_mid_y:
            t_prev, _, y_prev = pts[j - 1]
            t_cur, _, y_cur = pts[j]
            frac = max(0.0, min(1.0, (rim_mid_y - y_prev) / max(1.0, y_cur - y_prev)))
            t_swish_ref = t_prev + frac * (t_cur - t_prev)
            break
    t_swish_ref = max(t_bank + 0.15, min(t_bank + 0.30, t_swish_ref))

    # Map pixel impact inside backboard_bbox -> 3D FIBA glass backboard surface (Y = BACKBOARD_Y + BALL_RADIUS)
    # Note: screen-left (hit_x < rim_cx) corresponds to +X > RIM_X in our camera-aligned 3D court!
    u_rel = (rim_cx - hit_x) / bb_w
    bank_x = max(RIM_X - 0.65, min(RIM_X + 0.65, RIM_X + u_rel * BACKBOARD_W * 0.68))
    v_bb = (bb_y1 - hit_y) / bb_h
    bank_z = max(RIM_Z + 0.16, min(BACKBOARD_Z0 + BACKBOARD_H - 0.14, BACKBOARD_Z0 + v_bb * BACKBOARD_H))
    bank_pos = np.array([bank_x, BACKBOARD_Y + BALL_RADIUS, bank_z], dtype=np.float32)
    return (float(t_bank), bank_pos, float(t_swish_ref))


def _extract_shot_scene_data(spec: ShotHighlightSpec) -> tuple[
    ShotTrajectory3D,
    dict[str, PlayerAppearance3D],
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    data = json.loads(spec.telemetry_path.read_text(encoding="utf-8"))
    events = data.get("events", [])
    players_meta = {p["id"]: p for p in data.get("players", [])}

    # Pick target SCORE event
    target_ev = None
    if spec.event_id:
        for e in events:
            if e.get("id") == spec.event_id:
                target_ev = e
                break
    if target_ev is None:
        for e in events:
            if e.get("type") == "SCORE" and (spec.focus_player_id is None or e.get("player_id") == spec.focus_player_id):
                target_ev = e
                break
    if target_ev is None:
        raise ValueError("No matching SCORE event found in telemetry.")

    shooter_id = spec.focus_player_id or str(target_ev["player_id"])
    shooter_meta = players_meta.get(shooter_id, {})
    shooter_name = str(shooter_meta.get("name", shooter_id))
    points = int(target_ev.get("points", 2))

    # Find linked assist if present
    assist_name = None
    for e in events:
        if e.get("type") == "ASSIST" and e.get("linked_event_id") == target_ev.get("id"):
            assist_name = str(players_meta.get(e.get("player_id", ""), {}).get("name", ""))
            break

    # Determine release & swish timestamps
    t_ev = float(target_ev["t"])
    t_release = float(spec.t_release) if spec.t_release is not None else max(0.5, t_ev - 0.95)
    t_swish = float(spec.t_swish) if spec.t_swish is not None else t_ev

    # Collect tracked player court positions strictly inside the rendered play window
    win0, win1 = max(0.0, t_release - 1.45), t_swish + 1.55
    raw_tracks: dict[str, list[tuple[float, float, float]]] = {}
    for fr in data.get("frames", []):
        ft = float(fr["t"])
        if ft < win0 or ft > win1:
            continue
        for p in fr.get("players", []):
            pid = str(p["id"])
            # Mirror X relative to camera looking from +Y toward baseline (Y=0)
            # so telemetry x_norm=0 (screen-left) sits on screen-left in 3D too!
            x_m = max(0.35, min(COURT_W - 0.35, (1.0 - float(p["x"])) * COURT_W))
            y_m = max(0.35, min(COURT_L - 0.35, float(p["y"]) * COURT_L))
            raw_tracks.setdefault(pid, []).append((ft, x_m, y_m))

    # Smooth tracks & keep active players near the play
    smooth_tracks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, pts in raw_tracks.items():
        if len(pts) < 4 and pid != shooter_id:
            continue
        pts.sort(key=lambda r: r[0])
        ts = np.array([r[0] for r in pts], dtype=np.float32)
        xs = np.array([r[1] for r in pts], dtype=np.float32)
        ys = np.array([r[2] for r in pts], dtype=np.float32)
        # Moving-average smoothing (window 5) for buttery 3D gliding
        if len(xs) >= 5:
            k = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)
            xs = np.convolve(np.pad(xs, 2, mode="edge"), k, mode="valid")
            ys = np.convolve(np.pad(ys, 2, mode="edge"), k, mode="valid")
        smooth_tracks[pid] = (ts, xs, ys)

    # Shooter release position in 3D FIBA meters
    if shooter_id in smooth_tracks:
        ts, xs, ys = smooth_tracks[shooter_id]
        sx = float(np.interp(t_release, ts, xs))
        sy = float(np.interp(t_release, ts, ys))
    else:
        sxy = target_ev.get("shot_xy") or [0.2, 0.35]
        sx, sy = (1.0 - float(sxy[0])) * COURT_W, float(sxy[1]) * COURT_L

    # Compute facing unit vector from shooter to rim
    to_rim = np.array([RIM_X - sx, RIM_Y - sy, 0.0], dtype=np.float32)
    dist_m = float(np.linalg.norm(to_rim[:2]))
    to_rim_u = _normalize(to_rim)
    is_layup = (points == 2) and (dist_m <= 2.85)

    # Release point: layups extend high near the rim (~2.68m), jump shots ~2.48m
    rel_z = 2.68 if is_layup else 2.48
    rel_fwd = 0.26 if is_layup else 0.32
    release_pos = np.array([sx + to_rim_u[0] * rel_fwd, sy + to_rim_u[1] * rel_fwd, rel_z], dtype=np.float32)
    rim_pos = np.array([RIM_X, RIM_Y, RIM_Z], dtype=np.float32)

    # Automatically detect whether the real shot banked off the glass backboard!
    bank_info = _detect_bank_shot_from_telemetry(data, t_release, t_swish)
    bank_pos = None
    t_bank = None
    vel_rebound = None

    if bank_info is not None:
        t_bank, bank_pos, t_swish_auto = bank_info
        # Align swish slightly after detected bank kiss so rebound into rim matches real video!
        t_swish = max(t_swish, t_swish_auto)
        dt1 = max(0.22, t_bank - t_release)
        dt2 = max(0.14, t_swish - t_bank)
        vx = (float(bank_pos[0]) - float(release_pos[0])) / dt1
        vy = (float(bank_pos[1]) - float(release_pos[1])) / dt1
        vz = (float(bank_pos[2]) - float(release_pos[2]) + 0.5 * GRAVITY * dt1 * dt1) / dt1
        vel0 = np.array([vx, vy, vz], dtype=np.float32)

        rvx = (float(rim_pos[0]) - float(bank_pos[0])) / dt2
        rvy = (float(rim_pos[1]) - float(bank_pos[1])) / dt2
        rvz = (float(rim_pos[2]) - float(bank_pos[2]) + 0.5 * GRAVITY * dt2 * dt2) / dt2
        vel_rebound = np.array([rvx, rvy, rvz], dtype=np.float32)

        t_apex = max(0.0, vz / GRAVITY)
        apex_z = float(release_pos[2] + vz * t_apex - 0.5 * GRAVITY * t_apex * t_apex)
        v_horiz = math.hypot(vx, vy)
        launch_deg = math.degrees(math.atan2(vz, max(v_horiz, 1e-4)))
        vz_end = rvz - GRAVITY * dt2
        entry_deg = math.degrees(math.atan2(abs(vz_end), max(math.hypot(rvx, rvy), 1e-4)))
    else:
        dt_flight = max(0.32 if is_layup else 0.55, t_swish - t_release)
        vx = (rim_pos[0] - release_pos[0]) / dt_flight
        vy = (rim_pos[1] - release_pos[1]) / dt_flight
        vz = (rim_pos[2] - release_pos[2] + 0.5 * GRAVITY * dt_flight * dt_flight) / dt_flight
        vel0 = np.array([vx, vy, vz], dtype=np.float32)

        t_apex = max(0.0, vz / GRAVITY)
        apex_z = float(release_pos[2] + vz * t_apex - 0.5 * GRAVITY * t_apex * t_apex)
        v_horiz = math.hypot(vx, vy)
        launch_deg = math.degrees(math.atan2(vz, max(v_horiz, 1e-4)))
        vz_end = vz - GRAVITY * dt_flight
        entry_deg = math.degrees(math.atan2(abs(vz_end), max(v_horiz, 1e-4)))

    traj = ShotTrajectory3D(
        release_pos=release_pos,
        rim_pos=rim_pos,
        vel0=vel0,
        t_release=t_release,
        t_swish=t_swish,
        apex_z=apex_z,
        distance_m=dist_m,
        launch_deg=launch_deg,
        entry_deg=entry_deg,
        points=points,
        shooter_id=shooter_id,
        shooter_name=shooter_name,
        assist_name=assist_name,
        bank_pos=bank_pos,
        t_bank=t_bank,
        vel_rebound=vel_rebound,
        is_layup=is_layup,
    )

    # Build appearances: Hero Focus Player gets real matched palette, others are faceless clay mannequins!
    appearances: dict[str, PlayerAppearance3D] = {}
    for pid in smooth_tracks:
        pmeta = players_meta.get(pid, {})
        pname = str(pmeta.get("name", pid))
        is_focus = pid == shooter_id
        # Infer teammate vs defender roughly from jersey name/color cues
        is_teammate = is_focus or ("白" in pname) or (assist_name is not None and pname == assist_name)
        if is_focus:
            appearances[pid] = PlayerAppearance3D(
                player_id=pid,
                name=pname,
                is_focus=True,
                is_teammate=True,
                jersey_rgb=(0.94, 0.95, 0.97),  # Crisp white #29 jersey
                shorts_rgb=(0.12, 0.14, 0.18),  # Jet black shorts
                accent_rgb=(0.14, 0.22, 0.42),  # Navy #29 trim
                jersey_number="29" if "29" in pname else "",
            )
        else:
            appearances[pid] = PlayerAppearance3D(
                player_id=pid,
                name=pname,
                is_focus=False,
                is_teammate=is_teammate,
                jersey_rgb=(0.72, 0.76, 0.82) if is_teammate else (0.34, 0.39, 0.47),
                shorts_rgb=(0.64, 0.68, 0.74) if is_teammate else (0.28, 0.32, 0.39),
                accent_rgb=(0.55, 0.60, 0.68),
            )

    return traj, appearances, smooth_tracks


# ---------------------------------------------------------------------------
# Broadcast HUD Overlay (Pillow, crisp Chinese typography, minimal sports style)
# ---------------------------------------------------------------------------
def _apply_broadcast_hud(
    frame_rgb: np.ndarray,
    fonts: FontManager,
    traj: ShotTrajectory3D,
    act_label: str,
    sim_t: float,
    show_metrics: bool,
    show_swish_badge: float,
    hero_screen_xy: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    # Top-left subtle broadcast studio pill
    pill_x0, pill_y0 = 44, 38
    pill_text = f"3D 战术特写  ·  {act_label}"
    f_pill = fonts.get(24, bold=True)
    bbox = draw.textbbox((0, 0), pill_text, font=f_pill)
    pw = (bbox[2] - bbox[0]) + 46
    draw.rounded_rectangle([pill_x0, pill_y0, pill_x0 + pw, pill_y0 + 46], radius=23, fill=(10, 16, 28, 185), outline=(255, 196, 72, 175), width=2)
    draw.ellipse([pill_x0 + 14, pill_y0 + 16, pill_x0 + 28, pill_y0 + 30], fill=(255, 184, 48, 255))
    draw.text((pill_x0 + 36, pill_y0 + 8), pill_text, font=f_pill, fill=(244, 248, 255, 245))

    # Floating subtle tag above Focus Player in 3D space
    if hero_screen_xy is not None:
        hx, hy = hero_screen_xy
        if 80 < hx < w - 80 and 70 < hy < h - 180:
            tag = traj.shooter_name
            f_tag = fonts.get(22, bold=True)
            tb = draw.textbbox((0, 0), tag, font=f_tag)
            tw = (tb[2] - tb[0]) + 28
            draw.rounded_rectangle([hx - tw // 2, hy - 44, hx + tw // 2, hy - 8], radius=16, fill=(14, 20, 34, 205), outline=(255, 188, 56, 230), width=2)
            draw.text((hx - (tb[2] - tb[0]) // 2, hy - 40), tag, font=f_tag, fill=(255, 224, 130, 255))

    # Bottom-left Shot Ballistics Telemetry Card (during 3D acts)
    if show_metrics:
        cx0, cy0, cw, ch = 44, h - 156, 610, 112
        draw.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=18, fill=(9, 14, 26, 205), outline=(255, 255, 255, 42), width=1)
        # Left gold accent bar
        accent_c = (255, 196, 56, 255) if traj.points >= 3 else (255, 128, 48, 255)
        draw.rounded_rectangle([cx0 + 12, cy0 + 16, cx0 + 19, cy0 + ch - 16], radius=4, fill=accent_c)

        shot_type = "三分投篮 · 3PT" if traj.points >= 3 else "两分投篮 · 2PT"
        title_line = f"{traj.shooter_name}   |   {shot_type}"
        draw.text((cx0 + 34, cy0 + 14), title_line, font=fonts.get(27, bold=True), fill=(248, 250, 255, 255))

        metrics = [
            ("出手距离", f"{traj.distance_m:.2f} m"),
            ("最高弧顶", f"{traj.apex_z:.2f} m"),
            ("入筐角度", f"{traj.entry_deg:.0f}°"),
            ("空中耗时", f"{traj.t_swish - traj.t_release:.2f} s"),
        ]
        mx = cx0 + 34
        for lbl, val in metrics:
            draw.text((mx, cy0 + 56), lbl, font=fonts.get(16, bold=False), fill=(158, 174, 202, 230))
            draw.text((mx, cy0 + 76), val, font=fonts.get(22, bold=True), fill=(255, 212, 102, 255))
            mx += 140

    # Top-right Swish Score Celebration Badge
    if show_swish_badge > 0.01:
        a = int(255 * min(1.0, show_swish_badge))
        bx0, by0, bw, bh = w - 340, 38, 296, 74
        bg_c = (255, 190, 42, int(a * 0.94)) if traj.points >= 3 else (246, 118, 36, int(a * 0.94))
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=18, fill=bg_c)
        badge_txt = f"+{traj.points}  {'三分命中!' if traj.points >= 3 else '两分命中!'}"
        draw.text((bx0 + 26, by0 + 15), badge_txt, font=fonts.get(34, bold=True), fill=(18, 16, 12, a))

    # Subtle bottom-right mannequin legend so viewer appreciates hero vs faceless clay design
    if show_metrics:
        lg_txt = "高亮建模：聚焦球员  |  无脸素模：场上其他球员"
        f_lg = fonts.get(17, bold=False)
        lb = draw.textbbox((0, 0), lg_txt, font=f_lg)
        lw = lb[2] - lb[0]
        draw.rounded_rectangle([w - lw - 72, h - 72, w - 42, h - 38], radius=14, fill=(10, 15, 26, 165))
        draw.text((w - lw - 57, h - 66), lg_txt, font=f_lg, fill=(186, 198, 218, 220))

    comp = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def _project_point_to_screen(pt3d: np.ndarray, eye: np.ndarray, target: np.ndarray, fov_deg: float, width: int, height: int) -> Optional[tuple[int, int]]:
    proj = _perspective(fov_deg, width / height, 0.15, 120.0)
    view = _look_at(eye, target)
    clip = proj @ (view @ np.array([pt3d[0], pt3d[1], pt3d[2], 1.0], dtype=np.float32))
    if clip[3] <= 0.1:
        return None
    ndc = clip[:3] / clip[3]
    sx = int((ndc[0] * 0.5 + 0.5) * width)
    sy = int((1.0 - (ndc[1] * 0.5 + 0.5)) * height)
    return (sx, sy)


# ---------------------------------------------------------------------------
# Main 4-Act Broadcast 3D Close-Up Pipeline
# ---------------------------------------------------------------------------
def _render_split_divider_and_hud(
    top_rgb: np.ndarray,
    bot_3d_rgb: np.ndarray,
    fonts: FontManager,
    traj: ShotTrajectory3D,
    phase_label: str,
    speed_label: str,
    progress_u: float,
    release_u: float,
    swish_u: float,
    swish_badge: float,
    hero_screen_xy: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Compose 1080x1920 synced top-bottom split screen (Real Video Top + Divider + 3D Bottom)."""
    w = top_rgb.shape[1]
    top_h = top_rgb.shape[0]
    div_h = 80
    bot_h = bot_3d_rgb.shape[0]
    total_h = top_h + div_h + bot_h

    canvas = np.zeros((total_h, w, 3), dtype=np.uint8)
    canvas[0:top_h] = top_rgb
    canvas[top_h : top_h + div_h] = (11, 17, 32)
    canvas[top_h + div_h :] = bot_3d_rgb

    img = Image.fromarray(canvas).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    is_three = traj.points >= 3
    accent_gold = (255, 198, 56, 255) if is_three else (255, 134, 48, 255)

    # --- Top Real Video Pill (top-left) ---
    tp_txt = f"实拍同步  ·  {speed_label}"
    f_pill = fonts.get(22, bold=True)
    tb = draw.textbbox((0, 0), tp_txt, font=f_pill)
    tpw = (tb[2] - tb[0]) + 42
    draw.rounded_rectangle([28, 28, 28 + tpw, 72], radius=22, fill=(10, 16, 28, 190), outline=(255, 255, 255, 70), width=1)
    draw.ellipse([42, 43, 54, 55], fill=(80, 226, 158, 255))
    draw.text((62, 36), tp_txt, font=f_pill, fill=(244, 248, 255, 245))

    # --- Top-Right Score Pop Badge (appears on both real & 3D swish!) ---
    if swish_badge > 0.02:
        a = int(255 * min(1.0, swish_badge))
        if traj.is_layup:
            btxt = f"+{traj.points}  {'打板上篮!' if traj.is_bank_shot else '上篮命中!'}"
        elif traj.is_bank_shot:
            btxt = f"+{traj.points}  {'打板三分!' if is_three else '打板两分!'}"
        else:
            btxt = f"+{traj.points}  {'三分命中!' if is_three else '两分命中!'}"
        f_bdg = fonts.get(29, bold=True)
        bbb = draw.textbbox((0, 0), btxt, font=f_bdg)
        bw = (bbb[2] - bbb[0]) + 46
        bx0, by0, bh = w - bw - 26, 26, 62
        bg_c = (255, 190, 42, int(a * 0.95)) if is_three else (246, 118, 36, int(a * 0.95))
        draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=16, fill=bg_c)
        draw.text((bx0 + 22, by0 + 12), btxt, font=f_bdg, fill=(18, 16, 12, a))

    # --- Middle Broadcast Divider Strip (y = top_h .. top_h + div_h) ---
    dy0 = top_h
    draw.rectangle([0, dy0, w, dy0 + div_h], fill=(10, 16, 30, 255))
    # Top & bottom hairlines
    draw.line([(0, dy0 + 1), (w, dy0 + 1)], fill=(255, 200, 66, 150), width=2)
    draw.line([(0, dy0 + div_h - 1), (w, dy0 + div_h - 1)], fill=(255, 255, 255, 45), width=1)

    # Row 1 inside divider: Shooter + Shot Type (left) | Ballistics metrics (right)
    if traj.is_layup:
        shot_lbl = "打板上篮 · 2PT" if traj.is_bank_shot else "突破上篮 · 2PT"
    elif traj.is_bank_shot:
        shot_lbl = "打板三分 · 3PT" if is_three else "打板两分 · 2PT"
    else:
        shot_lbl = "三分球 · 3PT" if is_three else "两分球 · 2PT"
    draw.rounded_rectangle([24, dy0 + 12, 31, dy0 + 44], radius=3, fill=accent_gold)
    draw.text((42, dy0 + 11), f"{traj.shooter_name}  {shot_lbl}", font=fonts.get(24, bold=True), fill=(248, 250, 255, 255))

    m_txt = f"距离 {traj.distance_m:.2f}m   |   弧顶 {traj.apex_z:.2f}m   |   入筐角 {traj.entry_deg:.0f}°"
    f_met = fonts.get(21, bold=True)
    mb = draw.textbbox((0, 0), m_txt, font=f_met)
    draw.text((w - (mb[2] - mb[0]) - 26, dy0 + 14), m_txt, font=f_met, fill=(255, 214, 108, 255))

    # Row 2 inside divider: Synced Timeline Progress Bar with Release, Bank & Swish markers!
    bar_x0, bar_x1, bar_y = 26, w - 26, dy0 + 60
    bar_w = bar_x1 - bar_x0
    draw.rounded_rectangle([bar_x0, bar_y - 4, bar_x1, bar_y + 4], radius=4, fill=(38, 50, 74, 255))
    fill_x = int(bar_x0 + bar_w * max(0.0, min(1.0, progress_u)))
    if fill_x > bar_x0 + 4:
        draw.rounded_rectangle([bar_x0, bar_y - 4, fill_x, bar_y + 4], radius=4, fill=accent_gold)
    # Milestone ticks (Release, optional Bank Kiss, Swish)
    milestones = [(release_u, (120, 210, 255, 255)), (swish_u, (255, 224, 96, 255))]
    if traj.is_bank_shot:
        # Place cyan bank-impact tick just before swish
        bank_u_est = max(release_u + 0.05, swish_u - 0.045)
        milestones.insert(1, (bank_u_est, (110, 245, 255, 255)))
    for mu, mcol in milestones:
        mx = int(bar_x0 + bar_w * max(0.0, min(1.0, mu)))
        draw.ellipse([mx - 6, bar_y - 6, mx + 6, bar_y + 6], fill=mcol, outline=(12, 18, 32, 255), width=2)
    # Current glowing playhead
    draw.ellipse([fill_x - 8, bar_y - 8, fill_x + 8, bar_y + 8], fill=(255, 255, 255, 255), outline=accent_gold, width=3)

    # --- Bottom 3D View Pill (top-left of bottom panel) ---
    by_top = top_h + div_h
    bp_txt = f"3D 建模同步  ·  {phase_label}"
    bb = draw.textbbox((0, 0), bp_txt, font=f_pill)
    bpw = (bb[2] - bb[0]) + 42
    draw.rounded_rectangle([28, by_top + 24, 28 + bpw, by_top + 68], radius=22, fill=(10, 16, 28, 190), outline=(255, 196, 72, 175), width=2)
    draw.ellipse([42, by_top + 39, 54, by_top + 51], fill=(255, 188, 52, 255))
    draw.text((62, by_top + 32), bp_txt, font=f_pill, fill=(244, 248, 255, 245))

    # Floating Focus Player tag in bottom 3D panel
    if hero_screen_xy is not None:
        hx, hy = hero_screen_xy[0], by_top + hero_screen_xy[1]
        if 70 < hx < w - 70 and by_top + 76 < hy < total_h - 90:
            tag = traj.shooter_name
            f_tag = fonts.get(21, bold=True)
            tbb = draw.textbbox((0, 0), tag, font=f_tag)
            tw = (tbb[2] - tbb[0]) + 24
            draw.rounded_rectangle([hx - tw // 2, hy - 40, hx + tw // 2, hy - 8], radius=14, fill=(14, 20, 34, 205), outline=(255, 188, 56, 230), width=2)
            draw.text((hx - (tbb[2] - tbb[0]) // 2, hy - 37), tag, font=f_tag, fill=(255, 224, 130, 255))

    # Subtle bottom-right mannequin legend
    lg_txt = "高亮建模：聚焦球员  |  无脸素模：场上其他球员"
    f_lg = fonts.get(17, bold=False)
    lb = draw.textbbox((0, 0), lg_txt, font=f_lg)
    lw = lb[2] - lb[0]
    draw.rounded_rectangle([w - lw - 52, total_h - 58, w - 24, total_h - 24], radius=14, fill=(10, 15, 26, 170))
    draw.text((w - lw - 38, total_h - 52), lg_txt, font=f_lg, fill=(192, 204, 224, 225))

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def generate_shot_3d_closeup(spec: ShotHighlightSpec) -> dict[str, Any]:
    """Generate a 3D Shot Close-Up Highlight MP4 (either 4-act 16:9 cut or synced 9:16 top-bottom split)."""
    traj, appearances, tracks = _extract_shot_scene_data(spec)
    fonts = FontManager()

    is_split = spec.layout == "split_9x16"
    out_w = 1080 if is_split else spec.width
    out_h = 1920 if is_split else spec.height
    top_h = 900 if is_split else out_h
    div_h = 80 if is_split else 0
    gl_w = out_w
    gl_h = (out_h - top_h - div_h) if is_split else out_h

    raw_telemetry_json = json.loads(spec.telemetry_path.read_text(encoding="utf-8"))

    # Optional Scheme 1: Real Monocular SMPL 6,890-vertex Mesh Reconstruction via NLF TorchScript!
    # Run BEFORE ModernGL context creation so PyTorch releases VRAM cleanly on 6GB GPUs.
    smpl_scene: Optional[SMPLSceneData] = None
    pose_cues = None
    body_mode = spec.body_model.lower()
    if body_mode == "smpl" and DEFAULT_NLF_PATH.is_file() and DEFAULT_SMPL_FACES_PATH.is_file():
        smpl_scene = reconstruct_shot_smpl_sequence(
            video_path=spec.video_path,
            telemetry_data=raw_telemetry_json,
            player_ids=list(tracks.keys()),
            shooter_id=traj.shooter_id,
            t_start=max(0.0, traj.t_release - 1.35),
            t_end=traj.t_swish + 1.55,
            t_release=traj.t_release,
            sample_hz=15.0,
        )
        # Align ball launch origin to the shooter's ACTUAL reconstructed SMPL fingertips at t_release!
        if traj.shooter_id in smpl_scene.sequences and traj.shooter_id in tracks:
            s_seq = smpl_scene.sequences[traj.shooter_id]
            ts_s, xs_s, ys_s = tracks[traj.shooter_id]
            sx_r = float(np.interp(traj.t_release, ts_s, xs_s))
            sy_r = float(np.interp(traj.t_release, ts_s, ys_s))
            _v_r, _hd_r, lh_r, rh_r, jz_r = s_seq.sample(traj.t_release)
            hand_loc = lh_r if smpl_scene.shooting_hand_side == "left" else rh_r
            hand_world = np.array(
                [sx_r + float(hand_loc[0]), sy_r + float(hand_loc[1]), max(2.15, min(2.92, jz_r + float(hand_loc[2]) + 0.08))],
                dtype=np.float32,
            )
            traj.release_pos = hand_world
            # Recompute initial velocity segment cleanly from true SMPL fingertip position!
            if traj.is_bank_shot and traj.t_bank is not None and traj.bank_pos is not None:
                dt1 = max(0.22, traj.t_bank - traj.t_release)
                vx = (float(traj.bank_pos[0]) - float(hand_world[0])) / dt1
                vy = (float(traj.bank_pos[1]) - float(hand_world[1])) / dt1
                vz = (float(traj.bank_pos[2]) - float(hand_world[2]) + 0.5 * GRAVITY * dt1 * dt1) / dt1
                traj.vel0 = np.array([vx, vy, vz], dtype=np.float32)
            else:
                dtf = max(0.32, traj.t_swish - traj.t_release)
                vx = (float(traj.rim_pos[0]) - float(hand_world[0])) / dtf
                vy = (float(traj.rim_pos[1]) - float(hand_world[1])) / dtf
                vz = (float(traj.rim_pos[2]) - float(hand_world[2]) + 0.5 * GRAVITY * dtf * dtf) / dtf
                traj.vel0 = np.array([vx, vy, vz], dtype=np.float32)
            t_ap = max(0.0, float(traj.vel0[2]) / GRAVITY)
            traj.apex_z = float(hand_world[2] + float(traj.vel0[2]) * t_ap - 0.5 * GRAVITY * t_ap * t_ap)
    elif body_mode == "xbot":
        pose_cues = extract_video_pose_cues(
            spec.video_path,
            raw_telemetry_json,
            traj.shooter_id,
            max(0.0, traj.t_release - 1.3),
            traj.t_swish + 1.4,
        )

    renderer = ModernGLShotRenderer(gl_w, gl_h)
    if smpl_scene is not None:
        renderer.init_smpl_drawer(smpl_scene.v_template, smpl_scene.faces)

    # Identify closest defender to shooter at release for close-out contest animation
    shooter_xy_rel = np.array([traj.release_pos[0], traj.release_pos[1]], dtype=np.float32)
    closest_def_id: Optional[str] = None
    best_d = 999.0
    for pid, (ts, xs, ys) in tracks.items():
        if pid == traj.shooter_id or appearances[pid].is_teammate:
            continue
        px = float(np.interp(traj.t_release, ts, xs))
        py = float(np.interp(traj.t_release, ts, ys))
        d = math.hypot(px - shooter_xy_rel[0], py - shooter_xy_rel[1])
        if d < best_d:
            best_d = d
            closest_def_id = pid

    # Open source video reader
    cap = cv2.VideoCapture(str(spec.video_path))
    if not cap.isOpened():
        renderer.release()
        raise RuntimeError(f"Cannot open source video: {spec.video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

    # Compute smart horizontal crop window for top split panel so BOTH shooter & rim stay cleanly framed
    crop_x0, crop_x1 = 0, src_w
    if is_split:
        target_ar = out_w / float(top_h)  # 1080 / 900 = 1.20
        crop_w = min(src_w, int(round(src_h * target_ar)))
        raw_json = json.loads(spec.telemetry_path.read_text(encoding="utf-8"))
        # Find rim pixel x and shooter bbox center x near t_release
        cal = raw_json.get("calibration") or {}
        rim_bbox = cal.get("rim_bbox") or cal.get("hoop_bbox")
        rim_cx_px = (float(rim_bbox[0]) + float(rim_bbox[2])) * 0.5 if (rim_bbox and len(rim_bbox) >= 4) else src_w * 0.50
        if rim_cx_px <= 1.5:
            rim_cx_px *= src_w
        shooter_cx_px = rim_cx_px
        best_dt = 999.0
        for fr in raw_json.get("frames", []):
            dt = abs(float(fr["t"]) - traj.t_release)
            if dt < best_dt:
                for p in fr.get("players", []):
                    if str(p["id"]) == traj.shooter_id and p.get("bbox"):
                        bx = p["bbox"]
                        shooter_cx_px = (float(bx[0]) + float(bx[2])) * 0.5 * src_w
                        best_dt = dt
                        break
        # Center crop smoothly between shooter & rim (weighted slightly toward shooter so rim & shooter both have breathing room)
        mid_x = 0.52 * shooter_cx_px + 0.48 * rim_cx_px
        crop_x0 = max(0, min(src_w - crop_w, int(round(mid_x - crop_w * 0.5))))
        crop_x1 = crop_x0 + crop_w

    frame_cache: dict[int, np.ndarray] = {}

    def _read_src_idx(idx: int) -> np.ndarray:
        idx = max(0, idx)
        if idx in frame_cache:
            return frame_cache[idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            rgb = np.zeros((top_h, out_w, 3), dtype=np.uint8)
        else:
            if is_split:
                bgr = bgr[:, crop_x0:crop_x1]
            if bgr.shape[1] != out_w or bgr.shape[0] != top_h:
                bgr = cv2.resize(bgr, (out_w, top_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if len(frame_cache) > 48:
            # Drop oldest cached frame to keep memory tiny
            frame_cache.pop(next(iter(frame_cache)))
        frame_cache[idx] = rgb
        return rgb

    def _read_real_frame(t_sec: float, blend: bool = False) -> np.ndarray:
        f_exact = max(0.0, t_sec * src_fps)
        if not blend:
            return _read_src_idx(int(round(f_exact)))
        i0 = int(math.floor(f_exact))
        frac = f_exact - i0
        f0 = _read_src_idx(i0)
        if frac < 0.03:
            return f0
        f1 = _read_src_idx(i0 + 1)
        return cv2.addWeighted(f0, 1.0 - frac, f1, frac, 0.0)

    def _render_3d_raw(
        sim_t: float,
        eye: np.ndarray,
        target: np.ndarray,
        fov: float,
        preview_arc: bool,
    ) -> tuple[np.ndarray, Optional[tuple[int, int]]]:
        dyn = MeshBuilder()
        fx = MeshBuilder()
        ribbon = MeshBuilder()

        ball_p = traj.ball_pos(sim_t)
        hero_head = None
        hero_hand = None
        skinned_players: list[dict[str, Any]] = []
        smpl_players: list[dict[str, Any]] = []
        use_smpl = smpl_scene is not None and renderer.smpl_drawer is not None
        use_rigged = (not use_smpl) and (body_mode == "xbot") and (renderer.athlete_drawer is not None)

        # Draw all tracked players strictly within their real visible time span (no clamping ghosts!)
        for pid, (ts, xs, ys) in tracks.items():
            if sim_t < float(ts[0]) - 0.06 or sim_t > float(ts[-1]) + 0.06:
                continue
            # Also guard against large internal gaps (e.g. player absent across a scene cut)
            near_idx = int(np.searchsorted(ts, sim_t))
            gap_l = abs(sim_t - float(ts[near_idx - 1])) if near_idx > 0 else 999.0
            gap_r = abs(float(ts[near_idx]) - sim_t) if near_idx < len(ts) else 999.0
            if min(gap_l, gap_r) > 0.35:
                continue
            px = float(np.interp(sim_t, ts, xs))
            py = float(np.interp(sim_t, ts, ys))
            px2 = float(np.interp(min(float(ts[-1]), sim_t + 0.10), ts, xs))
            py2 = float(np.interp(min(float(ts[-1]), sim_t + 0.10), ts, ys))
            vx, vy = (px2 - px) / 0.10, (py2 - py) / 0.10
            spd = math.hypot(vx, vy)

            app = appearances[pid]
            if use_smpl and smpl_scene is not None and pid in smpl_scene.sequences:
                sseq = smpl_scene.sequences[pid]
                if sim_t < float(sseq.times[0]) - 0.10 or sim_t > float(sseq.times[-1]) + 0.10:
                    continue
                verts_loc, hd_loc, lh_loc, rh_loc, jz = sseq.sample(sim_t)
                smpl_players.append(
                    {
                        "verts": verts_loc,
                        "offset": (px, py, jz),
                        "is_hero": app.is_focus,
                        "is_teammate": app.is_teammate,
                        "jersey_rgb": app.jersey_rgb,
                        "shorts_rgb": app.shorts_rgb,
                        "accent_rgb": app.accent_rgb,
                        "has_num_29": bool(app.is_focus and app.jersey_number == "29"),
                    }
                )
                sh_scale = max(0.52, 1.0 - jz * 0.55)
                fx.add_flat_disk((px, py, 0.011), 0.36 * sh_scale, color=(0.03, 0.05, 0.09), roughness=1.0, emissive=0.0, segs=24)
                if app.is_focus:
                    pulse = 0.04 * math.sin(sim_t * 6.0)
                    fx.add_flat_ring((px, py, 0.014), 0.48 + pulse, 0.57 + pulse, (1.0, 0.72, 0.18), roughness=0.2, emissive=1.1, segs=48)
                    fx.add_flat_ring((px, py, 0.013), 0.66 + pulse * 1.4, 0.70 + pulse * 1.4, (1.0, 0.56, 0.10), roughness=0.2, emissive=0.7, segs=48)
                    hero_head = np.array([px + float(hd_loc[0]), py + float(hd_loc[1]), jz + float(hd_loc[2])], dtype=np.float32)
                    hand_l = lh_loc if smpl_scene.shooting_hand_side == "left" else rh_loc
                    hero_hand = np.array([px + float(hand_l[0]), py + float(hand_l[1]), jz + float(hand_l[2]) + 0.08], dtype=np.float32)
                continue

            if app.is_focus:
                yaw = math.atan2(RIM_Y - py, RIM_X - px)
                rel_dt = sim_t - traj.t_release
                max_jump = 0.62 if traj.is_layup else 0.46
                if rel_dt < 0.0:
                    phase = max(-1.0, rel_dt / 0.55)
                    jump_z = max_jump * _smoothstep(-0.24, 0.0, rel_dt)
                else:
                    phase = min(1.0, rel_dt / 0.55)
                    hang_dur = 0.46 if traj.is_layup else 0.42
                    hang = max(0.0, 1.0 - (rel_dt / hang_dur) ** 2)
                    jump_z = max_jump * hang
                pmode = "layup" if traj.is_layup else "shooter"
            elif pid == closest_def_id:
                yaw = math.atan2(traj.release_pos[1] - py, traj.release_pos[0] - px)
                rel_dt = sim_t - traj.t_release
                phase = max(-1.0, min(1.0, rel_dt / 0.45))
                jump_z = 0.22 * max(0.0, 1.0 - ((rel_dt - 0.05) / 0.30) ** 2) if -0.25 < rel_dt < 0.35 else 0.0
                pmode = "contest"
            else:
                yaw = math.atan2(ball_p[1] - py, ball_p[0] - px)
                phase = 0.0
                jump_z = 0.0
                pmode = "other"

            if use_rigged and renderer.athlete_drawer is not None:
                bones, key_pos = evaluate_basketball_bones(
                    renderer.athlete_drawer.model,
                    pose_mode=pmode,
                    phase=phase,
                    jump_z=jump_z,
                    speed_mps=spd,
                    sim_t=sim_t,
                    player_seed=abs(hash(pid)) % 97,
                    pose_cues=pose_cues if app.is_focus else None,
                )
                skinned_players.append(
                    {
                        "px": px,
                        "py": py,
                        "jump_z": jump_z,
                        "yaw": yaw,
                        "bones": bones,
                        "is_hero": app.is_focus,
                        "is_teammate": app.is_teammate,
                        "jersey_rgb": app.jersey_rgb,
                        "shorts_rgb": app.shorts_rgb,
                        "accent_rgb": app.accent_rgb,
                        "has_num_29": bool(app.is_focus and app.jersey_number == "29"),
                    }
                )
                sh_scale = max(0.52, 1.0 - jump_z * 0.55)
                fx.add_flat_disk((px, py, 0.011), 0.36 * sh_scale, color=(0.03, 0.05, 0.09), roughness=1.0, emissive=0.0, segs=24)
                if app.is_focus:
                    pulse = 0.04 * math.sin(sim_t * 6.0)
                    fx.add_flat_ring((px, py, 0.014), 0.48 + pulse, 0.57 + pulse, (1.0, 0.72, 0.18), roughness=0.2, emissive=1.1, segs=48)
                    fx.add_flat_ring((px, py, 0.013), 0.66 + pulse * 1.4, 0.70 + pulse * 1.4, (1.0, 0.56, 0.10), roughness=0.2, emissive=0.7, segs=48)
                    mm = renderer.athlete_drawer.build_model_matrix(px, py, jump_z, yaw)
                    if "HeadTop_End" in key_pos:
                        hero_head = (mm @ np.append(key_pos["HeadTop_End"], 1.0))[:3]
                    elif "Head" in key_pos:
                        hero_head = (mm @ np.append(key_pos["Head"], 1.0))[:3]
                    if "RightHand" in key_pos:
                        hero_hand = (mm @ np.append(key_pos["RightHand"], 1.0))[:3] + np.array([0.0, 0.0, 0.10], dtype=np.float32)
            else:
                joints = add_3d_player(dyn, fx, app, (px, py), yaw, pmode, phase, jump_z=jump_z, speed_mps=spd, sim_t=sim_t, ball_pos=ball_p)
                if app.is_focus:
                    hero_head = joints["head"]
                    hero_hand = joints["right_hand"]

        # Attach ball to shooter hand right before release, then follow physics trajectory
        if sim_t < traj.t_release and hero_hand is not None:
            ball_draw_pos = _lerp(hero_hand, traj.release_pos, _smoothstep(traj.t_release - 0.12, traj.t_release, sim_t))
        else:
            ball_draw_pos = ball_p

        # 3D Basketball + soft court floor shadow
        flight_dir = _normalize(np.array([traj.vel0[0], traj.vel0[1], 0.0], dtype=np.float32))
        spin_axis = np.array([-flight_dir[1], flight_dir[0], 0.0], dtype=np.float32)  # pure backspin!
        spin_angle = max(0.0, sim_t - traj.t_release) * 18.0
        dyn.add_basketball(ball_draw_pos, spin_angle=spin_angle, spin_axis=spin_axis)
        b_sh_r = max(0.10, 0.22 - ball_draw_pos[2] * 0.025)
        fx.add_flat_disk((float(ball_draw_pos[0]), float(ball_draw_pos[1]), 0.012), b_sh_r, color=(0.03, 0.04, 0.08), roughness=1.0, segs=18)

        # Animated 3D Woven Basketball Net
        swish_dt = sim_t - traj.t_swish
        add_animated_3d_net(dyn, swish_dt)

        # Glowing 3D Shot Arc Ribbon
        add_3d_shot_ribbon(ribbon, traj, sim_t, eye, preview_full=preview_arc)

        # Backboard Glass Impact Ripple Ring (Bank Shot FX!)
        if traj.is_bank_shot and traj.t_bank is not None and traj.bank_pos is not None:
            bank_dt = sim_t - traj.t_bank
            if 0.0 <= bank_dt <= 0.72:
                u_bk = bank_dt / 0.72
                bx, bz = float(traj.bank_pos[0]), float(traj.bank_pos[2])
                by_glass = BACKBOARD_Y + 0.022
                # Primary expanding cyan-white glass shockwave ring
                rb_in = 0.06 + u_bk * 0.42
                rb_out = rb_in + 0.055 * (1.0 - u_bk * 0.65)
                ribbon.add_vertical_ring_y((bx, by_glass, bz), rb_in, rb_out, (0.66, 0.96, 1.00), emissive=1.6 * (1.0 - u_bk))
                # Inner flash ring right at kiss moment
                if bank_dt < 0.28:
                    u2 = bank_dt / 0.28
                    ribbon.add_vertical_ring_y((bx, by_glass + 0.004, bz), 0.02, 0.14 * (1.0 - 0.3 * u2), (1.0, 0.98, 0.85), emissive=1.8 * (1.0 - u2))

        # Golden Swish Shockwave Ring at Rim!
        if 0.0 <= swish_dt <= 0.65:
            u_sw = swish_dt / 0.65
            r_in = RIM_RADIUS + u_sw * 0.72
            r_out = r_in + 0.09 * (1.0 - u_sw * 0.7)
            ring_c = (1.0, 0.84, 0.25) if traj.points >= 3 else (1.0, 0.56, 0.18)
            ribbon.add_flat_ring((RIM_X, RIM_Y, RIM_Z), r_in, r_out, ring_c, roughness=0.1, emissive=1.4 * (1.0 - u_sw), segs=48)

        # Render 3D scene on GPU (including real SMPL or Mixamo Xbot athletes!)
        rgb = renderer.render_frame(
            eye, target, fov, dyn.build(), fx.build(), ribbon.build(),
            skinned_players=skinned_players, smpl_players=smpl_players,
        )

        # Project focus player's head to screen for floating tag
        hero_xy = None
        if hero_head is not None and (preview_arc or sim_t <= traj.t_release + 0.25):
            hero_xy = _project_point_to_screen(hero_head + np.array([0.0, 0.0, 0.42], dtype=np.float32), eye, target, fov, gl_w, gl_h)

        return rgb, hero_xy

    def _render_3d_at(
        sim_t: float,
        eye: np.ndarray,
        target: np.ndarray,
        fov: float,
        act_label: str,
        preview_arc: bool,
        swish_badge: float,
    ) -> np.ndarray:
        rgb, hero_xy = _render_3d_raw(sim_t, eye, target, fov, preview_arc=preview_arc)
        return _apply_broadcast_hud(
            rgb,
            fonts=fonts,
            traj=traj,
            act_label=act_label,
            sim_t=sim_t,
            show_metrics=True,
            show_swish_badge=swish_badge,
            hero_screen_xy=hero_xy,
        )

    # Setup FFmpeg video writer (auto-probe NVENC, clean fallback to libx264)
    spec.output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    use_nvenc = bool(spec.use_nvenc and _probe_nvenc(ffmpeg_bin))
    vcodec = "h264_nvenc" if use_nvenc else "libx264"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{spec.fps:.3f}",
        "-i", "-",
        "-c:v", vcodec,
        "-preset", "p4" if use_nvenc else "veryfast",
        "-cq" if use_nvenc else "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(spec.output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    fps = spec.fps
    total_frames = 0

    def _write_frame(rgb: np.ndarray) -> None:
        nonlocal total_frames
        proc.stdin.write(rgb.tobytes())
        total_frames += 1

    def _apply_flash(rgb: np.ndarray, intensity: float) -> np.ndarray:
        if intensity <= 1e-3:
            return rgb
        flash_col = np.array([255.0, 238.0, 198.0], dtype=np.float32)
        out = rgb.astype(np.float32) * (1.0 - intensity) + flash_col * intensity
        return np.clip(out, 0, 255).astype(np.uint8)

    # Key 3D geometry anchor points for camera choreography
    s_pos = np.array([traj.release_pos[0], traj.release_pos[1], 1.68], dtype=np.float32)
    rim_pt = np.array([RIM_X, RIM_Y, RIM_Z], dtype=np.float32)
    dir_to_rim = _normalize(np.array([RIM_X - s_pos[0], RIM_Y - s_pos[1], 0.0], dtype=np.float32))
    ang_to_rim = math.atan2(float(dir_to_rim[1]), float(dir_to_rim[0]))

    try:
        if is_split:
            # ===============================================================
            # SYNCED 9:16 TOP-BOTTOM SPLIT SCREEN (ZERO CUTS / FULL TIME-SYNC)
            # Top: Continuous Real Video  |  Bottom: Continuous 3D Close-Up
            # ===============================================================
            n_p1 = int(round(1.35 * fps))  # Gather & rise (0.85x)
            n_p2 = int(round(2.55 * fps))  # Bullet-time 155° orbit around shooter (0.07x)
            n_p3 = int(round(2.85 * fps))  # Flight glide -> front-rim 3D swish close-up (0.47x)
            n_p4 = int(round(1.35 * fps))  # Post-swish settle & jog back (0.80x)
            n_total = n_p1 + n_p2 + n_p3 + n_p4

            t_s0 = max(0.0, traj.t_release - 1.15)
            t_s1 = traj.t_release - 0.04
            t_s2 = traj.t_release + 0.14
            t_s3 = traj.t_swish + 0.38
            t_s4 = traj.t_swish + 1.45

            # Compute normalized milestone positions along total playback progress
            release_u = (n_p1 + n_p2 * (0.04 / 0.18)) / n_total
            swish_u = (n_p1 + n_p2 + n_p3 * ((traj.t_swish - t_s2) / max(0.1, t_s3 - t_s2))) / n_total

            if traj.is_layup:
                # Layup-adaptive front-of-court hero orbit framing BOTH airborne layup & 3D glass/rim together!
                pivot = np.array([0.58 * s_pos[0] + 0.42 * RIM_X, 0.58 * s_pos[1] + 0.42 * RIM_Y, 2.25], dtype=np.float32)
                orbit_ang0 = math.radians(82.0)   # front-center matching real camera!
                orbit_ang1 = math.radians(146.0)  # dramatic left-wing angle showing airborne layup + glass + defender!
                eye_p1_start = np.array([pivot[0] + 5.8 * math.cos(orbit_ang0), pivot[1] + 5.8 * math.sin(orbit_ang0), 2.85], dtype=np.float32)
                eye_p1_end = np.array([pivot[0] + 4.4 * math.cos(orbit_ang0), pivot[1] + 4.4 * math.sin(orbit_ang0), 2.45], dtype=np.float32)
                tgt_p1 = pivot - np.array([0.0, 0.0, 0.35], dtype=np.float32)
                eye_p2_end = np.array([pivot[0] + 3.85 * math.cos(orbit_ang1), pivot[1] + 3.85 * math.sin(orbit_ang1), 2.10], dtype=np.float32)
                tgt_p2_end = pivot + np.array([0.0, 0.0, 0.20], dtype=np.float32)
                eye_mid = np.array([RIM_X - 2.45, RIM_Y + 3.35, 2.85], dtype=np.float32)
                eye_rim_start = np.array([RIM_X - 1.75, RIM_Y + 2.70, 3.15], dtype=np.float32)
                eye_rim_end = np.array([RIM_X + 1.85, RIM_Y + 2.55, 2.85], dtype=np.float32)
                eye_p4_end = np.array([RIM_X + 2.25, RIM_Y + 5.10, 3.25], dtype=np.float32)
                orbit_center = pivot
                orbit_r0, orbit_r1 = 4.4, 3.85
                orbit_z0, orbit_z1 = 2.45, 2.10
            else:
                orbit_ang0 = math.radians(82.0)
                orbit_ang1 = math.radians(-74.0)
                eye_p1_start = np.array([s_pos[0] + 6.0 * math.cos(orbit_ang0), s_pos[1] + 6.0 * math.sin(orbit_ang0), 3.35], dtype=np.float32)
                eye_p1_end = np.array([s_pos[0] + 5.2 * math.cos(orbit_ang0), s_pos[1] + 5.2 * math.sin(orbit_ang0), 3.05], dtype=np.float32)
                tgt_p1 = s_pos + dir_to_rim * 1.25 - np.array([0.0, 0.0, 0.18], dtype=np.float32)
                eye_p2_end = np.array([s_pos[0] + 4.15 * math.cos(orbit_ang1), s_pos[1] + 4.15 * math.sin(orbit_ang1), 2.15], dtype=np.float32)
                tgt_p2_end = s_pos + dir_to_rim * 0.45 + np.array([0.0, 0.0, 0.05], dtype=np.float32)
                eye_mid = np.array([RIM_X + 3.2, RIM_Y + 7.2, 4.75], dtype=np.float32)
                eye_rim_start = np.array([RIM_X + 2.05, RIM_Y + 2.70, 3.35], dtype=np.float32)
                eye_rim_end = np.array([RIM_X - 1.55, RIM_Y + 2.50, 2.82], dtype=np.float32)
                eye_p4_end = np.array([RIM_X - 2.35, RIM_Y + 5.20, 3.45], dtype=np.float32)
                orbit_center = s_pos
                orbit_r0, orbit_r1 = 5.2, 4.15
                orbit_z0, orbit_z1 = 3.05, 2.15

            global_idx = 0
            # Phase 1: Catch & Gather / Drive -> Takeoff Rise (Real + 3D wide synced)
            for i in range(n_p1):
                u = i / max(1, n_p1 - 1)
                su = _smootherstep(0.0, 1.0, u)
                sim_t = _lerp(t_s0, t_s1, u)
                eye = _lerp(eye_p1_start, eye_p1_end, su)
                tgt = tgt_p1
                fov = _lerp(46.0, 44.0, su)

                top_rgb = _read_real_frame(sim_t, blend=True)
                bot_rgb, hero_xy = _render_3d_raw(sim_t, eye, tgt, fov, preview_arc=(u > 0.72))
                comp = _render_split_divider_and_hud(
                    top_rgb, bot_rgb, fonts, traj,
                    phase_label="突破起跳" if traj.is_layup else "起跳出手", speed_label="0.8x 同步",
                    progress_u=global_idx / max(1, n_total - 1),
                    release_u=release_u, swish_u=swish_u,
                    swish_badge=0.0, hero_screen_xy=hero_xy,
                )
                _write_frame(comp)
                global_idx += 1

            # Phase 2: Bullet-Time Hero Orbit (Real ultra-slow top + 3D orbit bottom)
            for i in range(n_p2):
                u = i / max(1, n_p2 - 1)
                su = _smootherstep(0.0, 1.0, u)
                sim_t = _lerp(t_s1, t_s2, u)
                ang = _lerp(orbit_ang0, orbit_ang1, su)
                rad = _lerp(orbit_r0, orbit_r1, _smoothstep(0.0, 0.55, u))
                eye_z = _lerp(orbit_z0, orbit_z1, _smoothstep(0.0, 0.55, u)) + 0.18 * math.sin(u * math.pi)
                eye = np.array([orbit_center[0] + rad * math.cos(ang), orbit_center[1] + rad * math.sin(ang), eye_z], dtype=np.float32)
                tgt = _lerp(tgt_p1, tgt_p2_end, su)
                fov = _lerp(44.0, 40.0, su)

                top_rgb = _read_real_frame(sim_t, blend=True)
                bot_rgb, hero_xy = _render_3d_raw(sim_t, eye, tgt, fov, preview_arc=True)
                comp = _render_split_divider_and_hud(
                    top_rgb, bot_rgb, fonts, traj,
                    phase_label="滞空上篮 3D 环绕" if traj.is_layup else "子弹时间 3D 环绕", speed_label="0.1x 慢放",
                    progress_u=global_idx / max(1, n_total - 1),
                    release_u=release_u, swish_u=swish_u,
                    swish_badge=0.0, hero_screen_xy=hero_xy,
                )
                _write_frame(comp)
                global_idx += 1

            # Phase 3: Ball-Flight Glide -> Front-Rim 3D Swish Close-Up (exact synced swish!)
            for i in range(n_p3):
                u = i / max(1, n_p3 - 1)
                sim_t = _lerp(t_s2, t_s3, u)
                ball_p = traj.ball_pos(sim_t)

                if u < 0.56:
                    v = _smootherstep(0.0, 0.56, u)
                    eye = ((1.0 - v) ** 2) * eye_p2_end + (2.0 * (1.0 - v) * v) * eye_mid + (v ** 2) * eye_rim_start
                    ball_lead = ball_p * 0.78 + rim_pt * 0.22
                    tgt = _lerp(tgt_p2_end, ball_lead, _smoothstep(0.0, 0.22, u))
                    fov = _lerp(41.0, 45.0, math.sin(v * math.pi))
                    plbl = "三维弹道追踪"
                else:
                    v = _smootherstep(0.56, 1.0, u)
                    eye = _lerp(eye_rim_start, eye_rim_end, v)
                    eye[1] += 0.42 * math.sin(v * math.pi)
                    w_ball = 1.0 - _smoothstep(0.56, 0.80, u)
                    tgt = ball_p * (0.45 * w_ball) + (rim_pt - np.array([0.0, 0.0, 0.14], dtype=np.float32)) * (1.0 - 0.45 * w_ball)
                    fov = _lerp(41.0, 35.0, v)
                    plbl = "打板入网特写" if (traj.is_bank_shot and traj.t_bank is not None and sim_t >= traj.t_bank - 0.12) else "篮筐三维特写"

                swish_badge = _smoothstep(traj.t_swish - 0.04, traj.t_swish + 0.14, sim_t)
                top_rgb = _read_real_frame(sim_t, blend=True)
                bot_rgb, _ = _render_3d_raw(sim_t, eye, tgt, fov, preview_arc=False)
                comp = _render_split_divider_and_hud(
                    top_rgb, bot_rgb, fonts, traj,
                    phase_label=plbl, speed_label="0.5x 慢放",
                    progress_u=global_idx / max(1, n_total - 1),
                    release_u=release_u, swish_u=swish_u,
                    swish_badge=swish_badge, hero_screen_xy=None,
                )
                _write_frame(comp)
                global_idx += 1

            # Phase 4: Post-Swish Settle & Pull-Back (synced return to normal speed)
            for i in range(n_p4):
                u = i / max(1, n_p4 - 1)
                su = _smootherstep(0.0, 1.0, u)
                sim_t = _lerp(t_s3, t_s4, u)
                eye = _lerp(eye_rim_end, eye_p4_end, su)
                tgt = _lerp(rim_pt - np.array([0.0, 0.0, 0.14], dtype=np.float32), rim_pt - np.array([0.0, -0.8, 1.15], dtype=np.float32), su)
                fov = _lerp(35.0, 44.0, su)
                swish_badge = 1.0 - _smoothstep(0.55, 0.98, u)

                top_rgb = _read_real_frame(sim_t, blend=True)
                bot_rgb, _ = _render_3d_raw(sim_t, eye, tgt, fov, preview_arc=False)
                comp = _render_split_divider_and_hud(
                    top_rgb, bot_rgb, fonts, traj,
                    phase_label="进球回防", speed_label="0.8x 同步",
                    progress_u=global_idx / max(1, n_total - 1),
                    release_u=release_u, swish_u=swish_u,
                    swish_badge=swish_badge, hero_screen_xy=None,
                )
                _write_frame(comp)
                global_idx += 1
        else:
            # ===============================================================
            # 4-ACT 16:9 CUT MODE (Real -> 3D Orbit -> 3D Rim -> Real)
            # ===============================================================
            n_act1 = int(round(1.50 * fps))
            t_real_start = max(0.0, traj.t_release - 1.35)
            for i in range(n_act1):
                u = i / max(1, n_act1 - 1)
                t_src = t_real_start + (traj.t_release - t_real_start) * (1.0 - (1.0 - u) ** 1.45)
                frame = _read_real_frame(t_src)
                flash = _smoothstep(0.86, 1.0, u) * 0.78
                frame = _apply_flash(frame, flash)
                _write_frame(frame)

            n_act2 = int(round(2.80 * fps))
            orbit_ang0 = math.radians(82.0)
            orbit_ang1 = math.radians(-78.0)

            for i in range(n_act2):
                u = i / max(1, n_act2 - 1)
                su = _smootherstep(0.0, 1.0, u)
                sim_t = (traj.t_release - 0.04) + 0.18 * u

                ang = _lerp(orbit_ang0, orbit_ang1, su)
                rad = _lerp(5.4, 4.15, _smoothstep(0.0, 0.55, u))
                eye_z = _lerp(3.15, 2.15, _smoothstep(0.0, 0.55, u)) + 0.22 * math.sin(u * math.pi)
                eye = np.array([s_pos[0] + rad * math.cos(ang), s_pos[1] + rad * math.sin(ang), eye_z], dtype=np.float32)
                tgt_start = s_pos + dir_to_rim * 1.15 - np.array([0.0, 0.0, 0.15], dtype=np.float32)
                tgt_end = s_pos + dir_to_rim * 0.45 + np.array([0.0, 0.0, 0.05], dtype=np.float32)
                tgt = _lerp(tgt_start, tgt_end, su)
                fov = _lerp(44.0, 41.0, su)

                frame = _render_3d_at(sim_t, eye, tgt, fov, "子弹时间 3D 环绕特写", preview_arc=True, swish_badge=0.0)
                if i < 6:
                    frame = _apply_flash(frame, (1.0 - i / 6.0) * 0.72)
                _write_frame(frame)

            n_act3 = int(round(2.80 * fps))
            sim_t_start = traj.t_release + 0.14
            sim_t_end = traj.t_swish + 0.44

            eye_a2_end = np.array([s_pos[0] + 4.15 * math.cos(orbit_ang1), s_pos[1] + 4.15 * math.sin(orbit_ang1), 2.15], dtype=np.float32)
            tgt_a2_end = s_pos + dir_to_rim * 0.45 + np.array([0.0, 0.0, 0.05], dtype=np.float32)
            eye_mid = np.array([RIM_X + 3.2, RIM_Y + 7.2, 4.75], dtype=np.float32)
            eye_rim_start = np.array([RIM_X + 1.95, RIM_Y + 2.55, 3.35], dtype=np.float32)
            eye_rim_end = np.array([RIM_X - 1.55, RIM_Y + 2.35, 2.80], dtype=np.float32)

            for i in range(n_act3):
                u = i / max(1, n_act3 - 1)
                sim_t = _lerp(sim_t_start, sim_t_end, u)
                ball_p = traj.ball_pos(sim_t)

                if u < 0.56:
                    v = _smootherstep(0.0, 0.56, u)
                    eye = ((1.0 - v) ** 2) * eye_a2_end + (2.0 * (1.0 - v) * v) * eye_mid + (v ** 2) * eye_rim_start
                    ball_lead = ball_p * 0.78 + rim_pt * 0.22
                    tgt = _lerp(tgt_a2_end, ball_lead, _smoothstep(0.0, 0.22, u))
                    fov = _lerp(41.0, 44.0, math.sin(v * math.pi))
                    lbl = "三维弹道追踪"
                else:
                    v = _smootherstep(0.56, 1.0, u)
                    eye = _lerp(eye_rim_start, eye_rim_end, v)
                    eye[1] += 0.45 * math.sin(v * math.pi)
                    w_ball = 1.0 - _smoothstep(0.56, 0.80, u)
                    tgt = ball_p * (0.45 * w_ball) + (rim_pt - np.array([0.0, 0.0, 0.12], dtype=np.float32)) * (1.0 - 0.45 * w_ball)
                    fov = _lerp(41.0, 33.0, v)
                    lbl = "篮筐三维特写"

                swish_badge = _smoothstep(traj.t_swish - 0.04, traj.t_swish + 0.14, sim_t)
                frame = _render_3d_at(sim_t, eye, tgt, fov, lbl, preview_arc=False, swish_badge=swish_badge)
                if u > 0.90:
                    frame = _apply_flash(frame, _smoothstep(0.90, 1.0, u) * 0.72)
                _write_frame(frame)

            n_act4 = int(round(1.50 * fps))
            t_real_back = max(0.0, traj.t_swish - 0.12)
            for i in range(n_act4):
                u = i / max(1, n_act4 - 1)
                t_src = t_real_back + (i / fps)
                frame = _read_real_frame(t_src)
                if i < 6:
                    frame = _apply_flash(frame, (1.0 - i / 6.0) * 0.68)
                badge_a = 1.0 - _smoothstep(0.60, 0.95, u)
                if badge_a > 0.02:
                    frame = _apply_broadcast_hud(frame, fonts, traj, "实拍回放", t_src, show_metrics=False, show_swish_badge=badge_a)
                _write_frame(frame)

    finally:
        cap.release()
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        renderer.release()

    if ret != 0:
        raise RuntimeError(f"FFmpeg encode failed (rc={ret}):\n{stderr_out[-800:]}")

    return {
        "output_path": str(spec.output_path),
        "total_frames": total_frames,
        "duration_sec": round(total_frames / fps, 2),
        "shooter": traj.shooter_name,
        "points": traj.points,
        "is_bank_shot": traj.is_bank_shot,
        "t_bank": round(traj.t_bank, 3) if traj.t_bank is not None else None,
        "t_swish": round(traj.t_swish, 3),
        "bank_pos": [round(float(v), 3) for v in traj.bank_pos] if traj.bank_pos is not None else None,
        "distance_m": round(traj.distance_m, 2),
        "apex_z_m": round(traj.apex_z, 2),
        "entry_deg": round(traj.entry_deg, 1),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate 3D Bullet-Time Shot Close-Up Highlight")
    parser.add_argument("--video", required=True)
    parser.add_argument("--telemetry", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--event-id", default=None)
    parser.add_argument("--focus-player", default=None)
    parser.add_argument("--t-release", type=float, default=None)
    parser.add_argument("--t-swish", type=float, default=None)
    parser.add_argument("--layout", choices=["cut_16x9", "split_9x16"], default="split_9x16")
    parser.add_argument("--body-model", choices=["smpl", "xbot", "capsule"], default="smpl")
    parser.add_argument("--no-nvenc", action="store_true")
    args = parser.parse_args()

    res = generate_shot_3d_closeup(
        ShotHighlightSpec(
            video_path=Path(args.video),
            telemetry_path=Path(args.telemetry),
            output_path=Path(args.output),
            event_id=args.event_id,
            focus_player_id=args.focus_player,
            t_release=args.t_release,
            t_swish=args.t_swish,
            layout=args.layout,
            body_model=args.body_model,
            use_nvenc=not args.no_nvenc,
        )
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
