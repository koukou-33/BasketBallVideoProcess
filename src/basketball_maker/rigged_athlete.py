"""GPU-Skinned Rigged Athletic Humanoid Renderer (Mixamo GLB + YOLO11-Pose).

Loads an open-source rigged GLB athlete mesh (default: Three.js / Mixamo Xbot.glb,
~28k vertices, 67 bones, embedded idle/walk/run mocap animations) and renders it via
ModernGL 3.3+ GPU Linear Blend Skinning (4 bones/vertex):

- Focus Player (Hero): anatomical outfit masking directly on the smooth sculpted mesh
  (crisp off-white jersey with anti-aliased #29 chest/back print, jet-black shorts,
  black athletic knee sleeves, sneakers, golden Fresnel rim-light).
- Other Players ("无脸化素模"): matte architectural porcelain/graphite clay mannequins
  animated with real Mixamo idle/walk/run mocap blended by real court speed.
- Video Pose Integration: extracts real-video motion cues via YOLO11-Pose on GPU
  (arm elevation, knee bend, jump lift) and drives natural multi-segment Mixamo spine,
  shoulder, elbow, wrist gooseneck, and layup knee-drive kinematics.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any, Optional

import cv2
import moderngl
import numpy as np

DEFAULT_GLB_PATH = Path(__file__).resolve().parents[2] / "assets" / "models" / "Xbot.glb"


# ---------------------------------------------------------------------------
# Quaternion & 4x4 Transform Math (glTF convention: [x, y, z, w])
# ---------------------------------------------------------------------------
def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float32,
    )


def _quat_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (q / n).astype(np.float32)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = _quat_norm(q0)
    q1 = _quat_norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return _quat_norm(q0 * (1.0 - t) + q1 * t)
    theta = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / s
    w1 = math.sin(t * theta) / s
    return _quat_norm(q0 * w0 + q1 * w1)


def _euler_xyz_quat(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> np.ndarray:
    """Build quaternion applying X then Y then Z rotations."""
    hx, hy, hz = math.radians(rx_deg) * 0.5, math.radians(ry_deg) * 0.5, math.radians(rz_deg) * 0.5
    qx = np.array([math.sin(hx), 0.0, 0.0, math.cos(hx)], dtype=np.float32)
    qy = np.array([0.0, math.sin(hy), 0.0, math.cos(hy)], dtype=np.float32)
    qz = np.array([0.0, 0.0, math.sin(hz), math.cos(hz)], dtype=np.float32)
    return _quat_norm(_quat_mul(_quat_mul(qz, qy), qx))


def _arm_quat(elev_z_deg: float, swing_y_deg: float, twist_x_deg: float = 0.0) -> np.ndarray:
    """Build intuitive Mixamo arm quaternion: twist around bone (X), elevate in XY plane (Z), then swing forward (Y)."""
    hx = math.radians(twist_x_deg) * 0.5
    hz = math.radians(elev_z_deg) * 0.5
    hy = math.radians(swing_y_deg) * 0.5
    qx = np.array([math.sin(hx), 0.0, 0.0, math.cos(hx)], dtype=np.float32)
    qz = np.array([0.0, 0.0, math.sin(hz), math.cos(hz)], dtype=np.float32)
    qy = np.array([0.0, math.sin(hy), 0.0, math.cos(hy)], dtype=np.float32)
    return _quat_norm(_quat_mul(_quat_mul(qy, qz), qx))


def _trs_mat4(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    x, y, z, w = _quat_norm(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = (1.0 - 2.0 * (yy + zz)) * s[0]
    m[0, 1] = (2.0 * (xy - wz)) * s[1]
    m[0, 2] = (2.0 * (xz + wy)) * s[2]
    m[1, 0] = (2.0 * (xy + wz)) * s[0]
    m[1, 1] = (1.0 - 2.0 * (xx + zz)) * s[1]
    m[1, 2] = (2.0 * (yz - wx)) * s[2]
    m[2, 0] = (2.0 * (xz - wy)) * s[0]
    m[2, 1] = (2.0 * (yz + wx)) * s[1]
    m[2, 2] = (1.0 - 2.0 * (xx + yy)) * s[2]
    m[0, 3], m[1, 3], m[2, 3] = t[0], t[1], t[2]
    return m


def _smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-8:
        return 1.0 if x >= e1 else 0.0
    u = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# Pure-Python GLB Rigged Model Loader (Xbot.glb / Standard Mixamo glTF 2.0)
# ---------------------------------------------------------------------------
_COMP_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_accessor(gltf: dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = _COMP_DTYPES[acc["componentType"]]
    n_comp = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = bv.get("byteStride")
    elem_bytes = np.dtype(dtype).itemsize * n_comp
    if stride and stride != elem_bytes:
        raw = np.frombuffer(bin_data, dtype=np.uint8, offset=offset, count=count * stride).reshape(count, stride)
        arr = np.frombuffer(raw[:, :elem_bytes].tobytes(), dtype=dtype).reshape(count, n_comp)
    else:
        arr = np.frombuffer(bin_data, dtype=dtype, offset=offset, count=count * n_comp)
        if n_comp > 1:
            arr = arr.reshape(count, n_comp)
    return arr.copy()


@dataclass
class MocapClip:
    name: str
    duration: float
    # node_idx -> (times, values)
    rotations: dict[int, tuple[np.ndarray, np.ndarray]]
    translations: dict[int, tuple[np.ndarray, np.ndarray]]


class RiggedGLBModel:
    """Loaded rigged GLB skeleton, skinning mesh, and embedded Mixamo mocap animations."""

    def __init__(self, glb_path: Path = DEFAULT_GLB_PATH) -> None:
        raw = glb_path.read_bytes()
        magic, _ver, _length = struct.unpack("<4sII", raw[:12])
        if magic != b"glTF":
            raise ValueError(f"Invalid GLB file: {glb_path}")
        c0_len, _c0_typ = struct.unpack("<II", raw[12:20])
        gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
        c1_off = 20 + c0_len
        c1_len, _c1_typ = struct.unpack("<II", raw[c1_off : c1_off + 8])
        bin_data = raw[c1_off + 8 : c1_off + 8 + c1_len]

        self.nodes = gltf["nodes"]
        self.num_nodes = len(self.nodes)
        skin = gltf["skins"][0]
        self.joints: list[int] = [int(j) for j in skin["joints"]]
        self.num_joints = len(self.joints)

        # Parent links & topological order
        self.parent: list[int] = [-1] * self.num_nodes
        for idx, n in enumerate(self.nodes):
            for ch in n.get("children", []):
                self.parent[int(ch)] = idx

        self.topo_order: list[int] = []
        visited = set()

        def _visit(ni: int) -> None:
            if ni in visited:
                return
            p = self.parent[ni]
            if p >= 0:
                _visit(p)
            visited.add(ni)
            self.topo_order.append(ni)

        for ni in range(self.num_nodes):
            _visit(ni)

        # Name -> joint index & node index lookup
        self.joint_by_name: dict[str, int] = {}
        self.node_by_joint_name: dict[str, int] = {}
        for ji, ni in enumerate(self.joints):
            nm = str(self.nodes[ni].get("name", ""))
            short = nm.split(":")[-1]
            self.joint_by_name[nm] = ji
            self.joint_by_name[short] = ji
            self.node_by_joint_name[nm] = ni
            self.node_by_joint_name[short] = ni

        # Default rest TRS per node
        self.rest_t: list[np.ndarray] = []
        self.rest_r: list[np.ndarray] = []
        self.rest_s: list[np.ndarray] = []
        for n in self.nodes:
            self.rest_t.append(np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32))
            self.rest_r.append(np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32))
            self.rest_s.append(np.array(n.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32))

        # Inverse bind matrices (glTF stores column-major MAT4 -> transpose each to row-major!)
        ibm_raw = _read_accessor(gltf, bin_data, skin["inverseBindMatrices"]).reshape(self.num_joints, 4, 4)
        self.ibm = np.transpose(ibm_raw, (0, 2, 1)).astype(np.float32)

        # Load & merge all skinned mesh primitives (Beta_Joints + Beta_Surface)
        all_pos: list[np.ndarray] = []
        all_nrm: list[np.ndarray] = []
        all_jnt: list[np.ndarray] = []
        all_wgt: list[np.ndarray] = []
        all_part: list[np.ndarray] = []
        all_idx: list[np.ndarray] = []
        vert_offset = 0

        # Map mesh_index -> node name ('Beta_Joints' vs 'Beta_Surface')
        mesh_names: dict[int, str] = {}
        for n in self.nodes:
            if "mesh" in n:
                mesh_names[int(n["mesh"])] = str(n.get("name", ""))

        for mi, mesh in enumerate(gltf.get("meshes", [])):
            mname = mesh_names.get(mi, mesh.get("name", ""))
            is_inner_joints = "Joint" in mname
            for prim in mesh["primitives"]:
                attrs = prim["attributes"]
                pos = _read_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float32)
                nrm = _read_accessor(gltf, bin_data, attrs["NORMAL"]).astype(np.float32)
                jnt = _read_accessor(gltf, bin_data, attrs["JOINTS_0"]).astype(np.float32)
                wgt = _read_accessor(gltf, bin_data, attrs["WEIGHTS_0"]).astype(np.float32)
                # Normalize weights
                wsum = np.maximum(wgt.sum(axis=1, keepdims=True), 1e-6)
                wgt = wgt / wsum
                idx = _read_accessor(gltf, bin_data, prim["indices"]).astype(np.uint32) + vert_offset

                part = self._classify_outfit_parts(pos, jnt, wgt, is_inner_joints)

                all_pos.append(pos)
                all_nrm.append(nrm)
                all_jnt.append(jnt)
                all_wgt.append(wgt)
                all_part.append(part)
                all_idx.append(idx)
                vert_offset += pos.shape[0]

        self.positions = np.vstack(all_pos).astype(np.float32)
        self.normals = np.vstack(all_nrm).astype(np.float32)
        self.joint_ids = np.vstack(all_jnt).astype(np.float32)
        self.weights = np.vstack(all_wgt).astype(np.float32)
        self.part_ids = np.concatenate(all_part).astype(np.float32)
        self.indices = np.concatenate(all_idx).astype(np.uint32)

        # Rest height in model space (approx 1.77m for Beta_Surface; normalize to 1.85m athlete height)
        self.rest_y_min = float(self.positions[:, 1].min())
        self.rest_y_max = float(self.positions[:, 1].max())
        self.rest_height = max(0.5, self.rest_y_max - self.rest_y_min)

        # Load embedded animations (idle, walk, run)
        self.clips: dict[str, MocapClip] = {}
        for anim in gltf.get("animations", []):
            aname = str(anim.get("name", ""))
            rots: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            trans: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            max_t = 0.0
            samplers = anim.get("samplers", [])
            for ch in anim.get("channels", []):
                tgt = ch.get("target", {})
                if "node" not in tgt:
                    continue
                ni = int(tgt["node"])
                path = tgt.get("path", "")
                smp = samplers[int(ch["sampler"])]
                times = _read_accessor(gltf, bin_data, smp["input"]).astype(np.float32).reshape(-1)
                vals = _read_accessor(gltf, bin_data, smp["output"]).astype(np.float32)
                if len(times) > 0:
                    max_t = max(max_t, float(times[-1]))
                if path == "rotation":
                    rots[ni] = (times, vals.reshape(-1, 4))
                elif path == "translation":
                    trans[ni] = (times, vals.reshape(-1, 3))
            self.clips[aname] = MocapClip(name=aname, duration=max(0.01, max_t), rotations=rots, translations=trans)

    def _classify_outfit_parts(
        self,
        pos: np.ndarray,
        jnt: np.ndarray,
        wgt: np.ndarray,
        is_inner_joints: bool,
    ) -> np.ndarray:
        """Assign per-vertex athletic outfit IDs in rest T-pose:
        0 = skin/head/arms/calves, 1 = jersey torso, 2 = shorts, 3 = knee sleeves, 4 = sneakers, 5 = inner joint trim.
        """
        n = pos.shape[0]
        if is_inner_joints:
            return np.full(n, 5.0, dtype=np.float32)

        dom_j = jnt[np.arange(n), np.argmax(wgt, axis=1)].astype(np.int32)
        x = pos[:, 0]
        y = pos[:, 1]
        part = np.zeros(n, dtype=np.float32)  # default skin/head/arms/calves

        # Joint ID groups (Xbot Mixamo)
        torso_j = {1, 2, 3, 9, 33}  # Spine, Spine1, Spine2, L/R Shoulder
        hips_j = {0}
        upleg_j = {57, 62}
        leg_j = {58, 63}
        foot_j = {59, 60, 61, 64, 65, 66}

        is_torso = np.isin(dom_j, list(torso_j)) & (np.abs(x) < 0.25) & (y > 1.02) & (y < 1.48)
        is_hips = np.isin(dom_j, list(hips_j))
        is_upleg = np.isin(dom_j, list(upleg_j))
        is_leg = np.isin(dom_j, list(leg_j))
        is_foot = np.isin(dom_j, list(foot_j))

        # Basketball tank jersey (covers chest/back/shoulders neatly, leaves arms & neck clean!)
        part[is_torso] = 1.0
        # Athletic basketball shorts (hips down to mid-thigh)
        part[is_hips | (is_upleg & (y >= 0.64))] = 2.0
        # Black compression knee sleeves (around knees, y ~ 0.41..0.64)
        part[(is_upleg & (y < 0.64)) | (is_leg & (y >= 0.39))] = 3.0
        # Athletic sneakers (feet & ankles)
        part[is_foot | (is_leg & (y < 0.14))] = 4.0
        return part

    def sample_clip_pose(self, clip_name: str, time_sec: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Sample local (translations, rotations) for all nodes from an embedded Mixamo clip."""
        t_list = [v.copy() for v in self.rest_t]
        r_list = [v.copy() for v in self.rest_r]
        clip = self.clips.get(clip_name)
        if clip is None:
            return t_list, r_list

        t_loop = time_sec % clip.duration
        for ni, (times, vals) in clip.rotations.items():
            if len(times) == 1:
                r_list[ni] = vals[0].copy()
            else:
                k = int(np.searchsorted(times, t_loop, side="right")) - 1
                k = max(0, min(len(times) - 2, k))
                dt = max(1e-6, float(times[k + 1] - times[k]))
                frac = max(0.0, min(1.0, (t_loop - float(times[k])) / dt))
                r_list[ni] = _quat_slerp(vals[k], vals[k + 1], frac)

        for ni, (times, vals) in clip.translations.items():
            # Keep hips X/Z anchored at origin so our real court trajectory drives horizontal motion!
            if len(times) == 1:
                tv = vals[0].copy()
            else:
                k = int(np.searchsorted(times, t_loop, side="right")) - 1
                k = max(0, min(len(times) - 2, k))
                dt = max(1e-6, float(times[k + 1] - times[k]))
                frac = max(0.0, min(1.0, (t_loop - float(times[k])) / dt))
                tv = vals[k] * (1.0 - frac) + vals[k + 1] * frac
            if ni == self.node_by_joint_name.get("Hips"):
                t_list[ni][1] = tv[1]  # keep natural vertical stride bounce!
            else:
                t_list[ni] = tv
        return t_list, r_list

    def compute_skin_matrices(
        self,
        local_t: list[np.ndarray],
        local_r: list[np.ndarray],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run Forward Kinematics and return (67x4x4 skinning matrices, key joint positions in model space)."""
        world = [np.eye(4, dtype=np.float32) for _ in range(self.num_nodes)]
        for ni in self.topo_order:
            loc = _trs_mat4(local_t[ni], local_r[ni], self.rest_s[ni])
            p = self.parent[ni]
            world[ni] = (world[p] @ loc) if p >= 0 else loc

        skin_mats = np.empty((self.num_joints, 4, 4), dtype=np.float32)
        for ji, ni in enumerate(self.joints):
            skin_mats[ji] = world[ni] @ self.ibm[ji]

        # Extract key joint positions in model meters (Y-up, +Z forward)
        key_pos: dict[str, np.ndarray] = {}
        for kname in ("Hips", "Head", "HeadTop_End", "RightHand", "LeftHand", "RightFoot", "LeftFoot"):
            ni = self.node_by_joint_name.get(kname)
            if ni is not None:
                key_pos[kname] = world[ni][:3, 3].copy()
        return skin_mats, key_pos


# ---------------------------------------------------------------------------
# Real-Video YOLO11-Pose Cue Extractor (GPU)
# ---------------------------------------------------------------------------
@dataclass
class VideoPoseCues:
    times: np.ndarray
    arm_raise: np.ndarray  # [0..1] shooting/reaching arm elevation
    knee_bend: np.ndarray  # [0..1] crouch/gather knee flexion
    jump_lift: np.ndarray  # [0..1] vertical foot lift above floor
    torso_lean: np.ndarray  # [-1..1] subtle torso lean cue

    def sample(self, t: float) -> tuple[float, float, float, float]:
        if len(self.times) == 0:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            float(np.interp(t, self.times, self.arm_raise)),
            float(np.interp(t, self.times, self.knee_bend)),
            float(np.interp(t, self.times, self.jump_lift)),
            float(np.interp(t, self.times, self.torso_lean)),
        )


def extract_video_pose_cues(
    video_path: Path,
    telemetry_data: dict[str, Any],
    shooter_id: str,
    t_start: float,
    t_end: float,
    pose_weights: str = "yolo11s-pose.pt",
) -> VideoPoseCues:
    """Run YOLO11-Pose on GPU over [t_start, t_end] to extract real shooter pose curves."""
    empty = VideoPoseCues(np.array([], dtype=np.float32), np.array([]), np.array([]), np.array([]), np.array([]))
    try:
        from ultralytics import YOLO
    except Exception:
        return empty

    # Gather shooter bboxes over window
    bboxes: list[tuple[float, list[float]]] = []
    for fr in telemetry_data.get("frames", []):
        ft = float(fr["t"])
        if ft < t_start - 0.1 or ft > t_end + 0.1:
            continue
        for p in fr.get("players", []):
            if str(p["id"]) == shooter_id and p.get("bbox"):
                bboxes.append((ft, [float(v) for v in p["bbox"]]))
                break
    if len(bboxes) < 4:
        return empty

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return empty
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920.0)
    h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080.0)

    try:
        model = YOLO(pose_weights)
    except Exception:
        cap.release()
        return empty

    # Sample every 2nd telemetry frame (~15Hz) for fast GPU pose extraction (~0.4s total!)
    ts_out: list[float] = []
    arm_out: list[float] = []
    knee_out: list[float] = []
    foot_y_out: list[float] = []
    lean_out: list[float] = []

    for idx in range(0, len(bboxes), 2):
        ft, bb = bboxes[idx]
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(ft * fps))))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        # Crop padded region around shooter for crystal-clear high-res pose estimation
        x1, y1, x2, y2 = bb[0] * w, bb[1] * h, bb[2] * w, bb[3] * h
        bw, bh = max(20.0, x2 - x1), max(40.0, y2 - y1)
        pad_x, pad_y = bw * 0.65, bh * 0.35
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(int(w), int(x2 + pad_x))
        cy2 = min(int(h), int(y2 + pad_y))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        res = model.predict(crop, verbose=False, conf=0.25)
        if not res or res[0].keypoints is None or res[0].keypoints.xy.shape[0] == 0:
            continue

        # Pick skeleton closest to crop center
        kps_all = res[0].keypoints.xy.cpu().numpy()
        confs_all = res[0].keypoints.conf.cpu().numpy() if res[0].keypoints.conf is not None else np.ones(kps_all.shape[:2])
        ccx, ccy = (cx2 - cx1) * 0.5, (cy2 - cy1) * 0.5
        best_i = 0
        best_d = 1e9
        for pi in range(kps_all.shape[0]):
            valid = confs_all[pi] > 0.2
            if not np.any(valid):
                continue
            mx, my = kps_all[pi, valid, 0].mean(), kps_all[pi, valid, 1].mean()
            d = math.hypot(mx - ccx, my - ccy)
            if d < best_d:
                best_d = d
                best_i = pi
        kp = kps_all[best_i]
        cf = confs_all[best_i]

        # COCO indices: 5=LSh, 6=RSh, 7=LElb, 8=RElb, 9=LWri, 10=RWri, 11=LHip, 12=RHip, 13=LKnee, 14=RKnee, 15=LAnk, 16=RAnk
        sh_y = np.mean([kp[i, 1] for i in (5, 6) if cf[i] > 0.25] or [bh * 0.25])
        hip_y = np.mean([kp[i, 1] for i in (11, 12) if cf[i] > 0.25] or [bh * 0.55])
        torso_h = max(18.0, abs(hip_y - sh_y))

        # Highest wrist relative to shoulders (positive = raised above shoulders!)
        wrists_y = [kp[i, 1] for i in (9, 10) if cf[i] > 0.25]
        if wrists_y:
            high_w_y = min(wrists_y)
            arm_val = max(0.0, min(1.0, (sh_y - high_w_y + 0.35 * torso_h) / (1.45 * torso_h)))
        else:
            arm_val = 0.0

        # Knee bend (shortened hip-to-ankle vertical ratio indicates deep gather crouch!)
        anks_y = [kp[i, 1] for i in (15, 16) if cf[i] > 0.20]
        if anks_y:
            low_ank_y = max(anks_y)
            leg_ratio = (low_ank_y - hip_y) / torso_h
            knee_val = max(0.0, min(1.0, (1.45 - leg_ratio) / 0.55))
            foot_y_global = (cy1 + low_ank_y) / h
        else:
            knee_val = 0.0
            foot_y_global = bb[3]

        # Subtle torso lean from shoulder-hip horizontal offset
        sh_x = np.mean([kp[i, 0] for i in (5, 6) if cf[i] > 0.25] or [ccx])
        hip_x = np.mean([kp[i, 0] for i in (11, 12) if cf[i] > 0.25] or [ccx])
        lean_val = max(-1.0, min(1.0, (sh_x - hip_x) / max(15.0, torso_h)))

        ts_out.append(ft)
        arm_out.append(arm_val)
        knee_out.append(knee_val)
        foot_y_out.append(foot_y_global)
        lean_out.append(lean_val)

    cap.release()
    if len(ts_out) < 4:
        return empty

    ts_arr = np.array(ts_out, dtype=np.float32)
    arm_arr = np.array(arm_out, dtype=np.float32)
    knee_arr = np.array(knee_out, dtype=np.float32)
    foot_arr = np.array(foot_y_out, dtype=np.float32)
    lean_arr = np.array(lean_out, dtype=np.float32)

    # Convert foot image-Y into normalized vertical jump lift above standing baseline (75th percentile foot Y)
    ground_y = float(np.percentile(foot_arr, 78))
    jump_arr = np.clip((ground_y - foot_arr) / 0.065, 0.0, 1.0)

    # Smooth curves cleanly
    if len(ts_arr) >= 5:
        k = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)
        arm_arr = np.convolve(np.pad(arm_arr, 2, mode="edge"), k, mode="valid")
        knee_arr = np.convolve(np.pad(knee_arr, 2, mode="edge"), k, mode="valid")
        jump_arr = np.convolve(np.pad(jump_arr, 2, mode="edge"), k, mode="valid")
        lean_arr = np.convolve(np.pad(lean_arr, 2, mode="edge"), k, mode="valid")

    return VideoPoseCues(ts_arr, arm_arr, knee_arr, jump_arr, lean_arr)


# ---------------------------------------------------------------------------
# Fluid Mixamo 67-Bone Basketball Pose Synthesizer
# ---------------------------------------------------------------------------
def _blend_poses(
    t_a: list[np.ndarray],
    r_a: list[np.ndarray],
    t_b: list[np.ndarray],
    r_b: list[np.ndarray],
    alpha: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    a = max(0.0, min(1.0, float(alpha)))
    if a <= 1e-4:
        return t_a, r_a
    if a >= 1.0 - 1e-4:
        return t_b, r_b
    t_out = [ta * (1.0 - a) + tb * a for ta, tb in zip(t_a, t_b)]
    r_out = [_quat_slerp(ra, rb, a) for ra, rb in zip(r_a, r_b)]
    return t_out, r_out


def evaluate_basketball_bones(
    model: RiggedGLBModel,
    pose_mode: str,
    phase: float,
    jump_z: float,
    speed_mps: float,
    sim_t: float,
    player_seed: int = 0,
    pose_cues: Optional[VideoPoseCues] = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute graceful 67-bone Mixamo skinning matrices for shooter / layup / contest / off-ball players."""
    # Start from real Mixamo mocap idle/walk/run blended smoothly by ground velocity!
    phase_off = (player_seed % 11) * 0.19
    if speed_mps < 0.45:
        t_base, r_base = model.sample_clip_pose("idle", sim_t * 0.85 + phase_off)
    elif speed_mps < 2.2:
        w_walk = _smoothstep(0.45, 1.35, speed_mps)
        t_i, r_i = model.sample_clip_pose("idle", sim_t * 0.85 + phase_off)
        t_w, r_w = model.sample_clip_pose("walk", sim_t * (0.9 + 0.35 * speed_mps) + phase_off)
        t_base, r_base = _blend_poses(t_i, r_i, t_w, r_w, w_walk)
    else:
        w_run = _smoothstep(2.0, 3.6, speed_mps)
        t_w, r_w = model.sample_clip_pose("walk", sim_t * 1.45 + phase_off)
        t_r, r_r = model.sample_clip_pose("run", sim_t * (0.85 + 0.22 * speed_mps) + phase_off)
        t_base, r_base = _blend_poses(t_w, r_w, t_r, r_r, w_run)

    def _set_rot(r_arr: list[np.ndarray], jname: str, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> None:
        ni = model.node_by_joint_name.get(jname)
        if ni is not None:
            r_arr[ni] = _euler_xyz_quat(rx, ry, rz)

    def _mul_rot(r_arr: list[np.ndarray], jname: str, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> None:
        ni = model.node_by_joint_name.get(jname)
        if ni is not None:
            r_arr[ni] = _quat_norm(_quat_mul(r_arr[ni], _euler_xyz_quat(rx, ry, rz)))

    def _set_arm(r_arr: list[np.ndarray], jname: str, elev_z: float = 0.0, swing_y: float = 0.0, twist_x: float = 0.0) -> None:
        ni = model.node_by_joint_name.get(jname)
        if ni is not None:
            r_arr[ni] = _arm_quat(elev_z, swing_y, twist_x)

    # Read optional real-video YOLO11-Pose cues for shooter/layup micro-timing
    cue_arm, cue_knee, _cue_jump, cue_lean = pose_cues.sample(sim_t) if pose_cues is not None else (0.0, 0.0, 0.0, 0.0)

    if pose_mode == "other":
        # Natural Mixamo mocap movement + subtle athletic arm readiness & slight head look!
        _mul_rot(r_base, "Neck", rx=-4.0, ry=6.0 * math.sin(sim_t * 1.6 + phase_off))
        return model.compute_skin_matrices(t_base, r_base)

    # Build sculpted athletic basketball pose in clean rest basis, then blend smoothly with mocap base
    t_pose = [v.copy() for v in model.rest_t]
    r_pose = [v.copy() for v in model.rest_r]
    hips_ni = model.node_by_joint_name["Hips"]

    if pose_mode == "contest":
        # Athletic defensive close-out: low agile hips, slight torso twist, right arm reaching HIGH skyward!
        raise_k = _smoothstep(-0.35, 0.12, phase) * (1.0 - 0.55 * _smoothstep(0.45, 0.95, phase))
        crouch_k = 1.0 - 0.55 * raise_k
        t_pose[hips_ni][1] = model.rest_t[hips_ni][1] - 11.0 * crouch_k

        _set_rot(r_pose, "Spine", rx=8.0 * crouch_k, ry=-8.0)
        _set_rot(r_pose, "Spine1", rx=6.0 * crouch_k, ry=-6.0)
        _set_rot(r_pose, "Spine2", rx=3.0 * crouch_k, ry=-5.0)
        _set_rot(r_pose, "Neck", rx=-14.0, ry=10.0)
        _set_rot(r_pose, "Head", rx=-10.0, ry=6.0)

        _set_rot(r_pose, "LeftUpLeg", rx=-26.0 * crouch_k - 8.0, ry=8.0, rz=12.0)
        _set_rot(r_pose, "LeftLeg", rx=42.0 * crouch_k + 12.0)
        _set_rot(r_pose, "LeftFoot", rx=-14.0 * crouch_k)
        _set_rot(r_pose, "RightUpLeg", rx=-22.0 * crouch_k - 6.0, ry=-8.0, rz=-10.0)
        _set_rot(r_pose, "RightLeg", rx=38.0 * crouch_k + 10.0)
        _set_rot(r_pose, "RightFoot", rx=-12.0 * crouch_k)

        # Right arm reaches HIGH overhead (elev_z = -68° -> +Y up, swing_y = +58° -> +Z forward!)
        _set_arm(r_pose, "RightShoulder", elev_z=-18.0 * raise_k, swing_y=8.0 * raise_k)
        _set_arm(r_pose, "RightArm", elev_z=52.0 - 122.0 * raise_k, swing_y=20.0 + 48.0 * raise_k, twist_x=-20.0 * raise_k)
        _set_rot(r_pose, "RightForeArm", ry=50.0 - 38.0 * raise_k)
        _set_rot(r_pose, "RightHand", rz=12.0)
        # Left balance arm held low-out athletically
        _set_arm(r_pose, "LeftShoulder", elev_z=-6.0, swing_y=0.0)
        _set_arm(r_pose, "LeftArm", elev_z=-48.0, swing_y=-24.0)
        _set_rot(r_pose, "LeftForeArm", ry=-46.0)

        blend_w = _smoothstep(-0.85, -0.15, phase)
        t_out, r_out = _blend_poses(t_base, r_base, t_pose, r_pose, blend_w)
        return model.compute_skin_matrices(t_out, r_out)

    if pose_mode == "layup":
        # Graceful high-flying basketball layup: explosive one-foot knee-drive + skyward finger-roll extension!
        takeoff_k = _smoothstep(-0.32, 0.04, phase) * (1.0 - _smoothstep(0.62, 1.0, phase))
        ext_k = _smoothstep(-0.18, 0.14, phase) * (1.0 - 0.65 * _smoothstep(0.60, 1.0, phase))
        ext_k = max(ext_k, 0.35 * cue_arm * takeoff_k)

        # Graceful airborne arch & shoulder reach torque toward basket
        _set_rot(r_pose, "Hips", rx=6.0 - 10.0 * takeoff_k, ry=10.0 * takeoff_k, rz=-5.0 * takeoff_k)
        _set_rot(r_pose, "Spine", rx=6.0 - 8.0 * takeoff_k, ry=6.0 * takeoff_k, rz=3.0 * takeoff_k)
        _set_rot(r_pose, "Spine1", rx=4.0 - 6.0 * takeoff_k, ry=7.0 * takeoff_k, rz=3.0 * takeoff_k)
        _set_rot(r_pose, "Spine2", rx=2.0 - 5.0 * takeoff_k, ry=7.0 * takeoff_k, rz=4.0 * takeoff_k)
        _set_rot(r_pose, "Neck", rx=-14.0 * takeoff_k - 6.0, ry=-10.0 * takeoff_k)
        _set_rot(r_pose, "Head", rx=-16.0 * takeoff_k - 6.0, ry=-8.0 * takeoff_k)

        # Classic one-foot layup legs: right knee driven high, left takeoff leg extended gracefully down-back
        _set_rot(r_pose, "RightUpLeg", rx=-82.0 * takeoff_k - 12.0, ry=-6.0, rz=-5.0)
        _set_rot(r_pose, "RightLeg", rx=90.0 * takeoff_k + 16.0)
        _set_rot(r_pose, "RightFoot", rx=-26.0 * takeoff_k)

        _set_rot(r_pose, "LeftUpLeg", rx=20.0 * takeoff_k - 8.0, ry=6.0, rz=4.0)
        _set_rot(r_pose, "LeftLeg", rx=18.0 * takeoff_k + 10.0)
        _set_rot(r_pose, "LeftFoot", rx=-38.0 * takeoff_k)

        # Right shooting arm: sweeps SKYWARD (elev_z = -74° up, swing_y = +66° forward) for finger-roll!
        _set_arm(r_pose, "RightShoulder", elev_z=-24.0 * ext_k, swing_y=12.0 * ext_k)
        _set_arm(r_pose, "RightArm", elev_z=46.0 - 120.0 * ext_k, swing_y=28.0 + 42.0 * ext_k, twist_x=-25.0 * ext_k)
        _set_rot(r_pose, "RightForeArm", ry=82.0 - 70.0 * ext_k)
        _set_rot(r_pose, "RightHand", rx=10.0 * ext_k, rz=32.0 * _smoothstep(0.0, 0.22, phase))

        # Left off-arm: athletic low-chest balance & defender shield
        _set_arm(r_pose, "LeftShoulder", elev_z=-6.0, swing_y=-6.0)
        _set_arm(r_pose, "LeftArm", elev_z=-42.0 - 12.0 * takeoff_k, swing_y=-30.0, twist_x=15.0)
        _set_rot(r_pose, "LeftForeArm", ry=-72.0 + 18.0 * takeoff_k)
        _set_rot(r_pose, "LeftHand", rz=-12.0)

        layup_w = _smoothstep(-0.75, -0.18, phase) * (1.0 - 0.55 * _smoothstep(0.75, 1.0, phase))
        t_out, r_out = _blend_poses(t_base, r_base, t_pose, r_pose, layup_w)
        return model.compute_skin_matrices(t_out, r_out)

    # Default: Graceful Basketball Jump Shot ("shooter")
    dip_k = _smoothstep(-0.95, -0.30, phase) * (1.0 - _smoothstep(-0.26, 0.02, phase))
    dip_k = max(dip_k, 0.45 * cue_knee * (1.0 if phase < 0.0 else 0.0))
    air_k = _smoothstep(-0.22, 0.02, phase) * (1.0 - _smoothstep(0.58, 0.96, phase))
    rel_k = _smoothstep(-0.18, 0.12, phase) * (1.0 - 0.72 * _smoothstep(0.68, 1.0, phase))
    rel_k = max(rel_k, 0.35 * cue_arm * air_k)
    flick_k = _smoothstep(-0.02, 0.16, phase) * (1.0 - 0.65 * _smoothstep(0.70, 1.0, phase))

    t_pose[hips_ni][1] = model.rest_t[hips_ni][1] - 16.0 * dip_k

    # Authentic NBA 12° hip/shoulder alignment + smooth airborne arch
    _set_rot(r_pose, "Hips", rx=8.0 * dip_k - 5.0 * air_k, ry=12.0, rz=0.0)
    _set_rot(r_pose, "Spine", rx=9.0 * dip_k - 4.0 * air_k, ry=4.0, rz=2.0 * rel_k)
    _set_rot(r_pose, "Spine1", rx=7.0 * dip_k - 4.0 * air_k, ry=4.0, rz=2.0 * rel_k)
    _set_rot(r_pose, "Spine2", rx=4.0 * dip_k - 3.0 * air_k, ry=4.0, rz=2.0 * rel_k)
    _set_rot(r_pose, "Neck", rx=-10.0 * air_k - 4.0, ry=-10.0)
    _set_rot(r_pose, "Head", rx=-12.0 * air_k - 4.0, ry=-10.0)

    # Legs: gather crouch -> graceful airborne sway
    _set_rot(r_pose, "RightUpLeg", rx=-46.0 * dip_k - 14.0 * air_k - 4.0, ry=-6.0, rz=-5.0)
    _set_rot(r_pose, "RightLeg", rx=72.0 * dip_k + 18.0 * air_k + 8.0)
    _set_rot(r_pose, "RightFoot", rx=-20.0 * dip_k - 26.0 * air_k)

    _set_rot(r_pose, "LeftUpLeg", rx=-42.0 * dip_k - 8.0 * air_k - 4.0, ry=6.0, rz=6.0)
    _set_rot(r_pose, "LeftLeg", rx=68.0 * dip_k + 22.0 * air_k + 8.0)
    _set_rot(r_pose, "LeftFoot", rx=-18.0 * dip_k - 28.0 * air_k)

    # Right shooting arm: high 64° overhead release + textbook gooseneck wrist flick!
    _set_arm(r_pose, "RightShoulder", elev_z=-18.0 * rel_k, swing_y=10.0 * rel_k)
    _set_arm(r_pose, "RightArm", elev_z=46.0 - 112.0 * rel_k - 20.0 * dip_k, swing_y=28.0 + 48.0 * rel_k + 20.0 * dip_k, twist_x=-28.0 * rel_k)
    _set_rot(r_pose, "RightForeArm", ry=96.0 * (1.0 - 0.80 * rel_k) + 12.0)
    _set_rot(r_pose, "RightHand", rx=8.0 * flick_k, rz=58.0 * flick_k - 14.0 * dip_k)

    # Left guide hand: supports ball up near forehead then opens gracefully beside release!
    _set_arm(r_pose, "LeftShoulder", elev_z=12.0 * rel_k, swing_y=-8.0 * rel_k)
    _set_arm(r_pose, "LeftArm", elev_z=-46.0 + 96.0 * rel_k + 20.0 * dip_k, swing_y=-28.0 - 44.0 * rel_k - 20.0 * dip_k, twist_x=22.0 * rel_k)
    _set_rot(r_pose, "LeftForeArm", ry=-86.0 * (1.0 - 0.42 * rel_k) - 18.0)
    _set_rot(r_pose, "LeftHand", rz=-12.0)

    # Softly blend from Mixamo idle/walk into shooter form
    shoot_w = _smoothstep(-1.0, -0.55, phase)
    t_out, r_out = _blend_poses(t_base, r_base, t_pose, r_pose, shoot_w)
    return model.compute_skin_matrices(t_out, r_out)


# ---------------------------------------------------------------------------
# GPU Linear Blend Skinning Shader (ModernGL 3.3 Core)
# ---------------------------------------------------------------------------
SKIN_VERT_SHADER = """
#version 330
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat4 u_bones[67];

in vec3 in_pos;
in vec3 in_norm;
in vec4 in_joints;
in vec4 in_weights;
in float in_part;

out vec3 v_pos;
out vec3 v_norm;
out vec3 v_rest_pos;
out float v_part;

void main() {
    ivec4 j = ivec4(in_joints + 0.5);
    mat4 skin = in_weights.x * u_bones[j.x]
              + in_weights.y * u_bones[j.y]
              + in_weights.z * u_bones[j.z]
              + in_weights.w * u_bones[j.w];

    vec4 skinned_pos = skin * vec4(in_pos, 1.0);
    vec3 skinned_nrm = normalize(mat3(skin) * in_norm);

    vec4 world_pos = u_model * skinned_pos;
    v_pos = world_pos.xyz;
    v_norm = normalize(mat3(u_model) * skinned_nrm);
    v_rest_pos = in_pos;
    v_part = in_part;
    gl_Position = u_mvp * world_pos;
}
"""

SKIN_FRAG_SHADER = """
#version 330
uniform vec3 u_eye;
uniform int u_is_hero;
uniform int u_is_teammate;
uniform vec3 u_jersey_col;
uniform vec3 u_shorts_col;
uniform vec3 u_accent_col;
uniform int u_has_num_29;

in vec3 v_pos;
in vec3 v_norm;
in vec3 v_rest_pos;
in float v_part;

out vec4 f_color;

// Crisp anti-aliased 2D segment distance for jersey number rendering right on sculpted torso!
float sdSegment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

float jersey29Mask(vec3 rp) {
    // Broad sculpted upper back (-z) & chest (+z) plate: y in [1.22, 1.44]
    if (rp.y < 1.22 || rp.y > 1.44 || abs(rp.x) > 0.145) return 0.0;
    bool is_back = rp.z < -0.04;
    bool is_front = rp.z > 0.05;
    if (!is_back && !is_front) return 0.0;

    // Local 2D UV on jersey panel: u in [-1, 1] left-to-right when viewing that side!
    // (+X is character's LEFT, so from behind (-z) +X is viewer's left -> u = -rp.x!)
    float u = (is_back ? -rp.x : rp.x) / 0.105;
    float v = (rp.y - 1.335) / 0.078;
    vec2 p = vec2(u, v);

    float d = 10.0;
    // Digit '2' on left (u in [-0.88, -0.10])
    d = min(d, sdSegment(p, vec2(-0.84,  0.76), vec2(-0.14,  0.76)));
    d = min(d, sdSegment(p, vec2(-0.14,  0.76), vec2(-0.14,  0.04)));
    d = min(d, sdSegment(p, vec2(-0.14,  0.04), vec2(-0.84,  0.04)));
    d = min(d, sdSegment(p, vec2(-0.84,  0.04), vec2(-0.84, -0.76)));
    d = min(d, sdSegment(p, vec2(-0.84, -0.76), vec2(-0.14, -0.76)));

    // Digit '9' on right (u in [0.14, 0.84])
    d = min(d, sdSegment(p, vec2( 0.14,  0.76), vec2( 0.84,  0.76)));
    d = min(d, sdSegment(p, vec2( 0.84,  0.76), vec2( 0.84, -0.76)));
    d = min(d, sdSegment(p, vec2( 0.14,  0.76), vec2( 0.14,  0.04)));
    d = min(d, sdSegment(p, vec2( 0.14,  0.04), vec2( 0.84,  0.04)));
    d = min(d, sdSegment(p, vec2( 0.14, -0.76), vec2( 0.84, -0.76)));

    return 1.0 - smoothstep(0.11, 0.155, d);
}

void main() {
    vec3 N = normalize(v_norm);
    vec3 V = normalize(u_eye - v_pos);
    int part = int(v_part + 0.5);

    vec3 base_col;
    float rough = 0.65;
    float rim_k = 0.22;
    vec3 rim_tint = vec3(0.75, 0.85, 1.0);

    if (u_is_hero == 1) {
        rim_k = 0.72;
        rim_tint = vec3(1.00, 0.74, 0.28);
        if (part == 1) {
            // Crisp athletic white jersey + navy trim & crisp #29 print
            base_col = u_jersey_col;
            rough = 0.56;
            if (u_has_num_29 == 1) {
                float m29 = jersey29Mask(v_rest_pos);
                base_col = mix(base_col, u_accent_col, m29);
            }
            // Subtle athletic collar trim
            if (v_rest_pos.y > 1.43 && abs(v_rest_pos.x) < 0.14) {
                base_col = mix(base_col, u_accent_col, 0.65);
            }
        } else if (part == 2) {
            base_col = u_shorts_col;
            rough = 0.62;
        } else if (part == 3) {
            base_col = vec3(0.10, 0.12, 0.16); // Black athletic knee sleeves
            rough = 0.58;
        } else if (part == 4) {
            base_col = vec3(0.15, 0.18, 0.24); // Athletic sneakers
            rough = 0.42;
        } else if (part == 5) {
            // Recessed inner joint seams match nearby outfit smoothly!
            if (v_rest_pos.y > 1.04 && v_rest_pos.y < 1.45 && abs(v_rest_pos.x) < 0.24) {
                base_col = u_jersey_col * 0.88;
            } else if (v_rest_pos.y >= 0.62 && v_rest_pos.y <= 1.04) {
                base_col = u_shorts_col * 0.88;
            } else if (v_rest_pos.y >= 0.39 && v_rest_pos.y < 0.62) {
                base_col = vec3(0.09, 0.11, 0.15);
            } else {
                base_col = vec3(0.76, 0.60, 0.49);
            }
            rough = 0.68;
        } else {
            // Sculpted matte athlete skin tone (clean faceless sculpture)
            base_col = vec3(0.84, 0.68, 0.56);
            rough = 0.58;
        }
    } else {
        // 无脸化素模 (Museum-grade architectural satin clay mannequin!)
        if (u_is_teammate == 1) {
            base_col = (part == 5) ? vec3(0.56, 0.61, 0.69) : vec3(0.74, 0.78, 0.85);
            rim_tint = vec3(0.82, 0.88, 0.98);
        } else {
            base_col = (part == 5) ? vec3(0.22, 0.26, 0.33) : vec3(0.36, 0.41, 0.50);
            rim_tint = vec3(0.55, 0.72, 0.82);
        }
        rough = 0.78;
        rim_k = 0.28;
    }

    // 3-point gallery studio arena lighting
    vec3 L1 = normalize(vec3(7.5, 4.2, 11.5) - v_pos);
    vec3 L2 = normalize(vec3(-4.0, 11.5, 6.5) - v_pos);
    vec3 L3 = normalize(vec3(18.0, 10.0, 5.5) - v_pos);

    float d1 = max(dot(N, L1) * 0.74 + 0.26, 0.0);
    float d2 = max(dot(N, L2), 0.0);
    float d3 = max(dot(N, L3), 0.0);

    vec3 H1 = normalize(L1 + V);
    float spec_pow = mix(56.0, 8.0, rough);
    float spec_amp = mix(0.45, 0.06, rough);
    float s1 = pow(max(dot(N, H1), 0.0), spec_pow) * spec_amp;

    float hemi = clamp(N.z * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient = mix(vec3(0.11, 0.14, 0.20), vec3(0.25, 0.29, 0.37), hemi);

    vec3 lit = base_col * (
        ambient
        + vec3(0.96, 0.93, 0.88) * d1 * 0.84
        + vec3(0.58, 0.72, 0.98) * d2 * 0.30
        + vec3(0.86, 0.76, 0.70) * d3 * 0.20
    ) + vec3(1.0, 0.97, 0.92) * s1;

    float fres = pow(1.0 - max(dot(N, V), 0.0), 2.7);
    lit += rim_tint * fres * rim_k;

    // Filmic tone-mapping matching court shader
    lit = lit / (lit + vec3(0.85));
    lit = pow(clamp(lit, 0.0, 1.0), vec3(0.92));
    f_color = vec4(lit, 1.0);
}
"""


class GPUSkinnedAthleteDrawer:
    """ModernGL GPU drawer for Xbot.glb rigged athlete meshes (4-bone LBS in vertex shader)."""

    def __init__(self, ctx: moderngl.Context, glb_path: Path = DEFAULT_GLB_PATH) -> None:
        self.ctx = ctx
        self.model = RiggedGLBModel(glb_path)
        self.prog = ctx.program(vertex_shader=SKIN_VERT_SHADER, fragment_shader=SKIN_FRAG_SHADER)

        # Interleave static rest attributes: pos3, norm3, joints4, weights4, part1 = 15 floats/vert
        n = self.model.positions.shape[0]
        vdata = np.empty((n, 15), dtype=np.float32)
        vdata[:, 0:3] = self.model.positions
        vdata[:, 3:6] = self.model.normals
        vdata[:, 6:10] = self.model.joint_ids
        vdata[:, 10:14] = self.model.weights
        vdata[:, 14] = self.model.part_ids

        self.vbo = ctx.buffer(vdata.tobytes())
        self.ibo = ctx.buffer(self.model.indices.tobytes())
        self.vao = ctx.vertex_array(
            self.prog,
            [(self.vbo, "3f 3f 4f 4f 1f", "in_pos", "in_norm", "in_joints", "in_weights", "in_part")],
            index_buffer=self.ibo,
        )
        # Scale Xbot (height ~1.77m) to natural athletic basketball height ~1.86m
        self.height_scale = 1.86 / max(1.0, self.model.rest_height)

    def build_model_matrix(self, px: float, py: float, jump_z: float, facing_yaw: float) -> np.ndarray:
        """Map Xbot local (Y-up, +Z forward, +X left) -> FIBA court world (Z-up, facing_yaw)."""
        s = self.height_scale
        fwd = np.array([math.cos(facing_yaw), math.sin(facing_yaw), 0.0], dtype=np.float32)
        left = np.array([-math.sin(facing_yaw), math.cos(facing_yaw), 0.0], dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        m = np.eye(4, dtype=np.float32)
        m[:3, 0] = left * s     # local +X -> world left
        m[:3, 1] = up * s       # local +Y -> world +Z (up)
        m[:3, 2] = fwd * s      # local +Z -> world facing direction
        m[:3, 3] = [px, py, jump_z - self.model.rest_y_min * s]
        return m

    def draw_player(
        self,
        mvp: np.ndarray,
        eye: np.ndarray,
        px: float,
        py: float,
        jump_z: float,
        facing_yaw: float,
        skin_mats: np.ndarray,
        is_hero: bool,
        is_teammate: bool,
        jersey_rgb: tuple[float, float, float],
        shorts_rgb: tuple[float, float, float],
        accent_rgb: tuple[float, float, float],
        has_num_29: bool = False,
    ) -> np.ndarray:
        """Render one GPU-skinned athletic humanoid and return its 4x4 world model matrix."""
        model_m = self.build_model_matrix(px, py, jump_z, facing_yaw)
        self.prog["u_mvp"].write(mvp.T.tobytes())
        self.prog["u_model"].write(model_m.T.tobytes())
        self.prog["u_eye"].value = (float(eye[0]), float(eye[1]), float(eye[2]))
        # Transpose each 4x4 bone matrix from row-major numpy -> column-major OpenGL
        bones_gl = np.transpose(skin_mats, (0, 2, 1)).astype(np.float32, copy=False)
        self.prog["u_bones"].write(bones_gl.tobytes())

        self.prog["u_is_hero"].value = 1 if is_hero else 0
        self.prog["u_is_teammate"].value = 1 if is_teammate else 0
        self.prog["u_jersey_col"].value = jersey_rgb
        self.prog["u_shorts_col"].value = shorts_rgb
        self.prog["u_accent_col"].value = accent_rgb
        self.prog["u_has_num_29"].value = 1 if has_num_29 else 0

        self.vao.render(moderngl.TRIANGLES)
        return model_m

    def release(self) -> None:
        for obj in (self.vao, self.vbo, self.ibo, self.prog):
            try:
                obj.release()
            except Exception:
                pass
