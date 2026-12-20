"""First-frame court geometry calibration, oblique homography, and interactive OpenCV tool."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from .schema import CourtCalibration

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional for pure-numpy callers
    cv2 = None  # type: ignore

PathLike = Union[str, Path]

# Standard FIBA half-court dimensions in meters:
# x in [0.0, 15.0] (left sideline -> right sideline)
# y in [0.0, 14.0] (baseline under basket -> half-court line)
FIBA_COURT_WIDTH_M: float = 15.0
FIBA_COURT_LENGTH_M: float = 14.0
FIBA_COURT_SIZE_M: tuple[float, float] = (FIBA_COURT_WIDTH_M, FIBA_COURT_LENGTH_M)
FIBA_RIM_M: tuple[float, float] = (7.5, 1.575)
FIBA_RIM_NORM: list[float] = [
    FIBA_RIM_M[0] / FIBA_COURT_WIDTH_M,
    FIBA_RIM_M[1] / FIBA_COURT_LENGTH_M,
]  # [0.5, 0.1125]
FIBA_THREE_POINT_RADIUS_M: float = 6.75

# Exact 3-point arc junction with corner straight lines (0.90m from sidelines -> dx = 6.60m)
_CORNER_3PT_Y_M: float = round(
    FIBA_RIM_M[1] + math.sqrt(FIBA_THREE_POINT_RADIUS_M ** 2 - 6.60 ** 2), 3
)  # 2.990m
_WING_OFFSET_M: float = round(FIBA_THREE_POINT_RADIUS_M * math.sqrt(0.5), 3)  # 4.773m

# 16 named FIBA half-court landmarks in meters [x_m, y_m] covering center & oblique views
FIBA_LANDMARKS_M: dict[str, list[float]] = {
    "baseline_left": [0.0, 0.0],
    "baseline_right": [15.0, 0.0],
    "paint_baseline_left": [5.05, 0.0],
    "paint_baseline_right": [9.95, 0.0],
    "ft_elbow_left": [5.05, 5.8],
    "ft_elbow_right": [9.95, 5.8],
    "ft_center": [7.5, 5.8],
    "rim_ground": [7.5, 1.575],
    "three_pt_left_corner": [0.90, _CORNER_3PT_Y_M],
    "three_pt_right_corner": [14.10, _CORNER_3PT_Y_M],
    "three_pt_left_wing": [round(7.5 - _WING_OFFSET_M, 3), round(1.575 + _WING_OFFSET_M, 3)],
    "three_pt_right_wing": [round(7.5 + _WING_OFFSET_M, 3), round(1.575 + _WING_OFFSET_M, 3)],
    "three_pt_top": [7.5, round(1.575 + FIBA_THREE_POINT_RADIUS_M, 3)],
    "halfcourt_left": [0.0, 14.0],
    "halfcourt_center": [7.5, 14.0],
    "halfcourt_right": [15.0, 14.0],
}

FIBA_LANDMARK_LABELS: dict[str, str] = {
    "baseline_left": "底线左角 (Baseline Left)",
    "baseline_right": "底线右角 (Baseline Right)",
    "paint_baseline_left": "三秒区底线左角 (Paint Baseline Left)",
    "paint_baseline_right": "三秒区底线右角 (Paint Baseline Right)",
    "ft_elbow_left": "罚球线左肘 (FT Elbow Left)",
    "ft_elbow_right": "罚球线右肘 (FT Elbow Right)",
    "ft_center": "罚球线中点 (FT Center)",
    "rim_ground": "篮筐地面投影 (Rim Ground)",
    "three_pt_left_corner": "左底角三分拐点 (3PT Left Corner)",
    "three_pt_right_corner": "右底角三分拐点 (3PT Right Corner)",
    "three_pt_left_wing": "左翼45°三分线 (3PT Left Wing)",
    "three_pt_right_wing": "右翼45°三分线 (3PT Right Wing)",
    "three_pt_top": "弧顶三分线 (3PT Top)",
    "halfcourt_left": "中线左侧边线 (Halfcourt Left)",
    "halfcourt_center": "中圈中心 (Halfcourt Center)",
    "halfcourt_right": "中线右侧边线 (Halfcourt Right)",
}

# Short ASCII codes used inside OpenCV overlays (where CJK font rendering isn't built in)
FIBA_LANDMARK_SHORT_CODES: dict[str, str] = {
    "baseline_left": "BL",
    "baseline_right": "BR",
    "paint_baseline_left": "PBL",
    "paint_baseline_right": "PBR",
    "ft_elbow_left": "FTL",
    "ft_elbow_right": "FTR",
    "ft_center": "FTC",
    "rim_ground": "RIM",
    "three_pt_left_corner": "3LC",
    "three_pt_right_corner": "3RC",
    "three_pt_left_wing": "3LW",
    "three_pt_right_wing": "3RW",
    "three_pt_top": "3TP",
    "halfcourt_left": "HCL",
    "halfcourt_center": "HCC",
    "halfcourt_right": "HCR",
}

# Backward-compatible ordered 6-point preset for legacy callers
FIBA_INTERACTIVE_PRESET: list[tuple[str, str, list[float]]] = [
    ("baseline_left", "1. Baseline Left Corner (0.0m, 0.0m)", list(FIBA_LANDMARKS_M["baseline_left"])),
    ("baseline_right", "2. Baseline Right Corner (15.0m, 0.0m)", list(FIBA_LANDMARKS_M["baseline_right"])),
    ("ft_elbow_right", "3. Free-Throw Right Elbow (9.95m, 5.8m)", list(FIBA_LANDMARKS_M["ft_elbow_right"])),
    ("ft_elbow_left", "4. Free-Throw Left Elbow (5.05m, 5.8m)", list(FIBA_LANDMARKS_M["ft_elbow_left"])),
    ("paint_baseline_left", "5. Paint Baseline Left (5.05m, 0.0m)", list(FIBA_LANDMARKS_M["paint_baseline_left"])),
    ("paint_baseline_right", "6. Paint Baseline Right (9.95m, 0.0m)", list(FIBA_LANDMARKS_M["paint_baseline_right"])),
]


def get_landmark_catalog(
    court_size_m: tuple[float, float] = FIBA_COURT_SIZE_M,
) -> list[dict[str, Any]]:
    """Return full FIBA half-court landmark catalog for API and mobile free-point calibration."""
    w_m = float(court_size_m[0])
    l_m = float(court_size_m[1])
    catalog: list[dict[str, Any]] = []
    for lm_id, coords in FIBA_LANDMARKS_M.items():
        x_m, y_m = float(coords[0]), float(coords[1])
        catalog.append(
            {
                "id": lm_id,
                "label": FIBA_LANDMARK_LABELS.get(lm_id, lm_id),
                "x_m": x_m,
                "y_m": y_m,
                "x_norm": round(x_m / w_m, 6),
                "y_norm": round(y_m / l_m, 6),
            }
        )
    return catalog


def _dlt_homography_numpy(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute a 3x3 homography mapping src -> dst via normalized DLT (pure NumPy)."""
    if src.shape[0] < 4 or src.shape != dst.shape or src.shape[1] != 2:
        raise ValueError("At least 4 matching 2D point pairs are required.")

    def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(pts, axis=0)
        shifted = pts - mean
        dist = np.mean(np.sqrt(np.sum(shifted ** 2, axis=1)))
        scale = np.sqrt(2.0) / dist if dist > 1e-9 else 1.0
        T = np.array(
            [
                [scale, 0.0, -scale * mean[0]],
                [0.0, scale, -scale * mean[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        norm_pts = (T @ pts_h.T).T[:, :2]
        return norm_pts, T

    src_n, T_src = _normalize(src)
    dst_n, T_dst = _normalize(dst)

    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_n @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def compute_homography(
    court_points_px: Sequence[Sequence[float]],
    court_points_m: Sequence[Sequence[float]],
    use_ransac: bool = False,
) -> list[list[float]]:
    """Compute 3x3 homography matrix mapping image pixel (x, y) -> court meters (x_m, y_m)."""
    src = np.asarray(court_points_px, dtype=np.float64)
    dst = np.asarray(court_points_m, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != 2 or dst.shape[1] != 2:
        raise ValueError("court_points_px and court_points_m must have shape (N, 2).")
    if src.shape[0] != dst.shape[0] or src.shape[0] < 4:
        raise ValueError(
            f"Need at least 4 corresponding points, got {src.shape[0]} and {dst.shape[0]}."
        )

    H: Optional[np.ndarray] = None
    if cv2 is not None:
        method = cv2.RANSAC if (use_ransac and src.shape[0] >= 5) else 0
        H, _ = cv2.findHomography(src, dst, method)

    if H is None:
        H = _dlt_homography_numpy(src, dst)

    if abs(float(H[2, 2])) > 1e-12:
        H = H / H[2, 2]

    return [[float(val) for val in row] for row in H.tolist()]


def project_point_meters(
    H: Sequence[Sequence[float]],
    x_px: float,
    y_px: float,
) -> tuple[float, float]:
    """Project an image pixel coordinate (x_px, y_px) to FIBA court meters (x_m, y_m)."""
    mat = np.asarray(H, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"Homography must be 3x3, got {mat.shape}.")
    vec = mat @ np.array([float(x_px), float(y_px), 1.0], dtype=np.float64)
    w = float(vec[2])
    if abs(w) < 1e-9:
        w = 1e-9 if w >= 0.0 else -1e-9
    return (float(vec[0] / w), float(vec[1] / w))


def project_point(
    H: Sequence[Sequence[float]],
    x_px: float,
    y_px: float,
    court_size_m: tuple[float, float] = FIBA_COURT_SIZE_M,
    clamp: bool = False,
) -> tuple[float, float]:
    """Project image pixel (x_px, y_px) to normalized court coordinates (x_norm, y_norm)."""
    x_m, y_m = project_point_meters(H, x_px, y_px)
    width_m = float(court_size_m[0])
    length_m = float(court_size_m[1])
    x_norm = x_m / width_m
    y_norm = y_m / length_m
    if clamp:
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
    return (float(x_norm), float(y_norm))


def court_to_pixel(
    H: Sequence[Sequence[float]],
    x_m: float,
    y_m: float,
) -> tuple[float, float]:
    """Project court meter coordinates (x_m, y_m) back into image pixels via H^-1."""
    mat = np.asarray(H, dtype=np.float64)
    H_inv = np.linalg.inv(mat)
    vec = H_inv @ np.array([float(x_m), float(y_m), 1.0], dtype=np.float64)
    w = float(vec[2])
    if abs(w) < 1e-9:
        w = 1e-9 if w >= 0.0 else -1e-9
    return (float(vec[0] / w), float(vec[1] / w))


def compute_reprojection_error_m(
    H: Sequence[Sequence[float]],
    court_points_px: Sequence[Sequence[float]],
    court_points_m: Sequence[Sequence[float]],
) -> float:
    """Compute RMSE reprojection error in court meters across calibration point pairs."""
    if len(court_points_px) == 0 or len(court_points_px) != len(court_points_m):
        return 0.0
    sq_errors: list[float] = []
    for (px, py), (xm, ym) in zip(court_points_px, court_points_m):
        pred_x, pred_y = project_point_meters(H, float(px), float(py))
        dx = pred_x - float(xm)
        dy = pred_y - float(ym)
        sq_errors.append(dx * dx + dy * dy)
    return float(math.sqrt(sum(sq_errors) / len(sq_errors)))


def estimate_camera_view_angle(
    H: Sequence[Sequence[float]],
    image_width: int,
    image_height: int,
    court_size_m: tuple[float, float] = FIBA_COURT_SIZE_M,
) -> str:
    """Classify fixed half-court camera viewpoint as 'left', 'center', or 'right'.

    Projects the image's bottom-center and mid-center rays onto the ground plane:
    because the bottom of the image is closest to the camera, the ground-plane ray
    from mid-center -> bottom-center points laterally toward the camera's side of the court.
    """
    w = float(image_width)
    h = float(image_height)
    court_w = float(court_size_m[0])
    center_x = court_w * 0.5

    x_bot, y_bot = project_point_meters(H, 0.5 * w, 0.92 * h)
    x_mid, y_mid = project_point_meters(H, 0.5 * w, 0.60 * h)

    lateral_offset_norm = (x_bot - center_x) / max(court_w, 1e-6)
    ray_dx = x_bot - x_mid
    ray_dy = y_bot - y_mid
    ray_angle_deg = math.degrees(math.atan2(ray_dx, max(abs(ray_dy), 1e-3)))

    if ray_angle_deg <= -14.0 or lateral_offset_norm <= -0.14:
        return "left"
    if ray_angle_deg >= 14.0 or lateral_offset_norm >= 0.14:
        return "right"
    return "center"


def compute_court_polygon_px(
    H: Sequence[Sequence[float]],
    image_width: int,
    image_height: int,
    court_size_m: tuple[float, float] = FIBA_COURT_SIZE_M,
    margin_m: float = 0.5,
) -> list[list[float]]:
    """Derive a clean court boundary polygon in pixel space using H^-1.

    Handles both center and steep oblique cameras cleanly: if all 4 corners lie in front
    of the camera plane, returns the 4-corner quad; if any corner approaches or crosses
    the camera plane (w <= 0), samples the perimeter edges keeping only valid in-front points.
    """
    mat = np.asarray(H, dtype=np.float64)
    H_inv = np.linalg.inv(mat)
    # Normalize sign of H_inv so the court center projects with positive w
    center_vec = H_inv @ np.array(
        [0.5 * float(court_size_m[0]), 0.5 * float(court_size_m[1]), 1.0], dtype=np.float64
    )
    if float(center_vec[2]) < 0.0:
        H_inv = -H_inv

    w_m, l_m = float(court_size_m[0]), float(court_size_m[1])
    corners_m = [
        (-margin_m, -margin_m),
        (w_m + margin_m, -margin_m),
        (w_m + margin_m, l_m + margin_m),
        (-margin_m, l_m + margin_m),
    ]

    def _proj(cx: float, cy: float) -> tuple[float, float, float]:
        vec = H_inv @ np.array([cx, cy, 1.0], dtype=np.float64)
        ww = float(vec[2])
        if abs(ww) < 1e-9:
            return (0.0, 0.0, ww)
        return (float(vec[0] / ww), float(vec[1] / ww), ww)

    def _clamp_pt(px: float, py: float) -> list[float]:
        px_c = max(-0.35 * image_width, min(1.35 * image_width, px))
        py_c = max(-0.35 * image_height, min(1.35 * image_height, py))
        return [float(px_c), float(py_c)]

    raw_corners = [_proj(cx, cy) for cx, cy in corners_m]
    if all(ww > 1e-3 for _, _, ww in raw_corners):
        return [_clamp_pt(px, py) for px, py, _ in raw_corners]

    # Steep oblique fallback: sample perimeter edges and keep in-front vertices
    poly: list[list[float]] = []
    steps = 12
    for i in range(4):
        x0, y0 = corners_m[i]
        x1, y1 = corners_m[(i + 1) % 4]
        for s in range(steps):
            t = s / float(steps)
            px, py, ww = _proj(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
            if ww > 1e-3:
                poly.append(_clamp_pt(px, py))

    if len(poly) >= 3:
        return poly
    return [
        [0.0, 0.0],
        [float(image_width), 0.0],
        [float(image_width), float(image_height)],
        [0.0, float(image_height)],
    ]


def build_calibration_from_landmarks(
    image_width: int,
    image_height: int,
    landmark_points_px: Mapping[str, Sequence[float]],
    rim_bbox: Sequence[float],
    backboard_bbox: Sequence[float],
    court_size_m: tuple[float, float] = FIBA_COURT_SIZE_M,
) -> tuple[CourtCalibration, float]:
    """Build CourtCalibration from any >=4 named FIBA landmarks (supports oblique angles).

    Args:
        image_width: Frame width in pixels.
        image_height: Frame height in pixels.
        landmark_points_px: Mapping of landmark_id (from FIBA_LANDMARKS_M) -> [x_px, y_px].
        rim_bbox: Static rim box [x1, y1, x2, y2] in pixels.
        backboard_bbox: Static backboard box [x1, y1, x2, y2] in pixels.
        court_size_m: Half-court dimensions in meters (default FIBA 15.0 x 14.0).

    Returns:
        Tuple of (CourtCalibration, reprojection_error_m).
    """
    if len(landmark_points_px) < 4:
        raise ValueError(
            f"At least 4 visible landmarks are required for calibration, got {len(landmark_points_px)}."
        )

    pts_px: list[list[float]] = []
    pts_m: list[list[float]] = []
    unknown: list[str] = []
    for lm_id, pt in landmark_points_px.items():
        if lm_id not in FIBA_LANDMARKS_M:
            unknown.append(str(lm_id))
            continue
        if len(pt) != 2:
            raise ValueError(f"Landmark '{lm_id}' must be a 2-element [x_px, y_px] sequence.")
        pts_px.append([float(pt[0]), float(pt[1])])
        pts_m.append([float(FIBA_LANDMARKS_M[lm_id][0]), float(FIBA_LANDMARKS_M[lm_id][1])])

    if unknown:
        raise ValueError(
            f"Unknown landmark ID(s): {unknown}. Valid IDs: {sorted(FIBA_LANDMARKS_M.keys())}"
        )
    if len(pts_px) < 4:
        raise ValueError(f"Need at least 4 valid landmarks, got {len(pts_px)}.")

    homography = compute_homography(pts_px, pts_m)
    reproj_err_m = compute_reprojection_error_m(homography, pts_px, pts_m)
    camera_angle = estimate_camera_view_angle(
        homography, int(image_width), int(image_height), court_size_m=court_size_m
    )
    court_polygon_px = compute_court_polygon_px(
        homography, int(image_width), int(image_height), court_size_m=court_size_m
    )

    rim_norm = [
        float(FIBA_RIM_M[0]) / float(court_size_m[0]),
        float(FIBA_RIM_M[1]) / float(court_size_m[1]),
    ]
    calib = CourtCalibration(
        image_width=int(image_width),
        image_height=int(image_height),
        court_points_px=pts_px,
        court_points_m=pts_m,
        homography=homography,
        rim_bbox=[float(v) for v in rim_bbox],
        backboard_bbox=[float(v) for v in backboard_bbox],
        rim_court_xy=rim_norm,
        court_polygon_px=court_polygon_px,
        camera_angle=camera_angle,
    )
    return calib, float(reproj_err_m)


def default_calibration(width: int = 1280, height: int = 720) -> CourtCalibration:
    """Create a realistic fallback FIBA half-court calibration for a centered fixed camera."""
    w = float(width)
    h = float(height)

    court_points_px = [
        [0.20 * w, 0.36 * h],  # baseline_left (0, 0)
        [0.80 * w, 0.36 * h],  # baseline_right (15, 0)
        [0.95 * w, 0.94 * h],  # halfcourt_right (15, 14)
        [0.05 * w, 0.94 * h],  # halfcourt_left (0, 14)
    ]
    court_points_m = [
        list(FIBA_LANDMARKS_M["baseline_left"]),
        list(FIBA_LANDMARKS_M["baseline_right"]),
        list(FIBA_LANDMARKS_M["halfcourt_right"]),
        list(FIBA_LANDMARKS_M["halfcourt_left"]),
    ]
    homography = compute_homography(court_points_px, court_points_m)
    court_polygon_px = [list(pt) for pt in court_points_px]

    rim_bbox = [0.475 * w, 0.215 * h, 0.525 * w, 0.248 * h]
    backboard_bbox = [0.425 * w, 0.135 * h, 0.575 * w, 0.245 * h]
    camera_angle = estimate_camera_view_angle(homography, int(width), int(height))

    return CourtCalibration(
        image_width=int(width),
        image_height=int(height),
        court_points_px=court_points_px,
        court_points_m=court_points_m,
        homography=homography,
        rim_bbox=rim_bbox,
        backboard_bbox=backboard_bbox,
        rim_court_xy=list(FIBA_RIM_NORM),
        court_polygon_px=court_polygon_px,
        camera_angle=camera_angle,
    )


def save_calibration(calib: CourtCalibration, path: PathLike) -> Path:
    """Serialize CourtCalibration to UTF-8 JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(calib.to_dict(), fh, ensure_ascii=False, indent=2)
    return out_path


def load_calibration(path: PathLike) -> CourtCalibration:
    """Load CourtCalibration from a JSON file."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return CourtCalibration.from_dict(data)


def _normalize_box(p1: tuple[int, int], p2: tuple[int, int]) -> list[float]:
    x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
    x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])
    return [float(x1), float(y1), float(x2), float(y2)]


def _draw_mini_court_panel(
    panel_w: int,
    panel_h: int,
    landmark_ids: Sequence[str],
    active_landmark_id: str,
    assigned_landmarks: Mapping[str, list[float]],
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Render a clickable 2D FIBA half-court landmark picker panel for OpenCV calibration."""
    panel = np.full((panel_h, panel_w, 3), (26, 28, 34), dtype=np.uint8)
    pad_x = 34
    pad_top = 84
    pad_bot = 68
    avail_w = max(80, panel_w - 2 * pad_x)
    avail_h = max(80, panel_h - pad_top - pad_bot)
    scale = min(avail_w / FIBA_COURT_WIDTH_M, avail_h / FIBA_COURT_LENGTH_M)
    cw = int(round(FIBA_COURT_WIDTH_M * scale))
    ch = int(round(FIBA_COURT_LENGTH_M * scale))
    ox = (panel_w - cw) // 2
    oy = pad_top + (avail_h - ch) // 2

    def _to_panel(xm: float, ym: float) -> tuple[int, int]:
        return (int(round(ox + xm * scale)), int(round(oy + ym * scale)))

    # Court floor and outer boundary
    cv2.rectangle(panel, (ox, oy), (ox + cw, oy + ch), (42, 54, 68), -1)
    cv2.rectangle(panel, (ox, oy), (ox + cw, oy + ch), (210, 220, 230), 2)

    # Paint box & free-throw circle
    p_tl = _to_panel(5.05, 0.0)
    p_br = _to_panel(9.95, 5.8)
    cv2.rectangle(panel, p_tl, p_br, (54, 72, 92), -1)
    cv2.rectangle(panel, p_tl, p_br, (210, 220, 230), 2)
    ft_c = _to_panel(7.5, 5.8)
    cv2.circle(panel, ft_c, int(round(1.8 * scale)), (200, 210, 220), 1, cv2.LINE_AA)

    # 3-point arc & corner straight segments
    cv2.line(
        panel,
        _to_panel(0.90, 0.0),
        _to_panel(0.90, _CORNER_3PT_Y_M),
        (210, 220, 230),
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        panel,
        _to_panel(14.10, 0.0),
        _to_panel(14.10, _CORNER_3PT_Y_M),
        (210, 220, 230),
        2,
        cv2.LINE_AA,
    )
    arc_pts = []
    for deg in range(12, 169, 4):
        rad = math.radians(deg)
        ax = FIBA_RIM_M[0] + FIBA_THREE_POINT_RADIUS_M * math.cos(rad)
        ay = FIBA_RIM_M[1] + FIBA_THREE_POINT_RADIUS_M * math.sin(rad)
        if 0.90 <= ax <= 14.10 and ay >= _CORNER_3PT_Y_M - 0.05:
            arc_pts.append(_to_panel(ax, ay))
    if len(arc_pts) >= 2:
        cv2.polylines(
            panel,
            [np.asarray(arc_pts, dtype=np.int32).reshape((-1, 1, 2))],
            False,
            (210, 220, 230),
            2,
            cv2.LINE_AA,
        )

    # Backboard & rim marker
    cv2.line(panel, _to_panel(6.6, 1.2), _to_panel(8.4, 1.2), (240, 240, 245), 3)
    cv2.circle(panel, _to_panel(*FIBA_RIM_M), max(4, int(round(0.25 * scale))), (0, 140, 255), 2)

    # Header inside right panel
    cv2.putText(
        panel,
        "2D Court Guide (Click Landmark)",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 245, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "Green=Done  Cyan=Active  Gray=Unset",
        (14, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (165, 190, 220),
        1,
        cv2.LINE_AA,
    )

    # Landmark dots
    centers: dict[str, tuple[int, int]] = {}
    for lm_id in landmark_ids:
        xm, ym = FIBA_LANDMARKS_M[lm_id]
        pt = _to_panel(xm, ym)
        centers[lm_id] = pt
        is_active = lm_id == active_landmark_id
        is_done = lm_id in assigned_landmarks
        if is_active:
            color = (0, 255, 255)
            radius = 9
        elif is_done:
            color = (70, 220, 110)
            radius = 7
        else:
            color = (150, 160, 175)
            radius = 6
        cv2.circle(panel, pt, radius, color, -1, cv2.LINE_AA)
        cv2.circle(panel, pt, radius + 2, (15, 18, 22), 1, cv2.LINE_AA)
        code = FIBA_LANDMARK_SHORT_CODES.get(lm_id, lm_id[:3].upper())
        cv2.putText(
            panel,
            code,
            (pt[0] + 8, pt[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255) if (is_active or is_done) else (195, 205, 215),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        panel,
        f"Selected: {active_landmark_id}",
        (14, panel_h - 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "Tab=Next  u=Undo  r=Reset  ENTER=Next",
        (14, panel_h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (180, 200, 220),
        1,
        cv2.LINE_AA,
    )
    return panel, centers


def interactive_calibrate(
    video_path: PathLike,
    output_json_path: PathLike,
    landmarks: Optional[Sequence[tuple[str, str, list[float]]]] = None,
) -> CourtCalibration:
    """Open frame 0 side-by-side with a 2D court guide to freely pick >=4 landmarks + hoop boxes.

    Supports centered AND left/right oblique cameras where far baseline corners may be
    cropped out of frame. Controls:
      - Stage 1 (Court Points): Click any landmark on the right 2D court panel (or press Tab)
        to activate it, then click its pixel location on the left video frame. Repeat for any
        >=4 visible landmarks. Press 'u' to undo, 'r' to reset, Enter/Space to advance.
      - Stage 2 (Rim Box): Click and drag around the orange rim on the video frame; Enter/Space.
      - Stage 3 (Backboard Box): Click and drag around the backboard; Enter/Space to save.
      - Press 'q' or Esc at any time to cancel.
    """
    if cv2 is None:
        raise RuntimeError("opencv-python (cv2) is required for interactive calibration.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Unable to read frame 0 from video: {video_path}")

    img_h, img_w = frame.shape[:2]
    if landmarks is not None:
        landmark_ids = [item[0] for item in landmarks if item[0] in FIBA_LANDMARKS_M]
    else:
        landmark_ids = list(FIBA_LANDMARKS_M.keys())
    if len(landmark_ids) < 4:
        raise ValueError("Interactive calibration requires at least 4 valid FIBA landmark IDs.")

    panel_w = max(360, int(round(img_h * 0.56)))
    window_name = "BasketballVideoMaker - Oblique Court Calibration"
    stage = 0  # 0=free court points, 1=rim bbox, 2=backboard bbox
    assigned: dict[str, list[float]] = {}
    history: list[str] = []
    active_idx = 0
    mini_centers: dict[str, tuple[int, int]] = {}

    rim_bbox: Optional[list[float]] = None
    backboard_bbox: Optional[list[float]] = None
    drag_start: Optional[tuple[int, int]] = None
    drag_current: Optional[tuple[int, int]] = None
    dragging = False

    def _advance_to_next_unassigned() -> None:
        nonlocal active_idx
        n = len(landmark_ids)
        for offset in range(1, n + 1):
            cand = (active_idx + offset) % n
            if landmark_ids[cand] not in assigned:
                active_idx = cand
                return

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal active_idx, drag_start, drag_current, dragging, rim_bbox, backboard_bbox
        if stage == 0:
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            if x >= img_w:
                # User clicked inside right 2D court guide -> select nearest landmark
                rx = x - img_w
                best_id: Optional[str] = None
                best_dist = 24.0
                for lm_id, (cx, cy) in mini_centers.items():
                    d = math.hypot(rx - cx, y - cy)
                    if d < best_dist:
                        best_dist = d
                        best_id = lm_id
                if best_id is not None:
                    active_idx = landmark_ids.index(best_id)
            else:
                # User clicked on video frame -> assign active landmark
                lm_id = landmark_ids[active_idx]
                assigned[lm_id] = [float(x), float(y)]
                if lm_id in history:
                    history.remove(lm_id)
                history.append(lm_id)
                _advance_to_next_unassigned()
        else:
            vx = max(0, min(img_w - 1, x))
            vy = max(0, min(img_h - 1, y))
            if event == cv2.EVENT_LBUTTONDOWN and x < img_w:
                drag_start = (vx, vy)
                drag_current = (vx, vy)
                dragging = True
            elif event == cv2.EVENT_MOUSEMOVE and dragging:
                drag_current = (vx, vy)
            elif event == cv2.EVENT_LBUTTONUP and dragging:
                dragging = False
                drag_current = (vx, vy)
                if drag_start is not None:
                    box = _normalize_box(drag_start, drag_current)
                    if (box[2] - box[0]) >= 4.0 and (box[3] - box[1]) >= 4.0:
                        if stage == 1:
                            rim_bbox = box
                        elif stage == 2:
                            backboard_bbox = box
                drag_start = None
                drag_current = None

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(img_w + panel_w, 1600), min(img_h, 820))
    cv2.setMouseCallback(window_name, _on_mouse)

    try:
        while True:
            left_canvas = frame.copy()
            active_id = landmark_ids[active_idx]

            # Draw assigned landmarks on frame
            for lm_id, pt in assigned.items():
                cx, cy = int(round(pt[0])), int(round(pt[1]))
                is_act = lm_id == active_id
                col = (0, 255, 255) if is_act else (70, 235, 110)
                cv2.circle(left_canvas, (cx, cy), 6, col, -1, cv2.LINE_AA)
                cv2.circle(left_canvas, (cx, cy), 8, (0, 0, 0), 2, cv2.LINE_AA)
                code = FIBA_LANDMARK_SHORT_CODES.get(lm_id, lm_id[:3].upper())
                cv2.putText(
                    left_canvas,
                    code,
                    (cx + 10, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    col,
                    2,
                    cv2.LINE_AA,
                )

            # Live homography preview metric when >=4 points exist
            live_status = ""
            if len(assigned) >= 4:
                try:
                    pts_px_tmp = [assigned[k] for k in assigned]
                    pts_m_tmp = [FIBA_LANDMARKS_M[k] for k in assigned]
                    H_tmp = compute_homography(pts_px_tmp, pts_m_tmp)
                    err_tmp = compute_reprojection_error_m(H_tmp, pts_px_tmp, pts_m_tmp)
                    ang_tmp = estimate_camera_view_angle(H_tmp, img_w, img_h)
                    live_status = f" | View={ang_tmp} Err={err_tmp:.2f}m"
                except Exception:
                    live_status = ""

            if rim_bbox is not None:
                x1, y1, x2, y2 = [int(round(v)) for v in rim_bbox]
                cv2.rectangle(left_canvas, (x1, y1), (x2, y2), (0, 140, 255), 2)
                cv2.putText(
                    left_canvas,
                    "RIM",
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 140, 255),
                    2,
                    cv2.LINE_AA,
                )

            if backboard_bbox is not None:
                x1, y1, x2, y2 = [int(round(v)) for v in backboard_bbox]
                cv2.rectangle(left_canvas, (x1, y1), (x2, y2), (255, 200, 0), 2)
                cv2.putText(
                    left_canvas,
                    "BACKBOARD",
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 200, 0),
                    2,
                    cv2.LINE_AA,
                )

            if dragging and drag_start is not None and drag_current is not None:
                color = (0, 140, 255) if stage == 1 else (255, 200, 0)
                cv2.rectangle(left_canvas, drag_start, drag_current, color, 2)

            # Top banner on video canvas
            cv2.rectangle(left_canvas, (0, 0), (img_w, 64), (20, 20, 24), -1)
            if stage == 0:
                code = FIBA_LANDMARK_SHORT_CODES.get(active_id, active_id)
                prompt = f"Click [{code}] {active_id} on video (or pick any point on right)"
                sub = (
                    f"Marked: {len(assigned)} (min 4){live_status} | "
                    "Tab=Next  u=Undo  r=Reset  ENTER=Rim"
                )
            elif stage == 1:
                prompt = "Drag a tight box around the ORANGE RIM."
                sub = "ENTER/SPACE=Confirm Rim  r=Clear  q=Cancel"
            else:
                prompt = "Drag a box around the BACKBOARD."
                sub = "ENTER/SPACE=Finish & Save  r=Clear  q=Cancel"

            cv2.putText(
                left_canvas,
                prompt,
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                left_canvas,
                sub,
                (14, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (180, 210, 255),
                1,
                cv2.LINE_AA,
            )

            right_panel, mini_centers = _draw_mini_court_panel(
                panel_w, img_h, landmark_ids, active_id, assigned
            )
            combined = np.hstack([left_canvas, right_panel])
            cv2.imshow(window_name, combined)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                raise RuntimeError("Interactive calibration cancelled by user.")
            if key == 9 and stage == 0:  # Tab
                active_idx = (active_idx + 1) % len(landmark_ids)
            elif key == ord("r"):
                if stage == 0:
                    assigned.clear()
                    history.clear()
                    active_idx = 0
                elif stage == 1:
                    rim_bbox = None
                elif stage == 2:
                    backboard_bbox = None
            elif key in (ord("u"), 8) and stage == 0 and history:
                last_id = history.pop()
                assigned.pop(last_id, None)
                active_idx = landmark_ids.index(last_id)
            elif key in (13, 32):  # Enter or Space
                if stage == 0 and len(assigned) >= 4:
                    stage = 1
                elif stage == 1 and rim_bbox is not None:
                    stage = 2
                elif stage == 2 and backboard_bbox is not None:
                    break
    finally:
        cv2.destroyWindow(window_name)

    calib, _ = build_calibration_from_landmarks(
        image_width=img_w,
        image_height=img_h,
        landmark_points_px=assigned,
        rim_bbox=rim_bbox if rim_bbox is not None else [0.0, 0.0, 0.0, 0.0],
        backboard_bbox=backboard_bbox if backboard_bbox is not None else [0.0, 0.0, 0.0, 0.0],
    )
    save_calibration(calib, output_json_path)
    return calib
