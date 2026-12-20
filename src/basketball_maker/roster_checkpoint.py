"""Two-stage post-scan player confirmation, arrangement, and checkpoint persistence.

Allows running full-video GPU detection + tracking + initial Re-ID once (`scan`),
persisting a lightweight checkpoint (`scan_tracks.pkl`, `calib.json`,
`roster_draft.json`, `roster_sheet.png`), letting the user visually confirm,
exclude spectators, merge duplicate tracks, rename, and arrange player order,
and then applying that confirmed roster before running GameSegmenter,
BasketballAnalyticsEngine, and 9:16 rendering (`process`).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector_tracker import RawVideoTracks
from .schema import CourtCalibration, PlayerInfo

PathLike = Union[str, Path]

# Arena Graphite & Hardwood Orange palette (consistent with renderer_9x16.py)
_BG_BASE = (13, 14, 17)
_SURFACE = (20, 22, 27)
_SURFACE_DIM = (17, 19, 23)
_BORDER = (38, 42, 51)
_BORDER_KEEP = (52, 74, 65)
_TEXT_PRIMARY = (246, 247, 249)
_TEXT_SECONDARY = (154, 161, 174)
_TEXT_DIM = (116, 124, 138)
_ACCENT_ORANGE = (234, 88, 12)
_KEEP_GREEN = (52, 211, 153)
_MERGE_AMBER = (251, 191, 36)
_EXCL_GRAY = (110, 118, 132)

_WINDOWS_CJK_FONTS = (
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\arial.ttf",
)


def _natural_id_key(pid: str) -> tuple[int, str]:
    m = re.search(r"(\d+)$", str(pid))
    return (int(m.group(1)), str(pid)) if m else (10**9, str(pid))


def _hex_to_rgb(color_hex: str, default: tuple[int, int, int] = _ACCENT_ORANGE) -> tuple[int, int, int]:
    s = str(color_hex or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            return default
    return default


def _load_cjk_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = _WINDOWS_CJK_FONTS if bold else (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    )
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@dataclass
class CandidatePlayer:
    """Editable post-scan player candidate awaiting user confirmation."""

    id: str
    name: str
    color: str
    avatar_path: Optional[str]
    track_ids: list[int]
    frame_count: int
    duration_sec: float
    included: bool = True
    merge_into: Optional[str] = None
    order: int = 0
    jersey_hex: str = ""
    color_group: str = ""
    color_sort_key: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        merge_val = None if not self.merge_into else str(self.merge_into)
        return {
            "id": str(self.id),
            "name": str(self.name),
            "color": str(self.color),
            "avatar_path": None if self.avatar_path is None else str(self.avatar_path),
            "track_ids": [int(t) for t in self.track_ids],
            "frame_count": int(self.frame_count),
            "duration_sec": float(self.duration_sec),
            "included": bool(self.included),
            "merge_into": merge_val,
            "order": int(self.order),
            "jersey_hex": str(self.jersey_hex),
            "color_group": str(self.color_group),
            "color_sort_key": float(self.color_sort_key),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidatePlayer":
        raw_merge = data.get("merge_into")
        merge_into = None if (raw_merge is None or str(raw_merge).strip() == "") else str(raw_merge).strip()
        raw_avatar = data.get("avatar_path")
        avatar_path = None if (raw_avatar is None or str(raw_avatar).strip() == "") else str(raw_avatar)
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", data["id"])),
            color=str(data.get("color", "#FB923C")),
            avatar_path=avatar_path,
            track_ids=[int(t) for t in data.get("track_ids", [])],
            frame_count=int(data.get("frame_count", 0)),
            duration_sec=float(data.get("duration_sec", 0.0)),
            included=bool(data.get("included", True)),
            merge_into=merge_into,
            order=int(data.get("order", 0)),
            jersey_hex=str(data.get("jersey_hex", "") or ""),
            color_group=str(data.get("color_group", "") or ""),
            color_sort_key=float(data.get("color_sort_key", 0.0) or 0.0),
        )


@dataclass
class RosterDraft:
    """Serialized post-scan player roster draft for confirmation & arrangement."""

    video_path: str
    calibration_path: str
    scoring_rule: str
    fps: float
    duration_sec: float
    candidates: list[CandidatePlayer] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": str(self.video_path),
            "calibration_path": str(self.calibration_path),
            "scoring_rule": str(self.scoring_rule),
            "fps": float(self.fps),
            "duration_sec": float(self.duration_sec),
            "candidates": [c.to_dict() for c in self.candidates],
            "created_at": str(self.created_at),
        }

    def to_json(self, path: PathLike) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RosterDraft":
        return cls(
            video_path=str(d.get("video_path", "")),
            calibration_path=str(d.get("calibration_path", "")),
            scoring_rule=str(d.get("scoring_rule", "2_3_fiba")),
            fps=float(d.get("fps", 30.0)),
            duration_sec=float(d.get("duration_sec", 0.0)),
            candidates=[CandidatePlayer.from_dict(c) for c in d.get("candidates", [])],
            created_at=str(d.get("created_at", "")),
        )

    @classmethod
    def from_json(cls, path: PathLike) -> "RosterDraft":
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)


def _rgb_array_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB (0..255) -> (H in [0,360), S in [0,1], V in [0,1])."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g) & (~mask_r)
    mask_b = nz & (~mask_r) & (~mask_g)

    h[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    h[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    h[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))
    h = np.mod(h, 360.0)

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def classify_jersey_rgb_roi(roi_rgb: np.ndarray) -> tuple[str, str, float]:
    """Classify an RGB torso crop array into (jersey_hex, color_group, color_sort_key)."""
    if roi_rgb is None or roi_rgb.size == 0:
        return ("", "", 9999.0)

    pixels = roi_rgb.reshape(-1, 3)
    h, s, v = _rgb_array_to_hsv(pixels)

    chroma_mask = (s >= 0.22) & (v >= 0.20)
    chroma_ratio = float(np.mean(chroma_mask))

    if chroma_ratio >= 0.35:
        # Use chromatic pixels so jersey numbers/white logos do not wash out hue.
        chrom_px = pixels[chroma_mask]
        med_rgb = np.median(chrom_px, axis=0)
        r_med, g_med, b_med = (int(round(float(x))) for x in med_rgb)
        jersey_hex = f"#{r_med:02X}{g_med:02X}{b_med:02X}"

        h_rad = np.deg2rad(h[chroma_mask])
        mean_angle = math.atan2(float(np.mean(np.sin(h_rad))), float(np.mean(np.cos(h_rad))))
        h_deg = (math.degrees(mean_angle) + 360.0) % 360.0

        if h_deg < 42.0 or h_deg >= 335.0:
            group_name, group_rank = "红橙系", 2
            sub_key = (h_deg + 25.0) % 360.0
        elif h_deg < 168.0:
            group_name, group_rank = "绿黄系", 3
            sub_key = h_deg - 42.0
        elif h_deg < 262.0:
            group_name, group_rank = "蓝色系", 4
            sub_key = h_deg - 168.0
        else:
            group_name, group_rank = "紫粉系", 5
            sub_key = h_deg - 262.0

        return (jersey_hex, group_name, round(group_rank * 1000.0 + float(sub_key), 2))

    # Achromatic jersey: white / light-gray vs black / dark-gray
    med_rgb = np.median(pixels, axis=0)
    r_med, g_med, b_med = (int(round(float(x))) for x in med_rgb)
    jersey_hex = f"#{r_med:02X}{g_med:02X}{b_med:02X}"
    luma = 0.299 * r_med + 0.587 * g_med + 0.114 * b_med

    if luma >= 140.0:
        return (jersey_hex, "浅色/白衣", round(0.0 * 1000.0 + (255.0 - luma), 2))
    return (jersey_hex, "深色/黑灰", round(1.0 * 1000.0 + luma, 2))


def extract_jersey_appearance(avatar_path: Optional[PathLike]) -> tuple[str, str, float]:
    """Extract (jersey_hex, color_group, color_sort_key) from a saved player avatar crop.

    Samples the upper-body torso ROI (y: 22%..55%, x: 25%..75%) so similar-colored
    jerseys cluster together for fast 1-click duplicate track merging.
    """
    if not avatar_path:
        return ("", "", 9999.0)
    path_str = str(avatar_path)
    if not os.path.isfile(path_str):
        return ("", "", 9999.0)
    try:
        with Image.open(path_str) as raw_img:
            rgb = np.asarray(raw_img.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return ("", "", 9999.0)
        y1 = max(0, min(h - 1, int(round(h * 0.22))))
        y2 = max(y1 + 1, min(h, int(round(h * 0.55))))
        x1 = max(0, min(w - 1, int(round(w * 0.25))))
        x2 = max(x1 + 1, min(w, int(round(w * 0.75))))
        return classify_jersey_rgb_roi(rgb[y1:y2, x1:x2])
    except Exception:
        return ("", "", 9999.0)


def build_roster_draft(
    raw_tracks: RawVideoTracks,
    players: list[PlayerInfo],
    track_to_player: dict[int, str],
    video_path: str,
    calibration_path: str,
    scoring_rule: str = "2_3_fiba",
    min_active_frames: int = 5,
) -> RosterDraft:
    """Build an editable RosterDraft from full-video scan tracks and initial Re-ID."""
    tids_by_pid: dict[str, list[int]] = defaultdict(list)
    for tid, pid in track_to_player.items():
        tids_by_pid[str(pid)].append(int(tid))

    eff_fps = (
        float(raw_tracks.sampled_fps)
        if raw_tracks.sampled_fps > 0
        else (float(raw_tracks.fps) if raw_tracks.fps > 0 else 30.0)
    )
    video_dur = float(raw_tracks.duration_sec) if raw_tracks.duration_sec > 0 else 0.0

    img_w = float(raw_tracks.width) if raw_tracks.width > 0 else 1920.0
    img_h = float(raw_tracks.height) if raw_tracks.height > 0 else 1080.0

    candidates: list[CandidatePlayer] = []
    for p in players:
        tids = sorted(tids_by_pid.get(p.id, []))
        unique_frames: set[int] = set()
        cxs: list[float] = []
        cys: list[float] = []
        for tid in tids:
            for obs in raw_tracks.person_tracks.get(tid, []):
                unique_frames.add(int(obs.frame_idx))
                cxs.append(0.5 * (float(obs.bbox[0]) + float(obs.bbox[2])))
                cys.append(0.5 * (float(obs.bbox[1]) + float(obs.bbox[3])))

        frame_count = len(unique_frames)
        dur = round(frame_count / max(eff_fps, 1e-3), 2)
        if video_dur > 0.0:
            dur = min(dur, round(video_dur, 2))
        included = frame_count >= int(min_active_frames)
        # Auto-exclude stationary bench/sideline spectators sitting in one spot >= 30 frames.
        if included and frame_count >= 30 and len(cxs) >= 30:
            dx_span = float(np.percentile(cxs, 95) - np.percentile(cxs, 5)) / img_w
            dy_span = float(np.percentile(cys, 95) - np.percentile(cys, 5)) / img_h
            if dx_span < 0.045 and dy_span < 0.045:
                included = False
        jersey_hex, color_group, color_sort_key = extract_jersey_appearance(p.avatar_path)

        candidates.append(
            CandidatePlayer(
                id=p.id,
                name=p.name,
                color=p.color,
                avatar_path=p.avatar_path,
                track_ids=tids,
                frame_count=frame_count,
                duration_sec=float(dur),
                included=included,
                merge_into=None,
                order=0,
                jersey_hex=jersey_hex,
                color_group=color_group,
                color_sort_key=color_sort_key,
            )
        )

    # Sort active players first by frame_count descending, then natural player id.
    candidates.sort(key=lambda c: (not c.included, -c.frame_count, _natural_id_key(c.id)))
    for idx, cand in enumerate(candidates):
        cand.order = idx

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return RosterDraft(
        video_path=str(video_path),
        calibration_path=str(calibration_path),
        scoring_rule=str(scoring_rule),
        fps=float(raw_tracks.fps),
        duration_sec=float(raw_tracks.duration_sec),
        candidates=candidates,
        created_at=created_at,
    )


def _fit_avatar(avatar_path: Optional[str], box_w: int, box_h: int) -> Optional[Image.Image]:
    if not avatar_path or not os.path.isfile(avatar_path):
        return None
    try:
        with Image.open(avatar_path) as raw_img:
            img = raw_img.convert("RGB")
            iw, ih = img.size
            if iw <= 0 or ih <= 0:
                return None
            scale = min(box_w / float(iw), box_h / float(ih))
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (box_w, box_h), (26, 29, 36))
            canvas.paste(resized, ((box_w - nw) // 2, (box_h - nh) // 2))
            return canvas
    except Exception:
        return None


def _truncate_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> str:
    if draw.textlength(text, font=font) <= max_w:
        return text
    s = text
    while len(s) > 1 and draw.textlength(s + "...", font=font) > max_w:
        s = s[:-1]
    return s + "..."


def render_roster_review_sheet(draft: RosterDraft, output_path: PathLike) -> str:
    """Render a dark-theme visual confirmation grid PNG of all candidate players."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(draft.candidates, key=lambda c: (c.order, _natural_id_key(c.id)))
    n_total = len(ordered)
    n_kept = sum(1 for c in ordered if c.included and not c.merge_into)
    n_merged = sum(1 for c in ordered if c.included and c.merge_into)
    n_excl = sum(1 for c in ordered if not c.included)

    cols = 4 if n_total >= 4 else max(1, n_total)
    rows = max(1, math.ceil(max(1, n_total) / float(cols)))

    pad_x = 28
    header_h = 92
    footer_h = 54
    card_w = 276
    card_h = 336
    gap = 18

    img_w = max(720, pad_x * 2 + cols * card_w + (cols - 1) * gap)
    img_h = header_h + rows * card_h + (rows - 1) * gap + footer_h + 24

    img = Image.new("RGB", (img_w, img_h), _BG_BASE)
    draw = ImageDraw.Draw(img)

    font_title = _load_cjk_font(26, bold=True)
    font_sub = _load_cjk_font(15, bold=False)
    font_name = _load_cjk_font(18, bold=True)
    font_meta = _load_cjk_font(14, bold=False)
    font_badge = _load_cjk_font(13, bold=True)
    font_big_id = _load_cjk_font(36, bold=True)

    # Header bar
    draw.rectangle([0, 0, img_w, header_h], fill=_SURFACE)
    draw.line([0, header_h - 1, img_w, header_h - 1], fill=_BORDER, width=1)
    draw.rectangle([pad_x, 22, pad_x + 5, 52], fill=_ACCENT_ORANGE)
    draw.text((pad_x + 16, 20), "球员确认与排布预览 (Roster Review)", fill=_TEXT_PRIMARY, font=font_title)

    video_name = Path(draft.video_path).name if draft.video_path else "unknown_video"
    summary_parts = [
        f"视频: {video_name}",
        f"候选 {n_total} 人",
        f"保留 {n_kept} 人",
    ]
    if n_merged > 0:
        summary_parts.append(f"合并 {n_merged} 人")
    summary_parts.append(f"默认排除 {n_excl} 人")
    draw.text((pad_x + 16, 56), "  |  ".join(summary_parts), fill=_TEXT_SECONDARY, font=font_sub)

    if n_total == 0:
        draw.text(
            (pad_x + 16, header_h + 60),
            "未检测到候选球员，请检查标定区域或视频画面。",
            fill=_TEXT_SECONDARY,
            font=font_name,
        )
    else:
        for idx, cand in enumerate(ordered):
            r = idx // cols
            c = idx % cols
            x0 = pad_x + c * (card_w + gap)
            y0 = header_h + 16 + r * (card_h + gap)
            x1 = x0 + card_w
            y1 = y0 + card_h

            is_kept = cand.included and not cand.merge_into
            is_merged = cand.included and bool(cand.merge_into)
            card_bg = _SURFACE if cand.included else _SURFACE_DIM
            border_col = _BORDER_KEEP if is_kept else _BORDER
            draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=card_bg, outline=border_col, width=1)

            # Avatar area
            av_x0 = x0 + 14
            av_y0 = y0 + 14
            av_w = card_w - 28
            av_h = 200
            avatar_img = _fit_avatar(cand.avatar_path, av_w, av_h)
            rgb_col = _hex_to_rgb(cand.color)
            if avatar_img is not None:
                if not cand.included:
                    # Slightly dim excluded candidates
                    dim_overlay = Image.new("RGB", (av_w, av_h), _BG_BASE)
                    avatar_img = Image.blend(avatar_img, dim_overlay, 0.45)
                img.paste(avatar_img, (av_x0, av_y0))
                draw.rectangle([av_x0, av_y0, av_x0 + av_w, av_y0 + av_h], outline=_BORDER, width=1)
            else:
                draw.rectangle([av_x0, av_y0, av_x0 + av_w, av_y0 + av_h], fill=(26, 29, 36), outline=_BORDER, width=1)
                cx = av_x0 + av_w // 2
                cy = av_y0 + av_h // 2
                draw.ellipse([cx - 38, cy - 38, cx + 38, cy + 38], fill=rgb_col)
                tw = draw.textlength(cand.id, font=font_big_id)
                draw.text((cx - tw / 2, cy - 22), cand.id, fill=_BG_BASE, font=font_big_id)

            # Order chip top-left of avatar
            chip_txt = f"#{cand.order + 1}"
            chip_w = int(draw.textlength(chip_txt, font=font_badge)) + 16
            draw.rounded_rectangle([av_x0 + 8, av_y0 + 8, av_x0 + 8 + chip_w, av_y0 + 30], radius=6, fill=(13, 14, 17))
            draw.text((av_x0 + 16, av_y0 + 11), chip_txt, fill=_TEXT_PRIMARY, font=font_badge)

            # Status pill top-right of avatar
            if is_merged:
                st_text = f"[合并->{cand.merge_into}]"
                st_bg = (58, 45, 16)
                st_fg = _MERGE_AMBER
            elif is_kept:
                st_text = "[保留]"
                st_bg = (16, 52, 40)
                st_fg = _KEEP_GREEN
            else:
                st_text = "[默认排除]"
                st_bg = (34, 38, 46)
                st_fg = _EXCL_GRAY

            st_w = int(draw.textlength(st_text, font=font_badge)) + 16
            st_x0 = av_x0 + av_w - st_w - 8
            draw.rounded_rectangle([st_x0, av_y0 + 8, st_x0 + st_w, av_y0 + 30], radius=6, fill=st_bg)
            draw.text((st_x0 + 8, av_y0 + 11), st_text, fill=st_fg, font=font_badge)

            # Info rows below avatar
            info_y = av_y0 + av_h + 14
            dot_r = 6
            draw.ellipse(
                [av_x0, info_y + 6, av_x0 + dot_r * 2, info_y + 6 + dot_r * 2],
                fill=rgb_col,
            )
            title_label = _truncate_text(draw, f"{cand.id}  {cand.name}", font_name, av_w - 22)
            draw.text(
                (av_x0 + 20, info_y),
                title_label,
                fill=_TEXT_PRIMARY if cand.included else _TEXT_SECONDARY,
                font=font_name,
            )

            stats_line = f"{cand.frame_count} 帧  ·  约 {cand.duration_sec:.1f}s"
            draw.text((av_x0, info_y + 32), stats_line, fill=_TEXT_SECONDARY, font=font_meta)

            tids_preview = ",".join(str(t) for t in cand.track_ids[:5])
            if len(cand.track_ids) > 5:
                tids_preview += ",..."
            tracks_line = _truncate_text(
                draw, f"轨迹ID: [{tids_preview}]", font_meta, av_w
            )
            draw.text((av_x0, info_y + 56), tracks_line, fill=_TEXT_DIM, font=font_meta)

    # Footer guidance
    foot_y = img_h - footer_h
    draw.line([0, foot_y, img_w, foot_y], fill=_BORDER, width=1)
    draw.text(
        (pad_x, foot_y + 18),
        "提示: 编辑 roster_draft.json 调整 name / included / merge_into / order 后，运行 process 命令直接出片（免重扫视频）。",
        fill=_TEXT_DIM,
        font=font_meta,
    )

    img.save(str(out_path), format="PNG")
    return str(out_path)


def save_scan_checkpoint(
    scan_dir: PathLike,
    raw_tracks: RawVideoTracks,
    calibration: CourtCalibration,
    draft: RosterDraft,
) -> dict[str, str]:
    """Persist lightweight post-scan checkpoint artifacts for two-stage processing."""
    root = Path(scan_dir)
    root.mkdir(parents=True, exist_ok=True)

    tracks_path = root / "scan_tracks.pkl"
    calib_path = root / "calib.json"
    draft_path = root / "roster_draft.json"
    sheet_path = root / "roster_sheet.png"

    # Strip heavy numpy crops before pickling so checkpoint stays compact.
    lightweight_tracks = RawVideoTracks(
        fps=raw_tracks.fps,
        width=raw_tracks.width,
        height=raw_tracks.height,
        duration_sec=raw_tracks.duration_sec,
        sampled_fps=raw_tracks.sampled_fps,
        ball_dets=dict(raw_tracks.ball_dets),
        person_tracks={int(k): list(v) for k, v in raw_tracks.person_tracks.items()},
        net_flow_scores=dict(raw_tracks.net_flow_scores),
        track_crops={},
        rim_bboxes={
            int(k): list(v) for k, v in (getattr(raw_tracks, "rim_bboxes", None) or {}).items()
        },
    )
    with tracks_path.open("wb") as fh:
        pickle.dump(lightweight_tracks, fh, protocol=pickle.HIGHEST_PROTOCOL)

    with calib_path.open("w", encoding="utf-8") as fh:
        json.dump(calibration.to_dict(), fh, ensure_ascii=False, indent=2)

    draft.to_json(draft_path)
    render_roster_review_sheet(draft, sheet_path)

    return {
        "scan_dir": str(root),
        "tracks_path": str(tracks_path),
        "calibration_path": str(calib_path),
        "roster_draft_path": str(draft_path),
        "roster_sheet_path": str(sheet_path),
    }


def load_scan_checkpoint(
    scan_dir: PathLike,
    roster_path: Optional[PathLike] = None,
) -> tuple[RawVideoTracks, CourtCalibration, RosterDraft]:
    """Load persisted post-scan checkpoint (`scan_tracks.pkl`, `calib.json`, roster JSON)."""
    root = Path(scan_dir)
    tracks_path = root / "scan_tracks.pkl"
    calib_path = root / "calib.json"

    if not tracks_path.is_file():
        raise FileNotFoundError(f"Scan tracks checkpoint not found: {tracks_path}")
    if not calib_path.is_file():
        raise FileNotFoundError(f"Scan calibration file not found: {calib_path}")

    if roster_path is not None:
        chosen_roster = Path(roster_path)
    elif (root / "roster_confirmed.json").is_file():
        chosen_roster = root / "roster_confirmed.json"
    else:
        chosen_roster = root / "roster_draft.json"

    if not chosen_roster.is_file():
        raise FileNotFoundError(f"Roster JSON not found: {chosen_roster}")

    with tracks_path.open("rb") as fh:
        raw_tracks = pickle.load(fh)
    if not isinstance(raw_tracks, RawVideoTracks):
        raise TypeError(f"Expected RawVideoTracks in {tracks_path}, got {type(raw_tracks).__name__}")

    with calib_path.open("r", encoding="utf-8") as fh:
        calib_data = json.load(fh)
    calibration = CourtCalibration.from_dict(calib_data)

    draft = RosterDraft.from_json(chosen_roster)
    return raw_tracks, calibration, draft


def _resolve_merge_target(
    cid: str,
    cand_by_id: dict[str, CandidatePlayer],
) -> Optional[str]:
    """Resolve candidate merge chain with cycle protection & excluded-target safety."""
    cand = cand_by_id.get(cid)
    if cand is None or not cand.included:
        return None

    visited: list[str] = [cid]
    visited_set: set[str] = {cid}
    cur = cid

    while True:
        nxt = cand_by_id[cur].merge_into
        if not nxt or nxt == cur:
            return cur
        target = cand_by_id.get(nxt)
        # Ignore merges pointing to unknown or excluded candidates.
        if target is None or not target.included:
            return cur
        if nxt in visited_set:
            # Break cycles deterministically by lowest (order, natural_id).
            cycle_nodes = visited[visited.index(nxt) :]
            return min(cycle_nodes, key=lambda x: (cand_by_id[x].order, _natural_id_key(x)))
        visited.append(nxt)
        visited_set.add(nxt)
        cur = nxt


def apply_confirmed_roster(
    raw_tracks: RawVideoTracks,
    draft: RosterDraft,
) -> tuple[RawVideoTracks, list[PlayerInfo], dict[int, str]]:
    """Apply user-confirmed exclusions, merges, renames, and player ordering.

    Returns:
        (filtered_raw_tracks, ordered_players, track_to_player)
        - Excluded candidates' tracks are removed from `filtered_raw_tracks.person_tracks`.
        - Merged candidates' `track_ids` are mapped to the resolved target `player_id`.
        - `ordered_players` strictly follows `candidate.order`.
    """
    cand_by_id: dict[str, CandidatePlayer] = {c.id: c for c in draft.candidates}
    draft_pos: dict[str, int] = {c.id: idx for idx, c in enumerate(draft.candidates)}

    resolved_targets: dict[str, Optional[str]] = {
        c.id: _resolve_merge_target(c.id, cand_by_id) for c in draft.candidates
    }

    surviving_ids: set[str] = set()
    track_to_player: dict[int, str] = {}
    filtered_person_tracks: dict[int, list[Any]] = {}
    filtered_crops: dict[int, list[Any]] = {}

    for cand in draft.candidates:
        target_id = resolved_targets.get(cand.id)
        if target_id is None:
            continue
        surviving_ids.add(target_id)
        for tid in cand.track_ids:
            tid_i = int(tid)
            track_to_player[tid_i] = target_id
            if tid_i in raw_tracks.person_tracks:
                filtered_person_tracks[tid_i] = list(raw_tracks.person_tracks[tid_i])
            if tid_i in raw_tracks.track_crops:
                filtered_crops[tid_i] = list(raw_tracks.track_crops[tid_i])

    # Strictly order surviving PlayerInfo entries by user's `candidate.order`.
    ordered_surviving = sorted(
        (cand_by_id[pid] for pid in surviving_ids),
        key=lambda c: (int(c.order), draft_pos.get(c.id, 0)),
    )
    players: list[PlayerInfo] = [
        PlayerInfo(
            id=c.id,
            name=c.name,
            color=c.color,
            avatar_path=c.avatar_path,
        )
        for c in ordered_surviving
    ]

    filtered_tracks = RawVideoTracks(
        fps=raw_tracks.fps,
        width=raw_tracks.width,
        height=raw_tracks.height,
        duration_sec=raw_tracks.duration_sec,
        sampled_fps=raw_tracks.sampled_fps,
        ball_dets=dict(raw_tracks.ball_dets),
        person_tracks=filtered_person_tracks,
        net_flow_scores=dict(raw_tracks.net_flow_scores),
        track_crops=filtered_crops,
        rim_bboxes={
            int(k): list(v) for k, v in (getattr(raw_tracks, "rim_bboxes", None) or {}).items()
        },
    )
    return filtered_tracks, players, track_to_player


def compute_candidate_overlaps(
    raw_tracks: RawVideoTracks,
    draft: RosterDraft,
    min_overlap_sec: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Compute simultaneous on-screen overlap durations (seconds) between candidates.

    Uses shared `frame_idx` values across each candidate's `track_ids` divided by
    the effective sampling rate. Only pairs with `overlap_sec >= min_overlap_sec`
    are included so the returned mapping stays compact.
    """
    eff_fps = (
        float(raw_tracks.sampled_fps)
        if raw_tracks.sampled_fps > 0
        else (float(raw_tracks.fps) if raw_tracks.fps > 0 else 30.0)
    )
    video_dur = float(raw_tracks.duration_sec) if raw_tracks.duration_sec > 0 else 0.0
    threshold = max(0.0, float(min_overlap_sec))

    frames_by_cand: dict[str, set[int]] = {}
    cand_ids: list[str] = []
    for cand in draft.candidates:
        cid = str(cand.id)
        cand_ids.append(cid)
        fset: set[int] = set()
        for tid in cand.track_ids:
            for obs in raw_tracks.person_tracks.get(int(tid), []):
                fset.add(int(obs.frame_idx))
        frames_by_cand[cid] = fset

    overlaps: dict[str, dict[str, float]] = {cid: {} for cid in cand_ids}
    n = len(cand_ids)
    for i in range(n):
        cid_a = cand_ids[i]
        fa = frames_by_cand[cid_a]
        if not fa:
            continue
        for j in range(i + 1, n):
            cid_b = cand_ids[j]
            fb = frames_by_cand[cid_b]
            if not fb:
                continue
            shared = len(fa & fb)
            if shared <= 0:
                continue
            sec = shared / max(eff_fps, 1e-3)
            if video_dur > 0.0:
                sec = min(sec, video_dur)
            if sec >= threshold:
                sec_r = round(float(sec), 2)
                overlaps[cid_a][cid_b] = sec_r
                overlaps[cid_b][cid_a] = sec_r

    return overlaps
