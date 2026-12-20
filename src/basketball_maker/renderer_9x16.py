"""9:16 vertical split-screen sports broadcast video compositor.

Calm 1-2-3 editorial visual hierarchy ("Arena Graphite & Hardwood Orange", 1080x1920 @ 30fps):
1. Hero Video (1080x880, y=0..880, ~46% height):
   - Aspect-preserving smart court-centered crop (zero stretching, zero black bars)
   - Minimal overlays: AR focus halo (focus mode) + single clean top event banner
2. Quiet Divider Strip (1080x52, y=880..932):
   - Game index + tabular clock on left; view mode + scoring rule on right
3. Calm 2-Pane Lower Split (1080x988, y=932..1920, 1px vertical hairline at x=540):
   - Bottom-Left (0..540): pure 2D zoomed active half-court (y=0..11.2m) + 1-line bottom caption
   - Bottom-Right (540..1080): one spacious live stats table (plus 1-row focus summary in focus mode)
     and a compact 2-line latest-events footer
4. Editorial Outro Cards (7s default): whole-video cumulative summary + per-game breakdown slides.

Frames are rendered with Pillow + OpenCV and piped as raw RGB24 to FFmpeg
(auto-preferring h264_nvenc with automatic fallback to libx264 + yuv420p).
"""

from __future__ import annotations

import bisect
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schema import (
    AnalysisResult,
    FrameBallState,
    FramePlayerState,
    GameEvent,
    GameSegment,
    PlayerInfo,
    PlayerStats,
    TelemetryFrame,
)

# ---------------------------------------------------------------------------
# Layout & Theme Constants (1080 x 1920, Calm 1-2-3 Hierarchy)
# ---------------------------------------------------------------------------

OUT_W = 1080
OUT_H = 1920
OUT_FPS = 30

# Vertical zones: Hero Video (~46%) -> Quiet Divider -> Uncluttered 2-Pane Split
TOP_H = 880               # y: 0..880 (real video is the #1 hero)
HEADER_Y = 880
HEADER_H = 52             # y: 880..932
BOTTOM_Y = 932
BOTTOM_H = 988            # y: 932..1920

# Equal 50/50 split in lower stage separated by a single 1px vertical hairline
SPLIT_X = 540             # Left: 0..540 (540px), Right: 540..1080 (540px)
RIGHT_W = OUT_W - SPLIT_X

# Active zoomed 2D half-court depth (trims empty mid-court void below 3pt arc)
COURT_ACTIVE_DEPTH_M = 11.2

# Arena Graphite & Hardwood Orange palette (WCAG AA >= 4.5:1)
BG_BASE = (13, 14, 17)           # #0D0E11 warm obsidian canvas
SURFACE_ELEV = (20, 22, 27)      # #14161B elevated surface
SURFACE_ROW_HL = (28, 32, 41)    # #1C2029 subtle active/focus row tint
HAIRLINE = (38, 42, 51)          # #262A33 1px architectural divider
HAIRLINE_STRONG = (56, 61, 74)   # #383D4A table header divider

TEXT_PRIMARY = (246, 247, 249)   # #F6F7F9 primary ink
TEXT_SECONDARY = (154, 161, 174) # #9AA1AE muted editorial ink
TEXT_DIM = (126, 134, 148)       # #7E8694 table labels & timestamps

ACCENT_ORANGE = (234, 88, 12)    # #EA580C hardwood basketball orange
ACCENT_ORANGE_HI = (251, 146, 60)  # #FB923C highlight orange

# Semantic event tints (used strictly where earned)
SEM_SCORE = (251, 146, 60)       # #FB923C amber-orange
SEM_REBOUND = (56, 189, 248)     # #38BDF8 sky
SEM_ASSIST = (52, 211, 153)      # #34D399 emerald
SEM_MISS = (244, 63, 94)         # #F43F5E coral

DEFAULT_PLAYER_COLORS = [
    "#FB923C",
    "#38BDF8",
    "#34D399",
    "#F43F5E",
    "#A78BFA",
    "#FBBF24",
    "#2DD4BF",
    "#E879F9",
]

TOAST_EVENT_TYPES = {"SCORE", "REBOUND", "ASSIST"}
FEED_EVENT_TYPES = {"SCORE", "REBOUND", "ASSIST", "MISS"}


# ---------------------------------------------------------------------------
# Color & Formatting Helpers
# ---------------------------------------------------------------------------

def _hex_to_rgb(
    color_str: str, fallback: tuple[int, int, int] = ACCENT_ORANGE_HI
) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or '#RGB' into an (R, G, B) tuple."""
    if not color_str:
        return fallback
    s = color_str.strip().lstrip("#")
    try:
        if len(s) == 3:
            return tuple(int(c * 2, 16) for c in s)  # type: ignore[return-value]
        if len(s) >= 6:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        pass
    return fallback


def _blend_rgb(
    c1: tuple[int, int, int], c2: tuple[int, int, int], alpha: float
) -> tuple[int, int, int]:
    a = max(0.0, min(1.0, alpha))
    return (
        int(round(c1[0] * (1.0 - a) + c2[0] * a)),
        int(round(c1[1] * (1.0 - a) + c2[1] * a)),
        int(round(c1[2] * (1.0 - a) + c2[2] * a)),
    )


def _rgba(rgb: tuple[int, int, int], alpha: int) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], max(0, min(255, int(alpha))))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _format_mmss(sec: float) -> str:
    total = max(0, int(sec))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _scoring_rule_label(rule: str) -> str:
    if str(rule).lower().strip() in ("2_3_fiba", "fiba", "2_3"):
        return "2/3分制"
    return "1/2分制"


def _ball_state_label(state: str) -> tuple[str, tuple[int, int, int]]:
    mapping = {
        "POSSESSION": ("持球", ACCENT_ORANGE_HI),
        "PASS": ("传球", SEM_ASSIST),
        "SHOT": ("投篮", SEM_SCORE),
        "RIM": ("篮筐对抗", ACCENT_ORANGE),
        "REBOUND_CONTEST": ("篮板争抢", SEM_REBOUND),
        "LOOSE": ("活球", TEXT_SECONDARY),
        "IDLE": ("比赛进行", TEXT_DIM),
    }
    return mapping.get(state.upper(), (state or "活球", TEXT_SECONDARY))


def _format_event_detail(player_name: str, description: str) -> str:
    """Avoid duplicating player_name when description already starts with it."""
    desc = (description or "").strip()
    if not desc:
        return player_name
    if desc.startswith(player_name):
        return desc
    return f"{player_name} {desc}"


def _event_style(ev: GameEvent) -> tuple[str, tuple[int, int, int]]:
    etype = ev.type.upper()
    if etype == "SCORE":
        pts = int(ev.points) if ev.points > 0 else 1
        if pts >= 3:
            return ("+3 三分", (251, 191, 36))
        if pts == 2:
            if "远投" in (ev.description or ""):
                return ("+2 远投", SEM_SCORE)
            return ("+2 两分", SEM_SCORE)
        return ("+1 得分", SEM_SCORE)
    if etype == "REBOUND":
        return ("篮板", SEM_REBOUND)
    if etype == "ASSIST":
        return ("助攻", SEM_ASSIST)
    if etype == "MISS":
        return ("打铁", SEM_MISS)
    return (etype, TEXT_SECONDARY)


# ---------------------------------------------------------------------------
# Font Management (Windows CJK auto-discovery with clean fallback)
# ---------------------------------------------------------------------------

class FontManager:
    """Caches Pillow TrueType fonts with automatic Windows CJK font discovery."""

    REGULAR_CANDIDATES = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    BOLD_CANDIDATES = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]

    def __init__(self) -> None:
        self.regular_path = self._find_first(self.REGULAR_CANDIDATES)
        self.bold_path = self._find_first(self.BOLD_CANDIDATES) or self.regular_path
        self._cache: dict[tuple[bool, int], ImageFont.ImageFont] = {}

    @staticmethod
    def _find_first(candidates: list[str]) -> Optional[str]:
        for path in candidates:
            if os.path.isfile(path):
                return path
        return None

    def get(self, size: int, bold: bool = False) -> ImageFont.ImageFont:
        key = (bold, size)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        path = self.bold_path if bold else self.regular_path
        font: ImageFont.ImageFont
        if path:
            try:
                font = ImageFont.truetype(path, size=size)
            except OSError:
                font = ImageFont.load_default()
        else:
            font = ImageFont.load_default()
        self._cache[key] = font
        return font


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return (bbox[2] - bbox[0], bbox[3] - bbox[1])


def _truncate_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int
) -> str:
    if not text:
        return ""
    w, _ = _text_size(draw, text, font)
    if w <= max_w:
        return text
    ellipsis = "…"
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid] + ellipsis
        cw, _ = _text_size(draw, cand, font)
        if cw <= max_w:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, ...],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=fill)


def _draw_left_mid_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, ...],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    th = bbox[3] - bbox[1]
    draw.text((x - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=fill)


def _draw_right_mid_text(
    draw: ImageDraw.ImageDraw,
    right_x: float,
    cy: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, ...],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((right_x - tw - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=fill)


# ---------------------------------------------------------------------------
# Telemetry Interpolation & Live Stats Engine
# ---------------------------------------------------------------------------

@dataclass
class InterpolatedState:
    t: float
    game_id: str
    players: dict[str, FramePlayerState]
    ball: Optional[FrameBallState]


class TelemetryIndex:
    """Fast timestamp interpolation and trajectory lookup over AnalysisResult."""

    def __init__(self, result: AnalysisResult) -> None:
        self.result = result
        self.frames = sorted(result.frames, key=lambda f: f.t)
        self.times = [f.t for f in self.frames]
        self.events = sorted(result.events, key=lambda e: e.t)
        self.event_times = [e.t for e in self.events]

        self.players_by_id: dict[str, PlayerInfo] = {}
        self.player_colors: dict[str, tuple[int, int, int]] = {}
        self.player_order: dict[str, int] = {}
        for idx, p in enumerate(result.players):
            self.players_by_id[p.id] = p
            self.player_order[p.id] = idx
            fallback = _hex_to_rgb(DEFAULT_PLAYER_COLORS[idx % len(DEFAULT_PLAYER_COLORS)])
            self.player_colors[p.id] = _hex_to_rgb(p.color, fallback=fallback)

        self.games: list[GameSegment] = sorted(result.games, key=lambda g: g.index)
        if not self.games:
            self.games = [
                GameSegment(
                    game_id="game_1",
                    index=1,
                    start_sec=0.0,
                    end_sec=max(1.0, result.meta.duration_sec),
                    roster=[p.id for p in result.players],
                )
            ]
        self.games_by_id = {g.game_id: g for g in self.games}

        # Precompute per-player frame history for fast focus movement trails
        self.player_tracks: dict[str, tuple[list[float], list[tuple[float, float]]]] = {}
        for f in self.frames:
            for ps in f.players:
                entry = self.player_tracks.get(ps.id)
                if entry is None:
                    entry = ([], [])
                    self.player_tracks[ps.id] = entry
                entry[0].append(f.t)
                entry[1].append((ps.x, ps.y))

        # Precompute rim impact timestamps for visual ripples (score=emerald, miss=orange)
        self.rim_ripples: list[tuple[float, str]] = []
        for ev in self.events:
            et = ev.type.upper()
            if et == "SCORE":
                self.rim_ripples.append((ev.t, "SCORE"))
            elif et == "MISS":
                self.rim_ripples.append((ev.t, "MISS"))
        miss_times = [t for t, kind in self.rim_ripples if kind == "MISS"]
        for ev in self.events:
            if ev.type.upper() == "REBOUND":
                if not any(0.0 <= ev.t - mt <= 3.0 for mt in miss_times):
                    self.rim_ripples.append((max(0.0, ev.t - 0.75), "MISS"))
        self.rim_ripples.sort(key=lambda item: item[0])

    def resolve_focus_player(self, focus_player_id: Optional[str]) -> Optional[str]:
        if not focus_player_id:
            return None
        if focus_player_id in self.players_by_id:
            return focus_player_id
        for p in self.result.players:
            if p.name == focus_player_id:
                return p.id
        return None

    def get_game_at(self, t: float, fallback_game_id: Optional[str] = None) -> GameSegment:
        if fallback_game_id and fallback_game_id in self.games_by_id:
            g = self.games_by_id[fallback_game_id]
            if g.start_sec - 0.5 <= t <= g.end_sec + 0.5:
                return g
        for g in self.games:
            if g.start_sec <= t <= g.end_sec:
                return g
        if t < self.games[0].start_sec:
            return self.games[0]
        return self.games[-1]

    def _normalize_bbox(self, bbox: list[float]) -> list[float]:
        if len(bbox) != 4:
            return [0.0, 0.0, 0.0, 0.0]
        if max(abs(v) for v in bbox) > 1.5:
            iw = max(1, self.result.calibration.image_width)
            ih = max(1, self.result.calibration.image_height)
            return [bbox[0] / iw, bbox[1] / ih, bbox[2] / iw, bbox[3] / ih]
        return list(bbox)

    def sample(self, t: float) -> InterpolatedState:
        if not self.frames:
            g = self.get_game_at(t)
            return InterpolatedState(t=t, game_id=g.game_id, players={}, ball=None)

        idx = bisect.bisect_right(self.times, t)
        if idx <= 0:
            return self._single_frame_state(t, self.frames[0])
        if idx >= len(self.frames):
            return self._single_frame_state(t, self.frames[-1])

        f0 = self.frames[idx - 1]
        f1 = self.frames[idx]
        dt = f1.t - f0.t
        if dt <= 1e-6 or dt > 0.5:
            return self._single_frame_state(t, f0 if abs(t - f0.t) <= abs(f1.t - t) else f1)

        alpha = _clamp((t - f0.t) / dt, 0.0, 1.0)
        game_id = f0.game_id if alpha < 0.5 else f1.game_id

        p0_map = {p.id: p for p in f0.players}
        p1_map = {p.id: p for p in f1.players}
        players: dict[str, FramePlayerState] = {}
        all_ids = list(p0_map.keys()) + [pid for pid in p1_map.keys() if pid not in p0_map]
        for pid in all_ids:
            a = p0_map.get(pid)
            b = p1_map.get(pid)
            if a is not None and b is not None:
                ba = self._normalize_bbox(a.bbox)
                bb = self._normalize_bbox(b.bbox)
                players[pid] = FramePlayerState(
                    id=pid,
                    x=a.x + (b.x - a.x) * alpha,
                    y=a.y + (b.y - a.y) * alpha,
                    bbox=[ba[i] + (bb[i] - ba[i]) * alpha for i in range(4)],
                )
            elif a is not None and alpha < 0.7:
                players[pid] = FramePlayerState(
                    id=pid, x=a.x, y=a.y, bbox=self._normalize_bbox(a.bbox)
                )
            elif b is not None and alpha >= 0.3:
                players[pid] = FramePlayerState(
                    id=pid, x=b.x, y=b.y, bbox=self._normalize_bbox(b.bbox)
                )

        # Strictly respect ball=None (never invent a ghost ball across missing segments)
        ball: Optional[FrameBallState] = None
        if f0.ball is not None and f1.ball is not None:
            b0, b1 = f0.ball, f1.ball
            bbox_interp: Optional[list[float]] = None
            if b0.bbox and b1.bbox and len(b0.bbox) == 4 and len(b1.bbox) == 4:
                nb0 = self._normalize_bbox(b0.bbox)
                nb1 = self._normalize_bbox(b1.bbox)
                bbox_interp = [nb0[i] + (nb1[i] - nb0[i]) * alpha for i in range(4)]
            elif b0.bbox:
                bbox_interp = self._normalize_bbox(b0.bbox)
            elif b1.bbox:
                bbox_interp = self._normalize_bbox(b1.bbox)
            ball = FrameBallState(
                x=b0.x + (b1.x - b0.x) * alpha,
                y=b0.y + (b1.y - b0.y) * alpha,
                h=b0.h + (b1.h - b0.h) * alpha,
                state=b0.state if alpha < 0.5 else b1.state,
                owner=b0.owner if alpha < 0.5 else b1.owner,
                bbox=bbox_interp,
            )
        elif f0.ball is not None and alpha < 0.5:
            ball = f0.ball
        elif f1.ball is not None and alpha >= 0.5:
            ball = f1.ball

        return InterpolatedState(t=t, game_id=game_id, players=players, ball=ball)

    def _single_frame_state(self, t: float, frame: TelemetryFrame) -> InterpolatedState:
        players = {
            p.id: FramePlayerState(id=p.id, x=p.x, y=p.y, bbox=self._normalize_bbox(p.bbox))
            for p in frame.players
        }
        return InterpolatedState(t=t, game_id=frame.game_id, players=players, ball=frame.ball)

    def player_trail(
        self, player_id: str, t: float, window_sec: float = 2.5
    ) -> list[tuple[float, float, float]]:
        """Return [(t_pt, x, y), ...] for player_id in [t - window_sec, t]."""
        entry = self.player_tracks.get(player_id)
        if not entry:
            return []
        ts, pts = entry
        lo = bisect.bisect_left(ts, t - window_sec)
        hi = bisect.bisect_right(ts, t)
        return [(ts[i], pts[i][0], pts[i][1]) for i in range(lo, hi)]

    def ball_flight_arc(self, t: float) -> list[tuple[float, float, float]]:
        """Collect continuous PASS/SHOT arc points around timestamp t."""
        if not self.frames:
            return []
        idx = min(len(self.frames) - 1, max(0, bisect.bisect_right(self.times, t) - 1))
        cur_ball = self.frames[idx].ball
        if cur_ball is None or cur_ball.state.upper() not in ("PASS", "SHOT"):
            return []
        target_state = cur_ball.state.upper()

        start = idx
        while start > 0:
            prev_b = self.frames[start - 1].ball
            if prev_b is None or prev_b.state.upper() != target_state:
                break
            if self.frames[start].t - self.frames[start - 1].t > 0.35:
                break
            start -= 1

        end = idx
        while end + 1 < len(self.frames):
            next_b = self.frames[end + 1].ball
            if next_b is None or next_b.state.upper() != target_state:
                break
            if self.frames[end + 1].t - self.frames[end].t > 0.35:
                break
            end += 1

        arc: list[tuple[float, float, float]] = []
        for i in range(start, end + 1):
            b = self.frames[i].ball
            if b is not None:
                arc.append((b.x, b.y, b.h))
        return arc

    def live_stats_at(
        self, t: float, current_game_id: str
    ) -> tuple[dict[str, PlayerStats], dict[str, PlayerStats], dict[str, GameEvent]]:
        """Compute (current_game_stats, cumulative_stats, recent_event_by_player) at timestamp t."""
        game_stats: dict[str, PlayerStats] = {}
        total_stats: dict[str, PlayerStats] = {}
        recent_ev: dict[str, GameEvent] = {}

        game = self.games_by_id.get(current_game_id)
        roster_ids = list(game.roster) if game else [p.id for p in self.result.players]
        for pid in roster_ids:
            game_stats[pid] = PlayerStats(player_id=pid)
        for p in self.result.players:
            total_stats[p.id] = PlayerStats(player_id=p.id)

        hi = bisect.bisect_right(self.event_times, t)
        for i in range(hi):
            ev = self.events[i]
            pid = ev.player_id
            if pid not in total_stats:
                total_stats[pid] = PlayerStats(player_id=pid)
            etype = ev.type.upper()

            if etype == "SCORE":
                pts = ev.points if ev.points > 0 else 1
                total_stats[pid].points += pts
                if ev.game_id == current_game_id:
                    if pid not in game_stats:
                        game_stats[pid] = PlayerStats(player_id=pid)
                    game_stats[pid].points += pts
            elif etype == "REBOUND":
                total_stats[pid].rebounds += 1
                if ev.game_id == current_game_id:
                    if pid not in game_stats:
                        game_stats[pid] = PlayerStats(player_id=pid)
                    game_stats[pid].rebounds += 1
            elif etype == "ASSIST":
                total_stats[pid].assists += 1
                if ev.game_id == current_game_id:
                    if pid not in game_stats:
                        game_stats[pid] = PlayerStats(player_id=pid)
                    game_stats[pid].assists += 1

            if etype in TOAST_EVENT_TYPES and 0.0 <= t - ev.t <= 2.0:
                recent_ev[pid] = ev

        return game_stats, total_stats, recent_ev

    def active_toasts(
        self, t: float, lead_sec: float = 0.10, hold_sec: float = 2.2
    ) -> list[tuple[GameEvent, float]]:
        """Return up to 2 active (SCORE/REBOUND/ASSIST) events right as/after they occur."""
        active: list[tuple[GameEvent, float]] = []
        for ev in self.events:
            if ev.type.upper() not in TOAST_EVENT_TYPES:
                continue
            dt = t - ev.t
            if -lead_sec <= dt <= hold_sec:
                if dt < 0.15:
                    alpha = _clamp((dt + lead_sec) / (lead_sec + 0.15), 0.0, 1.0)
                elif dt > hold_sec - 0.35:
                    alpha = _clamp((hold_sec - dt) / 0.35, 0.0, 1.0)
                else:
                    alpha = 1.0
                active.append((ev, alpha))
        active.sort(
            key=lambda item: (item[0].t, 1 if item[0].type.upper() == "SCORE" else 0),
            reverse=True,
        )
        return active[:2]

    def recent_events_at(self, t: float, limit: int = 2) -> list[GameEvent]:
        hi = bisect.bisect_right(self.event_times, t)
        filtered = [e for e in self.events[:hi] if e.type.upper() in FEED_EVENT_TYPES]
        return list(reversed(filtered[-limit:]))

    def shots_in_game_at(self, t: float, game_id: str) -> list[GameEvent]:
        hi = bisect.bisect_right(self.event_times, t)
        out: list[GameEvent] = []
        for ev in self.events[:hi]:
            if ev.game_id == game_id and ev.type.upper() in ("SCORE", "MISS") and ev.shot_xy:
                out.append(ev)
        return out


# ---------------------------------------------------------------------------
# Smart Aspect-Preserving Court-Centered Video Crop (1080 x 880)
# ---------------------------------------------------------------------------

@dataclass
class VideoCropWindow:
    """Fixed aspect-preserving crop window mapping source frames into 1080x880."""

    src_w: int
    src_h: int
    crop_x0: int
    crop_y0: int
    crop_w: int
    crop_h: int
    vx0: float
    vy0: float
    vw: float
    vh: float
    rim_out_xy: Optional[tuple[float, float]]


def _compute_smart_video_crop(
    result: AnalysisResult, src_w: int, src_h: int
) -> VideoCropWindow:
    """Compute aspect-preserving court-centered crop for 1080x880 hero video.

    Uses calibration rim_bbox, backboard_bbox, court_points_px, court_polygon_px,
    and observed player positions (all clamped to frame bounds) so the court,
    hoop, and players are ~1.45x larger with zero stretching and zero black bars.
    """
    sw = max(1, int(src_w))
    sh = max(1, int(src_h))
    target_ar = OUT_W / float(TOP_H)  # 1080 / 880 = 1.22727
    src_ar = sw / float(sh)

    calib = result.calibration
    cal_w = max(1.0, float(calib.image_width or sw))
    cal_h = max(1.0, float(calib.image_height or sh))
    sx = sw / cal_w
    sy = sh / cal_h

    def _to_src_box(box: list[float]) -> Optional[tuple[float, float, float, float]]:
        if not box or len(box) != 4:
            return None
        if max(abs(v) for v in box) <= 1.5:
            x1, y1, x2, y2 = box[0] * sw, box[1] * sh, box[2] * sw, box[3] * sh
        else:
            x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
        if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
            return None
        return (
            _clamp(x1, 0.0, float(sw)),
            _clamp(y1, 0.0, float(sh)),
            _clamp(x2, 0.0, float(sw)),
            _clamp(y2, 0.0, float(sh)),
        )

    rim_box = _to_src_box(calib.rim_bbox)
    bb_box = _to_src_box(calib.backboard_bbox)

    # Collect clamped horizontal/vertical anchors from court landmarks & polygon
    anchor_xs: list[float] = []
    anchor_ys: list[float] = []
    for pt in (calib.court_points_px or []):
        if len(pt) >= 2:
            px = _clamp(float(pt[0]) * sx, 0.0, float(sw))
            py = _clamp(float(pt[1]) * sy, 0.0, float(sh))
            anchor_xs.append(px)
            anchor_ys.append(py)
    if not anchor_xs:
        for pt in (calib.court_polygon_px or []):
            if len(pt) >= 2:
                px = _clamp(float(pt[0]) * sx, 0.0, float(sw))
                py = _clamp(float(pt[1]) * sy, 0.0, float(sh))
                anchor_xs.append(px)
                anchor_ys.append(py)

    # Sample observed player bbox centers (light weight) to keep active play framed
    player_xs: list[float] = []
    player_ys: list[float] = []
    stride = max(1, len(result.frames) // 40) if result.frames else 1
    for fr in result.frames[::stride]:
        for ps in fr.players:
            if len(ps.bbox) == 4:
                if max(abs(v) for v in ps.bbox) <= 1.5:
                    pcx = 0.5 * (ps.bbox[0] + ps.bbox[2]) * sw
                    pcy = 0.5 * (ps.bbox[1] + ps.bbox[3]) * sh
                else:
                    pcx = 0.5 * (ps.bbox[0] + ps.bbox[2]) * sx
                    pcy = 0.5 * (ps.bbox[1] + ps.bbox[3]) * sy
                player_xs.append(_clamp(pcx, 0.0, float(sw)))
                player_ys.append(_clamp(pcy, 0.0, float(sh)))

    # Weighted center of interest
    cx_terms: list[tuple[float, float]] = []
    cy_terms: list[tuple[float, float]] = []
    if rim_box is not None:
        cx_terms.append((0.5 * (rim_box[0] + rim_box[2]), 2.5))
        cy_terms.append((0.5 * (rim_box[1] + rim_box[3]), 2.0))
    if bb_box is not None:
        cx_terms.append((0.5 * (bb_box[0] + bb_box[2]), 1.0))
        cy_terms.append((0.5 * (bb_box[1] + bb_box[3]), 1.0))
    if anchor_xs:
        court_mid_x = 0.5 * (min(anchor_xs) + max(anchor_xs))
        court_mean_x = float(np.mean(anchor_xs))
        cx_terms.append((0.5 * (court_mid_x + court_mean_x), 2.0))
    if anchor_ys:
        cy_terms.append((float(np.mean(anchor_ys)), 1.5))
    if player_xs:
        cx_terms.append((float(np.median(player_xs)), 1.5))
        cy_terms.append((float(np.median(player_ys)), 1.5))

    focus_cx = (
        sum(v * w for v, w in cx_terms) / sum(w for _, w in cx_terms)
        if cx_terms
        else sw * 0.5
    )
    focus_cy = (
        sum(v * w for v, w in cy_terms) / sum(w for _, w in cy_terms)
        if cy_terms
        else sh * 0.5
    )

    if src_ar >= target_ar:
        # Landscape source: preserve full height, crop excess side walls centered on court+hoop
        crop_h = sh
        crop_w = min(sw, max(1, int(round(sh * target_ar))))
        crop_y0 = 0
        crop_x0 = int(round(_clamp(focus_cx - crop_w * 0.5, 0.0, float(sw - crop_w))))
        # Safety guarantee: keep rim & backboard comfortably inside horizontal crop
        if rim_box is not None:
            margin_x = min(64.0, crop_w * 0.12)
            if rim_box[0] < crop_x0 + margin_x:
                crop_x0 = int(round(_clamp(rim_box[0] - margin_x, 0.0, float(sw - crop_w))))
            elif rim_box[2] > crop_x0 + crop_w - margin_x:
                crop_x0 = int(round(_clamp(rim_box[2] + margin_x - crop_w, 0.0, float(sw - crop_w))))
    else:
        # Portrait / square source: preserve full width, crop vertically around court+hoop
        crop_w = sw
        crop_h = min(sh, max(1, int(round(sw / target_ar))))
        crop_x0 = 0
        crop_y0 = int(round(_clamp(focus_cy - crop_h * 0.5, 0.0, float(sh - crop_h))))
        if rim_box is not None:
            margin_y = min(56.0, crop_h * 0.10)
            if rim_box[1] < crop_y0 + margin_y:
                crop_y0 = int(round(_clamp(rim_box[1] - margin_y, 0.0, float(sh - crop_h))))
            elif rim_box[3] > crop_y0 + crop_h - margin_y:
                crop_y0 = int(round(_clamp(rim_box[3] + margin_y - crop_h, 0.0, float(sh - crop_h))))

    scale_x = OUT_W / float(crop_w)
    scale_y = TOP_H / float(crop_h)
    vx0 = -crop_x0 * scale_x
    vy0 = -crop_y0 * scale_y
    vw = sw * scale_x
    vh = sh * scale_y

    rim_out_xy: Optional[tuple[float, float]] = None
    if rim_box is not None:
        rcx = 0.5 * (rim_box[0] + rim_box[2])
        rcy = 0.5 * (rim_box[1] + rim_box[3])
        rim_out_xy = ((rcx - crop_x0) * scale_x, (rcy - crop_y0) * scale_y)

    return VideoCropWindow(
        src_w=sw,
        src_h=sh,
        crop_x0=crop_x0,
        crop_y0=crop_y0,
        crop_w=crop_w,
        crop_h=crop_h,
        vx0=vx0,
        vy0=vy0,
        vw=vw,
        vh=vh,
        rim_out_xy=rim_out_xy,
    )


# ---------------------------------------------------------------------------
# Pre-rendered Static Zoomed 2D Tactical Half-Court & Base Chrome
# ---------------------------------------------------------------------------

@dataclass
class CourtBox:
    """Pixel geometry for the zoomed active 2D FIBA half-court (y_m = 0..11.2m)."""

    apron_x0: int
    apron_y0: int
    apron_x1: int
    apron_y1: int
    x0: int
    y0: int
    w: int
    active_h: int
    court_w_m: float
    court_h_m: float
    active_depth_m: float
    rim_norm: tuple[float, float]

    def m_to_px(self, mx: float, my: float) -> tuple[float, float]:
        px = self.x0 + (mx / self.court_w_m) * self.w
        py = self.y0 + (my / self.active_depth_m) * self.active_h
        return (px, py)

    def norm_to_px(self, nx: float, ny: float) -> tuple[float, float]:
        mx = _clamp(nx * self.court_w_m, -0.35, self.court_w_m + 0.35)
        # Allow subtle extension into bottom floor apron (up to ~12.8m) without awkward wall-clamping
        my = _clamp(ny * self.court_h_m, -0.45, self.active_depth_m + 1.55)
        return self.m_to_px(mx, my)


def _build_court_box(result: AnalysisResult) -> CourtBox:
    cw_m = float(result.meta.court_size_m[0]) if len(result.meta.court_size_m) >= 2 else 15.0
    ch_m = float(result.meta.court_size_m[1]) if len(result.meta.court_size_m) >= 2 else 14.0
    if cw_m <= 0:
        cw_m = 15.0
    if ch_m <= 0:
        ch_m = 14.0
    active_depth_m = min(ch_m, COURT_ACTIVE_DEPTH_M)

    # Pure 2D court column: x=0..540, y=932..1920
    # Header occupies y=950..988; quiet bottom caption sits at y=1876.
    # Court slab fills y=1030..1800 (770px tall) with crisp margins on all sides.
    apron_x0, apron_y0, apron_x1, apron_y1 = 20, 1024, SPLIT_X - 20, 1812
    w = 468                       # 15.0m -> 31.2 px/m
    active_h = 560                # 11.2m active depth -> 50.0 px/m (generous athletic framing)
    x0 = apron_x0 + (apron_x1 - apron_x0 - w) // 2
    y0 = apron_y0 + 82            # 82px baseline stanchion apron above y_m=0; 146px floor margin below

    rim_xy = result.calibration.rim_court_xy
    if rim_xy and len(rim_xy) >= 2:
        rx, ry = float(rim_xy[0]), float(rim_xy[1])
        if rx > 1.2 or ry > 1.2:
            rx, ry = rx / cw_m, ry / ch_m
        rim_norm = (_clamp(rx, 0.1, 0.9), _clamp(ry, 0.03, 0.4))
    else:
        rim_norm = (7.5 / cw_m, 1.575 / ch_m)

    return CourtBox(
        apron_x0=apron_x0,
        apron_y0=apron_y0,
        apron_x1=apron_x1,
        apron_y1=apron_y1,
        x0=x0,
        y0=y0,
        w=w,
        active_h=active_h,
        court_w_m=cw_m,
        court_h_m=ch_m,
        active_depth_m=active_depth_m,
        rim_norm=rim_norm,
    )


def _render_static_court(court: CourtBox) -> Image.Image:
    """Render a crisp 2x supersampled zoomed active FIBA half-court (y_m = 0..11.2m)."""
    ss = 2
    aw = court.apron_x1 - court.apron_x0
    ah = court.apron_y1 - court.apron_y0
    img = Image.new("RGB", (aw * ss, ah * ss), (16, 18, 23))
    draw = ImageDraw.Draw(img, "RGBA")

    def to_local(mx: float, my: float) -> tuple[float, float]:
        px, py = court.m_to_px(mx, my)
        return ((px - court.apron_x0) * ss, (py - court.apron_y0) * ss)

    cx0, cy0 = to_local(0.0, 0.0)
    cx1, cy_active = to_local(court.court_w_m, court.active_depth_m)
    ext_y1 = ah * ss - 16 * ss

    # Outer tactical court slab with quiet 1px hairline border
    draw.rectangle(
        [0, 0, aw * ss - 1, ah * ss - 1],
        fill=(16, 18, 23),
        outline=(38, 42, 51, 255),
        width=1 * ss,
    )

    # Warm-charcoal hardwood plank grain across active half-court
    num_planks = 15
    plank_w = (cx1 - cx0) / num_planks
    for i in range(num_planks):
        px0 = cx0 + i * plank_w
        px1 = px0 + plank_w
        tint_main = (24, 27, 34) if i % 2 == 0 else (21, 24, 31)
        draw.rectangle([px0, cy0, px1, cy_active], fill=tint_main)
        # Subtle darker continuation past 11.2m
        tint_ext = (19, 21, 27) if i % 2 == 0 else (17, 19, 24)
        draw.rectangle([px0, cy_active, px1, ext_y1], fill=tint_ext)

    # Warm-tinted subtle FIBA key / paint (4.9m wide x 5.8m deep)
    mid_x = court.court_w_m * 0.5
    paint_half_w = 2.45
    paint_h = 5.8
    px0, py0 = to_local(mid_x - paint_half_w, 0.0)
    px1, py1 = to_local(mid_x + paint_half_w, paint_h)
    draw.rectangle([px0, py0, px1, py1], fill=(32, 36, 46, 245))
    draw.rectangle([px0, py0, px1, py1], fill=(234, 88, 12, 16))

    line_col = (226, 230, 238, 225)
    line_dim = (154, 161, 174, 130)
    lw = max(2, int(round(1.8 * ss)))

    # Free-throw circle (center=(mid_x, 5.8), r=1.8m)
    ft_r = 1.8
    ft_x0, ft_y0 = to_local(mid_x - ft_r, paint_h - ft_r)
    ft_x1, ft_y1 = to_local(mid_x + ft_r, paint_h + ft_r)
    draw.arc([ft_x0, ft_y0, ft_x1, ft_y1], start=0, end=180, fill=line_col, width=lw)
    for deg in range(186, 354, 18):
        draw.arc([ft_x0, ft_y0, ft_x1, ft_y1], start=deg, end=deg + 9, fill=line_dim, width=lw)

    # Paint outline & lane hash marks
    draw.rectangle([px0, py0, px1, py1], outline=line_col, width=lw)
    for hash_y_m in (1.75, 2.60, 3.45, 4.30):
        lx, ly = to_local(mid_x - paint_half_w, hash_y_m)
        rx, ry = to_local(mid_x + paint_half_w, hash_y_m)
        tick = 5 * ss
        draw.line([(lx - tick, ly), (lx, ly)], fill=line_dim, width=lw)
        draw.line([(rx, ry), (rx + tick, ry)], fill=line_dim, width=lw)

    # Rim coordinates in meters
    rim_mx = court.rim_norm[0] * court.court_w_m
    rim_my = court.rim_norm[1] * court.court_h_m

    # Restricted area arc (r=1.25m around rim)
    ra_r = 1.25
    ra_x0, ra_y0 = to_local(rim_mx - ra_r, rim_my - ra_r)
    ra_x1, ra_y1 = to_local(rim_mx + ra_r, rim_my + ra_r)
    draw.arc([ra_x0, ra_y0, ra_x1, ra_y1], start=0, end=180, fill=line_dim, width=lw)

    # FIBA 3-point line (6.75m arc + straight 0.9m corner lines)
    arc_r = 6.75
    corner_x_l = 0.9
    corner_x_r = court.court_w_m - 0.9
    dx_corner = mid_x - corner_x_l
    if arc_r > dx_corner:
        dy_corner = math.sqrt(arc_r * arc_r - dx_corner * dx_corner)
        join_y = rim_my + dy_corner
        draw.line([to_local(corner_x_l, 0.0), to_local(corner_x_l, join_y)], fill=line_col, width=lw)
        draw.line([to_local(corner_x_r, 0.0), to_local(corner_x_r, join_y)], fill=line_col, width=lw)
        angle_deg = math.degrees(math.atan2(dy_corner, dx_corner))
        a_x0, a_y0 = to_local(rim_mx - arc_r, rim_my - arc_r)
        a_x1, a_y1 = to_local(rim_mx + arc_r, rim_my + arc_r)
        draw.arc(
            [a_x0, a_y0, a_x1, a_y1],
            start=angle_deg,
            end=180.0 - angle_deg,
            fill=line_col,
            width=lw,
        )

    # Baseline + sidelines down to active depth, then fading softly into bottom extension
    draw.line([(cx0, cy0), (cx1, cy0)], fill=line_col, width=int(2.2 * ss))
    draw.line([(cx0, cy0), (cx0, cy_active)], fill=line_col, width=int(2.2 * ss))
    draw.line([(cx1, cy0), (cx1, cy_active)], fill=line_col, width=int(2.2 * ss))
    draw.line([(cx0, cy_active), (cx0, ext_y1)], fill=(154, 161, 174, 70), width=lw)
    draw.line([(cx1, cy_active), (cx1, ext_y1)], fill=(154, 161, 174, 70), width=lw)
    # Subtle dashed boundary indicator at zoomed active half-court horizon (11.2m)
    dash_x = cx0
    while dash_x < cx1 - 8 * ss:
        nx = min(cx1, dash_x + 12 * ss)
        draw.line([(dash_x, cy_active), (nx, cy_active)], fill=(154, 161, 174, 75), width=lw)
        dash_x += 22 * ss

    # Backboard stanchion extending cleanly into baseline apron
    bb_y = max(0.8, rim_my - 0.375)
    bb_l = to_local(rim_mx - 0.9, bb_y)
    bb_r = to_local(rim_mx + 0.9, bb_y)
    stanchion_top = to_local(rim_mx, -1.05)
    bb_mid = to_local(rim_mx, bb_y)
    draw.line([stanchion_top, bb_mid], fill=(120, 128, 142, 220), width=int(3.2 * ss))
    draw.rectangle(
        [
            stanchion_top[0] - 10 * ss,
            stanchion_top[1] - 4 * ss,
            stanchion_top[0] + 10 * ss,
            stanchion_top[1] + 4 * ss,
        ],
        fill=(72, 78, 92, 240),
    )
    draw.line([bb_l, bb_r], fill=(246, 247, 249, 255), width=int(3.8 * ss))

    # Luminous Hardwood Orange rim
    rim_cx, rim_cy = to_local(rim_mx, rim_my)
    rim_r_px = 8.5 * ss
    draw.line(
        [(rim_cx, bb_mid[1]), (rim_cx, rim_cy - rim_r_px)],
        fill=(234, 88, 12, 240),
        width=int(2.4 * ss),
    )
    draw.ellipse(
        [rim_cx - rim_r_px * 1.45, rim_cy - rim_r_px * 1.45, rim_cx + rim_r_px * 1.45, rim_cy + rim_r_px * 1.45],
        fill=(234, 88, 12, 32),
    )
    draw.ellipse(
        [rim_cx - rim_r_px, rim_cy - rim_r_px, rim_cx + rim_r_px, rim_cy + rim_r_px],
        fill=(234, 88, 12, 55),
        outline=(251, 146, 60, 255),
        width=int(2.8 * ss),
    )

    return img.resize((aw, ah), Image.Resampling.LANCZOS)


def _render_base_chrome(court_img: Image.Image, court: CourtBox) -> Image.Image:
    """Pre-render calm 1080x1920 hairline chrome (strictly 2 panes in lower stage)."""
    base = Image.new("RGB", (OUT_W, OUT_H), BG_BASE)
    draw = ImageDraw.Draw(base, "RGBA")

    # Hero video surface (y: 0..880)
    draw.rectangle([0, 0, OUT_W, TOP_H], fill=BG_BASE)

    # Quiet single-line divider strip (y: 880..932)
    draw.rectangle([0, HEADER_Y, OUT_W, BOTTOM_Y], fill=SURFACE_ELEV)
    draw.line([(0, HEADER_Y), (OUT_W, HEADER_Y)], fill=HAIRLINE, width=1)
    draw.line([(0, BOTTOM_Y - 1), (OUT_W, BOTTOM_Y - 1)], fill=HAIRLINE, width=1)

    # Single 1px vertical hairline splitting Bottom-Left (0..540) and Bottom-Right (540..1080)
    draw.line([(SPLIT_X, BOTTOM_Y), (SPLIT_X, OUT_H)], fill=HAIRLINE, width=1)

    # Paste zoomed crisp 2D tactical half-court directly into left pane
    base.paste(court_img, (court.apron_x0, court.apron_y0))

    # Quiet 1px hairline above compact 2-line footer at bottom of right pane
    draw.line([(SPLIT_X, 1712), (OUT_W, 1712)], fill=HAIRLINE, width=1)

    return base


# ---------------------------------------------------------------------------
# Panel Drawing Routines
# ---------------------------------------------------------------------------

class SplitScreenCompositor:
    """Renders individual 1080x1920 frames and outro slides for AnalysisResult."""

    def __init__(
        self,
        result: AnalysisResult,
        focus_player_id: Optional[str] = None,
        src_size: Optional[tuple[int, int]] = None,
        duration_sec: Optional[float] = None,
    ) -> None:
        self.result = result
        self.fonts = FontManager()
        self.index = TelemetryIndex(result)
        self.focus_id = self.index.resolve_focus_player(focus_player_id)
        self.court = _build_court_box(result)
        self.court_img = _render_static_court(self.court)
        self.base_chrome = _render_base_chrome(self.court_img, self.court)

        sw = src_size[0] if src_size else int(result.calibration.image_width or 1280)
        sh = src_size[1] if src_size else int(result.calibration.image_height or 720)
        self._crop_window = _compute_smart_video_crop(result, sw, sh)

        # Resolve main video duration & precompute score-segmented progress milestones
        meta_dur = float(result.meta.duration_sec or 0.0)
        last_frame_t = float(self.index.times[-1]) if self.index.times else 0.0
        self.duration_sec = max(
            1e-3,
            float(duration_sec) if (duration_sec is not None and duration_sec > 0.0) else max(meta_dur, last_frame_t, 1.0),
        )
        self._score_milestones: list[tuple[float, bool, bool]] = self._build_score_milestones()
        self._score_segments: list[tuple[float, float]] = self._build_score_segments()

    def _build_score_milestones(self) -> list[tuple[float, bool, bool]]:
        """Collect sorted, deduplicated SCORE timestamps with (focus_involved, is_three_pt)."""
        assist_times_focus: list[float] = []
        if self.focus_id:
            assist_times_focus = [
                float(ev.t)
                for ev in self.index.events
                if ev.type.upper() == "ASSIST" and ev.player_id == self.focus_id
            ]

        milestones: list[tuple[float, bool, bool]] = []
        for ev in self.index.events:
            if ev.type.upper() != "SCORE":
                continue
            ts = float(ev.t)
            if not (0.0 < ts < self.duration_sec):
                continue
            focus_hit = False
            if self.focus_id:
                if ev.player_id == self.focus_id:
                    focus_hit = True
                elif any(abs(at - ts) <= 0.25 for at in assist_times_focus):
                    focus_hit = True
            is_three_pt = int(ev.points) >= 3
            if milestones and (ts - milestones[-1][0]) < 0.15:
                prev_t, prev_focus, prev_three = milestones[-1]
                milestones[-1] = (prev_t, prev_focus or focus_hit, prev_three or is_three_pt)
            else:
                milestones.append((ts, focus_hit, is_three_pt))
        return milestones

    def _build_score_segments(self) -> list[tuple[float, float]]:
        """Partition [0.0, duration_sec] by sorted SCORE timestamps."""
        bounds = [0.0] + [ts for ts, _, _ in self._score_milestones] + [self.duration_sec]
        return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]

    def _player_name(self, pid: str) -> str:
        p = self.index.players_by_id.get(pid)
        return p.name if p else pid

    def _player_rgb(self, pid: str) -> tuple[int, int, int]:
        return self.index.player_colors.get(pid, ACCENT_ORANGE_HI)

    def _fit_hero_video_frame(
        self, bgr_frame: np.ndarray
    ) -> tuple[Image.Image, VideoCropWindow]:
        """Apply fixed aspect-preserving court-centered crop into 1080x880."""
        sh, sw = bgr_frame.shape[:2]
        if sw != self._crop_window.src_w or sh != self._crop_window.src_h:
            self._crop_window = _compute_smart_video_crop(self.result, sw, sh)
        cw = self._crop_window
        cropped = bgr_frame[cw.crop_y0 : cw.crop_y0 + cw.crop_h, cw.crop_x0 : cw.crop_x0 + cw.crop_w]
        resized = cv2.resize(cropped, (OUT_W, TOP_H), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), cw

    # ----- Zone 1: #1 Hero Real Basketball Video (1080 x 880) -----

    def _draw_top_panel(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        bgr_frame: Optional[np.ndarray],
        state: InterpolatedState,
        t: float,
    ) -> None:
        if bgr_frame is not None:
            vid_img, cw = self._fit_hero_video_frame(bgr_frame)
            canvas.paste(vid_img, (0, 0))
        else:
            cw = self._crop_window

        # Focused player AR halo ring around feet + clean editorial name tag
        if self.focus_id and self.focus_id in state.players:
            ps = state.players[self.focus_id]
            p_rgb = self._player_rgb(self.focus_id)
            x1 = cw.vx0 + ps.bbox[0] * cw.vw
            y1 = cw.vy0 + ps.bbox[1] * cw.vh
            x2 = cw.vx0 + ps.bbox[2] * cw.vw
            y2 = cw.vy0 + ps.bbox[3] * cw.vh

            if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0 and x2 > 0 and x1 < OUT_W and y2 > 0 and y1 < TOP_H:
                cx = _clamp((x1 + x2) * 0.5, 16.0, float(OUT_W) - 16.0)
                bw = max(32.0, x2 - x1)
                foot_y = _clamp(y2, 12.0, float(TOP_H) - 10.0)
                pulse = 1.0 + 0.06 * math.sin(t * 6.0)
                rx = _clamp(bw * 0.58 * pulse, 24.0, 80.0)
                ry = _clamp(rx * 0.34, 10.0, 28.0)

                draw.ellipse(
                    [cx - rx * 1.30, foot_y - ry * 1.30, cx + rx * 1.30, foot_y + ry * 1.30],
                    fill=_rgba(p_rgb, 30),
                    outline=_rgba(p_rgb, 100),
                    width=2,
                )
                draw.ellipse(
                    [cx - rx, foot_y - ry, cx + rx, foot_y + ry],
                    fill=_rgba(p_rgb, 60),
                    outline=_rgba(p_rgb, 240),
                    width=4,
                )
                draw.ellipse(
                    [cx - rx * 0.62, foot_y - ry * 0.62, cx + rx * 0.62, foot_y + ry * 0.62],
                    outline=(255, 255, 255, 210),
                    width=2,
                )

                label = self._player_name(self.focus_id)
                f_tag = self.fonts.get(21, bold=True)
                tb = draw.textbbox((0, 0), label, font=f_tag)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                pw = tw + 30
                ph = 34
                px0 = _clamp(cx - pw * 0.5, 14.0, float(OUT_W) - pw - 14.0)
                py0 = _clamp(y1 - ph - 12.0, 14.0, float(TOP_H) - ph - 18.0)
                draw.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(13, 14, 17, 224))
                draw.rectangle([px0, py0, px0 + 3, py0 + ph], fill=_rgba(p_rgb, 255))
                draw.text(
                    (px0 + 14 - tb[0], py0 + (ph - th) / 2 - tb[1]),
                    label,
                    font=f_tag,
                    fill=TEXT_PRIMARY,
                )
                tip_x = _clamp(cx, px0 + 10, px0 + pw - 10)
                draw.polygon(
                    [(tip_x - 5, py0 + ph), (tip_x + 5, py0 + ph), (tip_x, py0 + ph + 6)],
                    fill=_rgba(p_rgb, 235),
                )

        # Single clean top event banner (auto-avoids rim if rim projects into top-right)
        toasts = self.index.active_toasts(t)
        if not toasts:
            return
        place_left = bool(
            cw.rim_out_xy is not None and cw.rim_out_xy[0] > 640.0 and cw.rim_out_xy[1] < 175.0
        )
        toast_y = 20
        f_tag_b = self.fonts.get(23, bold=True)
        f_name_b = self.fonts.get(23, bold=False)
        for ev, alpha in toasts:
            if alpha <= 0.02:
                continue
            tag, accent = _event_style(ev)
            pname = self._player_name(ev.player_id)
            tag_w, _ = _text_size(draw, tag, f_tag_b)
            name_w, _ = _text_size(draw, pname, f_name_b)
            banner_w = min(520, 22 + tag_w + 16 + name_w + 22)
            banner_h = 48
            tx0 = 22 if place_left else (OUT_W - 22 - banner_w)
            a_bg = int(224 * alpha)
            a_fg = int(255 * alpha)

            draw.rectangle([tx0, toast_y, tx0 + banner_w, toast_y + banner_h], fill=(13, 14, 17, a_bg))
            draw.rectangle([tx0, toast_y, tx0 + 3, toast_y + banner_h], fill=_rgba(accent, a_fg))
            cy = toast_y + banner_h / 2
            _draw_left_mid_text(draw, tx0 + 18, cy, tag, f_tag_b, _rgba(accent, a_fg))
            _draw_left_mid_text(
                draw,
                tx0 + 18 + tag_w + 16,
                cy,
                _truncate_text(draw, pname, f_name_b, banner_w - tag_w - 50),
                f_name_b,
                _rgba(TEXT_PRIMARY, a_fg),
            )
            toast_y += banner_h + 8

    # ----- Zone 2: Quiet Single-Line Divider Strip (1080 x 52, y=880..932) -----

    def _draw_status_header(
        self,
        draw: ImageDraw.ImageDraw,
        game: GameSegment,
        t: float,
    ) -> None:
        # Nudged +2px downward to leave crisp breathing room below the 6px divider progress rail
        cy = HEADER_Y + HEADER_H / 2 + 2

        draw.rectangle([22, HEADER_Y + 16, 25, HEADER_Y + HEADER_H - 12], fill=ACCENT_ORANGE)
        f_game = self.fonts.get(22, bold=True)
        game_txt = f"第 {game.index} 场"
        _draw_left_mid_text(draw, 36, cy, game_txt, f_game, TEXT_PRIMARY)
        gw, _ = _text_size(draw, game_txt, f_game)

        sep_x = 36 + gw + 16
        draw.line([(sep_x, HEADER_Y + 18), (sep_x, HEADER_Y + HEADER_H - 14)], fill=HAIRLINE_STRONG, width=1)

        f_clock = self.fonts.get(22, bold=True)
        f_dur = self.fonts.get(19, bold=False)
        t_cur = _format_mmss(t)
        t_dur = f" / {_format_mmss(self.duration_sec)}"
        _draw_left_mid_text(draw, sep_x + 16, cy, t_cur, f_clock, TEXT_PRIMARY)
        cw, _ = _text_size(draw, t_cur, f_clock)
        _draw_left_mid_text(draw, sep_x + 16 + cw, cy + 1, t_dur, f_dur, TEXT_SECONDARY)

        f_meta = self.fonts.get(19, bold=False)
        f_mode = self.fonts.get(19, bold=True)
        rule_txt = _scoring_rule_label(self.result.meta.scoring_rule)
        rw, _ = _text_size(draw, rule_txt, f_meta)
        _draw_right_mid_text(draw, OUT_W - 24, cy, rule_txt, f_meta, TEXT_SECONDARY)

        rsep_x = OUT_W - 24 - rw - 16
        draw.line([(rsep_x, HEADER_Y + 18), (rsep_x, HEADER_Y + HEADER_H - 14)], fill=HAIRLINE_STRONG, width=1)

        if self.focus_id:
            p_rgb = self._player_rgb(self.focus_id)
            mode_txt = f"聚焦 · {self._player_name(self.focus_id)}"
            mw, _ = _text_size(draw, mode_txt, f_mode)
            _draw_right_mid_text(draw, rsep_x - 16, cy, mode_txt, f_mode, TEXT_PRIMARY)
            dot_cx = rsep_x - 16 - mw - 14
            draw.ellipse([dot_cx - 4, cy - 4, dot_cx + 4, cy + 4], fill=p_rgb)
        else:
            mode_txt = "全局视角"
            _draw_right_mid_text(draw, rsep_x - 16, cy, mode_txt, f_mode, TEXT_SECONDARY)

    def _draw_divider_progress_bar(
        self,
        draw: ImageDraw.ImageDraw,
        t: float,
    ) -> None:
        """Draw score-segmented timeline rail + spinning bouncing basketball on y = HEADER_Y."""
        y_rail = float(HEADER_Y)
        bar_x0 = 24.0
        bar_x1 = float(OUT_W - 24)
        bar_w = bar_x1 - bar_x0
        dur = max(1e-3, self.duration_sec)
        t_clamped = _clamp(t, 0.0, dur)
        cur_x = bar_x0 + (t_clamped / dur) * bar_w

        # Full-width subtle obsidian backing band so segmented rail pops off video floor
        draw.rectangle([0, y_rail - 4, OUT_W, y_rail + 4], fill=(13, 14, 17, 215))

        # 1) Score-segmented chapters with crisp 3px dark gaps between made baskets
        segments = self._score_segments or [(0.0, dur)]
        n_segs = len(segments)
        for idx, (seg_a, seg_b) in enumerate(segments):
            raw_x0 = bar_x0 + (seg_a / dur) * bar_w
            raw_x1 = bar_x0 + (seg_b / dur) * bar_w
            sx0 = raw_x0 + (1.5 if idx > 0 else 0.0)
            sx1 = raw_x1 - (1.5 if idx < n_segs - 1 else 0.0)
            if sx1 < sx0 + 2.0:
                sx1 = min(bar_x1, sx0 + 2.0)

            is_active = (seg_a <= t_clamped < seg_b) or (idx == n_segs - 1 and t_clamped >= seg_a)
            unplayed_col = (78, 86, 104, 235) if is_active else (56, 62, 76, 225)
            draw.rounded_rectangle(
                [sx0, y_rail - 3.0, sx1, y_rail + 3.0],
                radius=2,
                fill=unplayed_col,
            )

            if cur_x > sx0 + 0.5:
                px1 = min(sx1, cur_x)
                played_col = (251, 146, 60, 255) if is_active else (234, 88, 12, 245)
                if px1 - sx0 >= 4.0:
                    draw.rounded_rectangle(
                        [sx0, y_rail - 3.0, px1, y_rail + 3.0],
                        radius=2,
                        fill=played_col,
                    )
                else:
                    draw.rectangle([sx0, y_rail - 3.0, px1, y_rail + 3.0], fill=played_col)

        # 2) Score milestone pips (diamond for 3PT, circle for 2PT/1PT) & celebration pulses
        celebration_boost = 0.0
        for t_score, is_focus, is_three_pt in self._score_milestones:
            x_cut = bar_x0 + (t_score / dur) * bar_w
            dt_score = t - t_score
            passed = t_clamped >= t_score

            # Expanding celebration pulse ring on score impact (0..0.55s)
            if 0.0 <= dt_score <= 0.55:
                prog = dt_score / 0.55
                pr = 6.0 + 14.0 * prog
                pa = int(230 * (1.0 - prog))
                pulse_rgb = (251, 191, 36) if (is_three_pt or is_focus) else ACCENT_ORANGE_HI
                draw.ellipse(
                    [x_cut - pr, y_rail - pr, x_cut + pr, y_rail + pr],
                    outline=_rgba(pulse_rgb, pa),
                    width=2,
                )
            if 0.0 <= dt_score <= 0.45:
                local_boost = 1.0 - abs((dt_score / 0.45) - 0.5) * 2.0
                celebration_boost = max(celebration_boost, _clamp(local_boost, 0.0, 1.0))

            if is_three_pt:
                # Crisp 4-point gold diamond for 3-pointers
                d_out = 6.0
                d_in = 5.0
                draw.polygon(
                    [
                        (x_cut, y_rail - d_out),
                        (x_cut + d_out, y_rail),
                        (x_cut, y_rail + d_out),
                        (x_cut - d_out, y_rail),
                    ],
                    fill=(13, 14, 17, 215),
                )
                dia_col = (251, 191, 36, 255) if passed else (251, 191, 36, 200)
                draw.polygon(
                    [
                        (x_cut, y_rail - d_in),
                        (x_cut + d_in, y_rail),
                        (x_cut, y_rail + d_in),
                        (x_cut - d_in, y_rail),
                    ],
                    fill=dia_col,
                )
                if passed:
                    draw.ellipse(
                        [x_cut - 1.5, y_rail - 1.5, x_cut + 1.5, y_rail + 1.5],
                        fill=(255, 255, 255, 245),
                    )
            elif passed:
                pip_r = 4.0
                pip_col = (251, 191, 36, 255) if is_focus else (251, 146, 60, 255)
                draw.ellipse(
                    [x_cut - pip_r - 1.0, y_rail - pip_r - 1.0, x_cut + pip_r + 1.0, y_rail + pip_r + 1.0],
                    fill=(13, 14, 17, 210),
                )
                draw.ellipse(
                    [x_cut - pip_r, y_rail - pip_r, x_cut + pip_r, y_rail + pip_r],
                    fill=pip_col,
                )
                draw.ellipse(
                    [x_cut - 1.5, y_rail - 1.5, x_cut + 1.5, y_rail + 1.5],
                    fill=(255, 255, 255, 245),
                )
            else:
                pip_r = 3.5
                pip_col = (251, 191, 36, 235) if is_focus else (200, 206, 218, 200)
                draw.ellipse(
                    [x_cut - pip_r - 0.8, y_rail - pip_r - 0.8, x_cut + pip_r + 0.8, y_rail + pip_r + 0.8],
                    fill=(13, 14, 17, 185),
                )
                draw.ellipse(
                    [x_cut - pip_r, y_rail - pip_r, x_cut + pip_r, y_rail + pip_r],
                    fill=pip_col,
                )

        # 3) Physics-animated bouncing & spinning basketball playhead at cur_x
        u = (max(0.0, t) * 1.65) % 1.0
        bounce_norm = 4.0 * u * (1.0 - u)
        peak_h = 22.0 + 8.0 * celebration_boost

        base_r = 12.0
        if bounce_norm < 0.14:
            squash = 1.0 - (bounce_norm / 0.14)
            rx = base_r * (1.0 + 0.14 * squash)
            ry = base_r * (1.0 - 0.14 * squash)
        else:
            rx = base_r
            ry = base_r

        ball_cx = cur_x
        ball_cy = y_rail - 3.0 - ry - bounce_norm * peak_h

        # Contact shadow ellipse planted directly on (cur_x, y_rail)
        sh_alpha = int(round(170.0 * (1.0 - bounce_norm) + 55.0 * bounce_norm))
        sh_rx = rx * (1.15 * (1.0 - bounce_norm) + 0.55 * bounce_norm)
        sh_ry = 2.8 * (1.0 - 0.35 * bounce_norm)
        draw.ellipse(
            [ball_cx - sh_rx, y_rail - sh_ry, ball_cx + sh_rx, y_rail + sh_ry],
            fill=(5, 6, 8, sh_alpha),
        )

        # Soft warm outer glow halo
        draw.ellipse(
            [ball_cx - rx * 1.42, ball_cy - ry * 1.42, ball_cx + rx * 1.42, ball_cy + ry * 1.42],
            fill=(234, 88, 12, 46),
        )

        # Hardwood-orange basketball body with 3D shading
        draw.ellipse(
            [ball_cx - rx, ball_cy - ry, ball_cx + rx, ball_cy + ry],
            fill=(234, 88, 12, 255),
        )
        # Upper-left highlight crescent (3D lighting)
        draw.ellipse(
            [ball_cx - rx * 0.72, ball_cy - ry * 0.72, ball_cx + rx * 0.20, ball_cy + ry * 0.20],
            fill=(253, 186, 116, 155),
        )
        draw.ellipse(
            [ball_cx - rx * 0.54, ball_cy - ry * 0.54, ball_cx - rx * 0.12, ball_cy - ry * 0.12],
            fill=(255, 237, 213, 175),
        )

        # Rotating basketball seam lines (angle = t * 4.5 rad) clipped cleanly inside sphere
        angle = t * 4.5
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        seam_col = (55, 22, 8, 220)

        def _rot_pt(ux: float, uy: float) -> tuple[float, float]:
            gx = ux * cos_a - uy * sin_a
            gy = ux * sin_a + uy * cos_a
            return (ball_cx + gx * rx * 0.94, ball_cy + gy * ry * 0.94)

        # Equator & perpendicular meridian
        draw.line([_rot_pt(-0.96, 0.0), _rot_pt(0.96, 0.0)], fill=seam_col, width=1)
        draw.line([_rot_pt(0.0, -0.96), _rot_pt(0.0, 0.96)], fill=seam_col, width=1)

        # Left & right curved side ribs
        for side in (-1.0, 1.0):
            rib_pts: list[tuple[float, float]] = []
            for k in range(9):
                uy = -0.78 + (1.56 * k / 8.0)
                ux = side * (0.42 + 0.22 * (1.0 - (uy / 0.78) ** 2))
                r_sq = ux * ux + uy * uy
                if r_sq > 0.92 * 0.92:
                    s_lim = 0.92 / math.sqrt(r_sq)
                    ux *= s_lim
                    uy *= s_lim
                rib_pts.append(_rot_pt(ux, uy))
            draw.line(rib_pts, fill=seam_col, width=1)

        # Crisp outer leather rim outline
        draw.ellipse(
            [ball_cx - rx, ball_cy - ry, ball_cx + rx, ball_cy + ry],
            outline=(55, 22, 8, 255),
            width=2,
        )

    # ----- Zone 3: Bottom-Left Pure 2D Tactical Half-Court (0..540) -----

    def _draw_tactical_panel(
        self,
        draw: ImageDraw.ImageDraw,
        state: InterpolatedState,
        game: GameSegment,
        t: float,
    ) -> None:
        # Clean section header (y: 954..994)
        _draw_left_mid_text(draw, 24, 974, "2D 战术半场", self.fonts.get(22, bold=True), TEXT_PRIMARY)
        _draw_right_mid_text(
            draw,
            SPLIT_X - 24,
            974,
            f"{len(state.players) or len(game.roster)} 人在场",
            self.fonts.get(17, bold=False),
            TEXT_DIM,
        )

        # 1) Historical Shot Markers for current game (gold double-ring for 3PT, clean orange for 2PT)
        shots = self.index.shots_in_game_at(t, game.game_id)
        for sev in shots:
            if not sev.shot_xy or len(sev.shot_xy) < 2:
                continue
            sx, sy = self.court.norm_to_px(sev.shot_xy[0], sev.shot_xy[1])
            if sev.type.upper() == "SCORE":
                if int(sev.points) >= 3:
                    gold = (251, 191, 36)
                    draw.ellipse(
                        [sx - 12, sy - 12, sx + 12, sy + 12],
                        outline=_rgba(gold, 235),
                        width=2,
                    )
                    draw.ellipse(
                        [sx - 8, sy - 8, sx + 8, sy + 8],
                        fill=_rgba(gold, 230),
                        outline=(255, 255, 255, 215),
                        width=1,
                    )
                else:
                    draw.ellipse(
                        [sx - 6, sy - 6, sx + 6, sy + 6],
                        fill=_rgba(SEM_SCORE, 65),
                        outline=_rgba(SEM_SCORE, 225),
                        width=2,
                    )
            else:
                r = 5
                draw.line([(sx - r, sy - r), (sx + r, sy + r)], fill=_rgba(SEM_MISS, 180), width=2)
                draw.line([(sx - r, sy + r), (sx + r, sy - r)], fill=_rgba(SEM_MISS, 180), width=2)

        # 2) Rim Ripple Effect on Score (emerald) or Miss (hardwood orange)
        rim_x, rim_y = self.court.norm_to_px(self.court.rim_norm[0], self.court.rim_norm[1])
        for rt, kind in self.index.rim_ripples:
            dt = t - rt
            if -0.05 <= dt <= 1.25:
                prog = _clamp((dt + 0.05) / 1.30, 0.0, 1.0)
                ripple_col = SEM_ASSIST if kind == "SCORE" else ACCENT_ORANGE_HI
                r1 = 10 + prog * 44
                a1 = int(230 * (1.0 - prog))
                draw.ellipse(
                    [rim_x - r1, rim_y - r1, rim_x + r1, rim_y + r1],
                    outline=_rgba(ripple_col, a1),
                    width=4,
                )
                if prog > 0.18:
                    p2 = (prog - 0.18) / 0.82
                    r2 = 8 + p2 * 30
                    a2 = int(175 * (1.0 - p2))
                    draw.ellipse(
                        [rim_x - r2, rim_y - r2, rim_x + r2, rim_y + r2],
                        fill=_rgba(ripple_col, int(a2 * 0.22)),
                        outline=_rgba(ripple_col, a2),
                        width=2,
                    )

        # 3) Focus Player 2.5s Fading Movement Trail
        if self.focus_id:
            trail = self.index.player_trail(self.focus_id, t, window_sec=2.5)
            if len(trail) >= 2:
                for i in range(1, len(trail)):
                    t0_pt, x0_n, y0_n = trail[i - 1]
                    t1_pt, x1_n, y1_n = trail[i]
                    if t1_pt - t0_pt > 0.4 or math.hypot(x1_n - x0_n, y1_n - y0_n) > 0.22:
                        continue
                    age = max(0.0, t - t1_pt)
                    fade = _clamp(1.0 - age / 2.5, 0.0, 1.0)
                    p0 = self.court.norm_to_px(x0_n, y0_n)
                    p1 = self.court.norm_to_px(x1_n, y1_n)
                    width = max(2, int(round(2 + 6 * fade)))
                    draw.line([p0, p1], fill=_rgba(ACCENT_ORANGE_HI, int(210 * fade * fade)), width=width)

        # 4) Dashed Flight Arc when Ball is visibly in PASS or SHOT
        if state.ball is not None and state.ball.state.upper() in ("PASS", "SHOT"):
            arc_pts = self.index.ball_flight_arc(t)
            if len(arc_pts) >= 2:
                arc_col = ACCENT_ORANGE_HI if state.ball.state.upper() == "SHOT" else SEM_REBOUND
                screen_pts = [
                    (
                        self.court.norm_to_px(ax, ay)[0],
                        self.court.norm_to_px(ax, ay)[1] - ah * 26.0,
                    )
                    for ax, ay, ah in arc_pts
                ]
                for i in range(0, len(screen_pts) - 1, 2):
                    draw.line(
                        [screen_pts[i], screen_pts[i + 1]],
                        fill=_rgba(arc_col, 215),
                        width=3,
                    )

        # 5) Calm Player Tokens: muted off-ball, bright ring on ball handler, bold orange on focus
        ball_owner = state.ball.owner if state.ball is not None else None
        ordered_pids = sorted(
            state.players.keys(),
            key=lambda pid: (
                2 if pid == self.focus_id else (1 if pid == ball_owner else 0),
                pid,
            ),
        )
        f_tok = self.fonts.get(15, bold=True)
        f_tag = self.fonts.get(14, bold=True)

        for pid in ordered_pids:
            ps = state.players[pid]
            px, py = self.court.norm_to_px(ps.x, ps.y)
            p_rgb = self._player_rgb(pid)
            is_focus = pid == self.focus_id
            is_owner = pid == ball_owner
            is_active = is_focus or is_owner

            radius = 21 if is_focus else (18 if is_owner else 16)
            # Off-ball tokens stay calm & muted so the eye tracks ball handler / focus effortlessly
            fill_rgb = p_rgb if is_active else _blend_rgb(p_rgb, (34, 38, 48), 0.56)
            alpha_main = 255 if is_active else 205

            if is_focus:
                pulse_r = radius + 8 + 2.2 * math.sin(t * 6.0)
                draw.ellipse(
                    [px - pulse_r, py - pulse_r, px + pulse_r, py + pulse_r],
                    fill=_rgba(ACCENT_ORANGE, 48),
                    outline=_rgba(ACCENT_ORANGE_HI, 245),
                    width=3,
                )
            elif is_owner:
                own_r = radius + 6
                draw.ellipse(
                    [px - own_r, py - own_r, px + own_r, py + own_r],
                    fill=_rgba(TEXT_PRIMARY, 24),
                    outline=_rgba(TEXT_PRIMARY, 225),
                    width=2,
                )

            # Soft drop shadow
            draw.ellipse(
                [px - radius + 1, py - radius + 4, px + radius + 1, py + radius + 4],
                fill=(4, 5, 8, 115 if is_active else 70),
            )

            # Player circle token
            draw.ellipse(
                [px - radius, py - radius, px + radius, py + radius],
                fill=_rgba(fill_rgb, alpha_main),
                outline=(246, 247, 249, 245 if is_active else 115),
                width=3 if is_focus else (2 if is_owner else 1),
            )

            short_id = pid.upper().lstrip("P") if pid.lower().startswith("p") else pid[:2].upper()
            _draw_centered_text(
                draw,
                px,
                py,
                short_id[:2],
                f_tok,
                (255, 255, 255, 255 if is_active else 195),
            )

            # Clean name label below token
            pname = self._player_name(pid)
            nw, nh = _text_size(draw, pname, f_tag)
            npw = nw + 10
            nph = nh + 5
            ny0 = py + radius + 4
            if ny0 + nph > self.court.apron_y1 - 8:
                ny0 = py - radius - nph - 4
            draw.rectangle(
                [px - npw / 2, ny0, px + npw / 2, ny0 + nph],
                fill=(13, 14, 17, 205 if is_active else 145),
            )
            _draw_centered_text(
                draw,
                px,
                ny0 + nph / 2,
                pname,
                f_tag,
                (246, 247, 249, 255 if is_active else 175),
            )

        # 6) Animated Basketball — ONLY drawn when ball is present (zero ghost ball)
        if state.ball is not None:
            bx_floor, by_floor = self.court.norm_to_px(state.ball.x, state.ball.y)
            h_clamped = _clamp(state.ball.h, 0.0, 1.3)
            sh_r = max(5.5, 9.5 - 2.0 * h_clamped)
            sh_x = bx_floor + 3.0 + 7.0 * h_clamped
            sh_y = by_floor + 4.0 + 8.0 * h_clamped
            sh_alpha = int(130 * (1.0 - 0.45 * min(1.0, h_clamped)))
            draw.ellipse(
                [sh_x - sh_r, sh_y - sh_r * 0.7, sh_x + sh_r, sh_y + sh_r * 0.7],
                fill=(4, 5, 8, sh_alpha),
            )

            ball_x = bx_floor
            ball_y = by_floor - h_clamped * 26.0
            br = 9.5 + 4.8 * min(1.15, h_clamped)
            draw.ellipse(
                [ball_x - br, ball_y - br, ball_x + br, ball_y + br],
                fill=(234, 88, 12, 255),
                outline=(124, 45, 18, 255),
                width=2,
            )
            draw.ellipse(
                [ball_x - br * 0.55, ball_y - br * 0.55, ball_x - br * 0.1, ball_y - br * 0.1],
                fill=(254, 215, 170, 195),
            )
            seam_col = (92, 34, 12, 215)
            draw.line([(ball_x - br + 1, ball_y), (ball_x + br - 1, ball_y)], fill=seam_col, width=1)
            draw.line([(ball_x, ball_y - br + 1), (ball_x, ball_y + br - 1)], fill=seam_col, width=1)
            draw.arc(
                [ball_x - br * 0.9, ball_y - br * 0.8, ball_x + br * 0.2, ball_y + br * 0.8],
                start=295,
                end=65,
                fill=seam_col,
                width=1,
            )

        # 7) Quiet single-line bottom caption (y=1866)
        cap_y = 1866
        f_cap = self.fonts.get(18, bold=False)
        if state.ball is not None:
            b_label, b_col = _ball_state_label(state.ball.state)
            cap_txt = f"{b_label} · {self._player_name(state.ball.owner)}" if state.ball.owner else b_label
        else:
            b_label, b_col = ("比赛进行", TEXT_DIM)
            cap_txt = b_label
        draw.ellipse([24, cap_y - 4, 32, cap_y + 4], fill=b_col)
        _draw_left_mid_text(draw, 42, cap_y, _truncate_text(draw, cap_txt, f_cap, 265), f_cap, TEXT_SECONDARY)

        # Quiet shot legend on right end of caption line (3PT gold / 2PT orange / Miss coral)
        f_leg = self.fonts.get(15, bold=False)
        lx0 = SPLIT_X - 214
        draw.ellipse([lx0, cap_y - 5, lx0 + 10, cap_y + 5], fill=(251, 191, 36), outline=(251, 191, 36), width=1)
        _draw_left_mid_text(draw, lx0 + 15, cap_y, "三分", f_leg, TEXT_DIM)
        lx1 = SPLIT_X - 144
        draw.ellipse([lx1, cap_y - 5, lx1 + 10, cap_y + 5], outline=SEM_SCORE, width=2)
        _draw_left_mid_text(draw, lx1 + 15, cap_y, "两分", f_leg, TEXT_DIM)
        lx2 = SPLIT_X - 72
        draw.line([(lx2, cap_y - 4), (lx2 + 8, cap_y + 4)], fill=SEM_MISS, width=2)
        draw.line([(lx2, cap_y + 4), (lx2 + 8, cap_y - 4)], fill=SEM_MISS, width=2)
        _draw_left_mid_text(draw, lx2 + 13, cap_y, "打铁", f_leg, TEXT_DIM)

    # ----- Zone 4: Bottom-Right ONE Clean Live Stats Table + 2-Line Footer (540..1080) -----

    def _draw_stats_panel(
        self,
        draw: ImageDraw.ImageDraw,
        game: GameSegment,
        game_stats: dict[str, PlayerStats],
        total_stats: dict[str, PlayerStats],
        recent_ev_by_player: dict[str, GameEvent],
        recent_events: list[GameEvent],
    ) -> None:
        x0 = SPLIT_X + 24
        x1 = OUT_W - 24

        # In Focus mode only: compact 1-row focus summary strip above table (zero leader card in Global mode)
        if self.focus_id:
            pid = self.focus_id
            p_rgb = self._player_rgb(pid)
            pname = self._player_name(pid)
            g_st = game_stats.get(pid, PlayerStats(player_id=pid))
            t_st = total_stats.get(pid, PlayerStats(player_id=pid))

            draw.rectangle([SPLIT_X + 1, BOTTOM_Y, OUT_W, 1028], fill=SURFACE_ELEV)
            draw.rectangle([SPLIT_X + 1, BOTTOM_Y, SPLIT_X + 4, 1028], fill=p_rgb)
            draw.line([(SPLIT_X, 1028), (OUT_W, 1028)], fill=HAIRLINE, width=1)

            draw.ellipse([x0, 956, x0 + 12, 968], fill=p_rgb)
            _draw_left_mid_text(
                draw,
                x0 + 22,
                962,
                _truncate_text(draw, pname, self.fonts.get(23, bold=True), 180),
                self.fonts.get(23, bold=True),
                TEXT_PRIMARY,
            )
            cur_line = f"{g_st.points}分  {g_st.rebounds}板  {g_st.assists}助"
            _draw_right_mid_text(
                draw, x1, 962, cur_line, self.fonts.get(22, bold=True), ACCENT_ORANGE_HI
            )

            _draw_left_mid_text(
                draw, x0 + 22, 1002, f"聚焦 · 第 {game.index} 场", self.fonts.get(16, bold=False), TEXT_SECONDARY
            )
            cum_line = f"累计 {t_st.points}分 {t_st.rebounds}板 {t_st.assists}助"
            _draw_right_mid_text(
                draw, x1, 1002, cum_line, self.fonts.get(16, bold=False), TEXT_SECONDARY
            )
            table_top = 1054
        else:
            table_top = 974

        # Single spacious Live Stats Table (table_top .. 1700)
        f_title = self.fonts.get(22, bold=True)
        f_sub = self.fonts.get(17, bold=False)
        f_col = self.fonts.get(16, bold=False)
        f_row = self.fonts.get(21, bold=True)
        f_num = self.fonts.get(25, bold=True)
        f_delta = self.fonts.get(16, bold=True)

        _draw_left_mid_text(draw, x0, table_top, "实时技术统计", f_title, TEXT_PRIMARY)
        _draw_right_mid_text(draw, x1, table_top, f"第 {game.index} 场", f_sub, TEXT_SECONDARY)

        col_cy = table_top + 46
        col_pts_x = 876
        col_reb_x = 954
        col_ast_x = 1032
        _draw_left_mid_text(draw, x0, col_cy, "球员", f_col, TEXT_DIM)
        _draw_centered_text(draw, col_pts_x, col_cy, "分", f_col, TEXT_DIM)
        _draw_centered_text(draw, col_reb_x, col_cy, "板", f_col, TEXT_DIM)
        _draw_centered_text(draw, col_ast_x, col_cy, "助", f_col, TEXT_DIM)
        hdr_line_y = col_cy + 22
        draw.line([(x0, hdr_line_y), (x1, hdr_line_y)], fill=HAIRLINE_STRONG, width=1)

        roster_order = {pid: idx for idx, pid in enumerate(game.roster)}
        player_order = self.index.player_order
        rows = sorted(
            game_stats.values(),
            key=lambda s: (
                -s.points,
                -s.rebounds,
                -s.assists,
                player_order.get(s.player_id, 999),
                roster_order.get(s.player_id, 999),
                s.player_id,
            ),
        )
        max_rows = min(8, len(rows))
        avail_h = max(120, 1704 - (hdr_line_y + 4))
        row_h = min(78, max(54, avail_h // max(1, max_rows)))
        y_cur = hdr_line_y + 4

        for st in rows[:max_rows]:
            pid = st.player_id
            p_rgb = self._player_rgb(pid)
            is_focus = pid == self.focus_id
            recent_ev = recent_ev_by_player.get(pid)

            if is_focus:
                draw.rectangle([SPLIT_X + 1, y_cur, OUT_W, y_cur + row_h], fill=SURFACE_ROW_HL)
                draw.rectangle([SPLIT_X + 1, y_cur, SPLIT_X + 4, y_cur + row_h], fill=p_rgb)
            elif recent_ev is not None:
                draw.rectangle([SPLIT_X + 1, y_cur, OUT_W, y_cur + row_h], fill=SURFACE_ROW_HL)
                draw.rectangle([SPLIT_X + 1, y_cur, SPLIT_X + 4, y_cur + row_h], fill=ACCENT_ORANGE)

            rmid = y_cur + row_h / 2
            draw.ellipse([x0, rmid - 5, x0 + 10, rmid + 5], fill=p_rgb)

            name_display = self._player_name(pid)
            max_name_w = 216 if recent_ev is None else 166
            _draw_left_mid_text(
                draw,
                x0 + 20,
                rmid,
                _truncate_text(draw, name_display, f_row, max_name_w),
                f_row,
                TEXT_PRIMARY,
            )

            if recent_ev is not None:
                _, ev_col = _event_style(recent_ev)
                delta = (
                    f"+{recent_ev.points}"
                    if recent_ev.type.upper() == "SCORE"
                    else ("+1板" if recent_ev.type.upper() == "REBOUND" else "+1助")
                )
                _draw_right_mid_text(draw, 836, rmid, delta, f_delta, ev_col)

            _draw_centered_text(
                draw, col_pts_x, rmid, str(st.points), f_num, ACCENT_ORANGE_HI if st.points > 0 else TEXT_DIM
            )
            _draw_centered_text(
                draw, col_reb_x, rmid, str(st.rebounds), f_num, TEXT_PRIMARY if st.rebounds > 0 else TEXT_DIM
            )
            _draw_centered_text(
                draw, col_ast_x, rmid, str(st.assists), f_num, TEXT_PRIMARY if st.assists > 0 else TEXT_DIM
            )

            draw.line([(x0, y_cur + row_h), (x1, y_cur + row_h)], fill=HAIRLINE, width=1)
            y_cur += row_h

        # Compact 2-line 最新记录 footer (y: 1712..1910)
        self._draw_latest_footer(draw, recent_events[:2])

    def _draw_latest_footer(
        self, draw: ImageDraw.ImageDraw, latest_events: list[GameEvent]
    ) -> None:
        x0 = SPLIT_X + 24
        x1 = OUT_W - 24
        f_hdr = self.fonts.get(17, bold=True)
        f_ts = self.fonts.get(15, bold=False)
        f_tag = self.fonts.get(15, bold=True)
        f_body = self.fonts.get(18, bold=False)

        _draw_left_mid_text(draw, x0, 1738, "最新记录", f_hdr, TEXT_SECONDARY)

        if not latest_events:
            _draw_left_mid_text(draw, x0, 1784, "等待首个技术统计事件", f_body, TEXT_DIM)
            return

        y_cur = 1762
        row_h = 66
        for idx, ev in enumerate(latest_events[:2]):
            tag, col = _event_style(ev)
            pname = self._player_name(ev.player_id)

            draw.rectangle([x0, y_cur + 10, x0 + 3, y_cur + row_h - 12], fill=col)
            _draw_left_mid_text(draw, x0 + 14, y_cur + 19, _format_mmss(ev.t), f_ts, TEXT_DIM)
            _draw_left_mid_text(draw, x0 + 70, y_cur + 19, tag, f_tag, col)

            detail = _format_event_detail(pname, ev.description)
            _draw_left_mid_text(
                draw,
                x0 + 14,
                y_cur + 45,
                _truncate_text(draw, detail, f_body, x1 - x0 - 16),
                f_body,
                TEXT_PRIMARY,
            )
            if idx == 0 and len(latest_events) >= 2:
                draw.line([(x0, y_cur + row_h), (x1, y_cur + row_h)], fill=HAIRLINE, width=1)
            y_cur += row_h

    # ----- Main Frame Entry Point -----

    def render_main_frame(self, bgr_frame: Optional[np.ndarray], t: float) -> Image.Image:
        canvas = self.base_chrome.copy()
        draw = ImageDraw.Draw(canvas, "RGBA")

        state = self.index.sample(t)
        game = self.index.get_game_at(t, fallback_game_id=state.game_id)
        game_stats, total_stats, recent_ev_by_player = self.index.live_stats_at(t, game.game_id)
        recent_events = self.index.recent_events_at(t, limit=2)

        self._draw_top_panel(canvas, draw, bgr_frame, state, t)
        self._draw_status_header(draw, game, t)
        self._draw_divider_progress_bar(draw, t)
        self._draw_tactical_panel(draw, state, game, t)
        self._draw_stats_panel(
            draw, game, game_stats, total_stats, recent_ev_by_player, recent_events
        )
        return canvas

    # ----- Zone 5: Balanced Editorial Outro Cards -----

    def _compute_final_totals(
        self,
    ) -> tuple[dict[str, PlayerStats], dict[str, dict[str, PlayerStats]]]:
        """Prefer AnalysisResult.total_stats/game_stats, recomputing from events if empty."""
        if self.result.total_stats:
            totals = dict(self.result.total_stats)
        else:
            totals = {p.id: PlayerStats(player_id=p.id) for p in self.result.players}
            for ev in self.index.events:
                st = totals.setdefault(ev.player_id, PlayerStats(player_id=ev.player_id))
                et = ev.type.upper()
                if et == "SCORE":
                    st.points += ev.points if ev.points > 0 else 1
                elif et == "REBOUND":
                    st.rebounds += 1
                elif et == "ASSIST":
                    st.assists += 1

        if self.result.game_stats:
            gstats = {gid: dict(m) for gid, m in self.result.game_stats.items()}
        else:
            gstats = {
                g.game_id: {pid: PlayerStats(player_id=pid) for pid in g.roster}
                for g in self.index.games
            }
            for ev in self.index.events:
                gmap = gstats.setdefault(ev.game_id, {})
                st = gmap.setdefault(ev.player_id, PlayerStats(player_id=ev.player_id))
                et = ev.type.upper()
                if et == "SCORE":
                    st.points += ev.points if ev.points > 0 else 1
                elif et == "REBOUND":
                    st.rebounds += 1
                elif et == "ASSIST":
                    st.assists += 1
        return totals, gstats

    def render_outro_total_slide(self) -> Image.Image:
        """Slide 1 (0..3.5s): Editorial cumulative summary with zero eyebrow kicker or boxed clutter."""
        img = Image.new("RGB", (OUT_W, OUT_H), BG_BASE)
        draw = ImageDraw.Draw(img, "RGBA")
        totals, gstats = self._compute_final_totals()

        draw.rectangle([0, 0, OUT_W, 5], fill=ACCENT_ORANGE)

        mx = 56
        f_title = self.fonts.get(58, bold=True)
        f_sub = self.fonts.get(22, bold=False)
        draw.text((mx, 64), "全场总数据汇总", font=f_title, fill=TEXT_PRIMARY)
        meta_line = (
            f"{len(self.index.games)} 场比赛  ·  视频时长 {_format_mmss(self.result.meta.duration_sec)}"
            f"  ·  {_scoring_rule_label(self.result.meta.scoring_rule)}"
        )
        draw.text((mx, 146), meta_line, font=f_sub, fill=TEXT_SECONDARY)
        draw.line([(mx, 198), (OUT_W - mx, 198)], fill=HAIRLINE_STRONG, width=1)

        player_order = self.index.player_order

        def _mvp_rank_key(s: PlayerStats) -> tuple[float, int, int, int, int, str]:
            eff = round(s.points * 1.5 + s.rebounds * 1.2 + s.assists * 1.3, 4)
            return (-eff, -s.points, -s.assists, -s.rebounds, player_order.get(s.player_id, 999), s.player_id)

        all_rows = sorted(totals.values(), key=_mvp_rank_key)

        def _pick_leader(key_fn) -> Optional[PlayerStats]:
            return max(all_rows, key=key_fn) if all_rows else None

        mvp = all_rows[0] if all_rows else None
        scorer = _pick_leader(lambda s: (s.points, s.assists, s.rebounds))
        rebounder = _pick_leader(lambda s: (s.rebounds, s.points))
        assister = _pick_leader(lambda s: (s.assists, s.points))

        awards = [
            ("MVP", mvp, ACCENT_ORANGE_HI, lambda s: f"{s.points}分 {s.rebounds}板 {s.assists}助"),
            ("得分王", scorer, SEM_SCORE, lambda s: f"{s.points} 得分"),
            ("篮板王", rebounder, SEM_REBOUND, lambda s: f"{s.rebounds} 篮板"),
            ("助攻王", assister, SEM_ASSIST, lambda s: f"{s.assists} 助攻"),
        ]
        strip_w = OUT_W - mx * 2
        col_w = strip_w / 4.0
        f_aw_lbl = self.fonts.get(18, bold=True)
        f_aw_name = self.fonts.get(30, bold=True)
        f_aw_val = self.fonts.get(24, bold=True)

        for idx, (title, st, col, val_fn) in enumerate(awards):
            cx0 = int(round(mx + idx * col_w))
            if idx > 0:
                draw.line([(cx0, 232), (cx0, 412)], fill=HAIRLINE, width=1)
            pad_x = cx0 + (0 if idx == 0 else 22)
            draw.rectangle([pad_x, 234, pad_x + 36, 238], fill=col)
            draw.text((pad_x, 250), title, font=f_aw_lbl, fill=TEXT_SECONDARY)
            if st is not None:
                p_rgb = self._player_rgb(st.player_id)
                pname = self._player_name(st.player_id)
                draw.ellipse([pad_x, 298, pad_x + 12, 310], fill=p_rgb)
                draw.text(
                    (pad_x + 22, 286),
                    _truncate_text(draw, pname, f_aw_name, int(col_w) - 44),
                    font=f_aw_name,
                    fill=TEXT_PRIMARY,
                )
                draw.text((pad_x, 348), val_fn(st), font=f_aw_val, fill=col)

        draw.line([(mx, 442), (OUT_W - mx, 442)], fill=HAIRLINE_STRONG, width=1)

        draw.text((mx, 474), "全员累计技术统计", font=self.fonts.get(28, bold=True), fill=TEXT_PRIMARY)

        f_th = self.fonts.get(20, bold=False)
        hy = 538
        draw.text((mx, hy), "排名", font=f_th, fill=TEXT_DIM)
        draw.text((156, hy), "球员", font=f_th, fill=TEXT_DIM)
        draw.text((386, hy), "荣誉", font=f_th, fill=TEXT_DIM)
        _draw_centered_text(draw, 690, hy + 11, "得分", f_th, TEXT_DIM)
        _draw_centered_text(draw, 830, hy + 11, "篮板", f_th, TEXT_DIM)
        _draw_centered_text(draw, 968, hy + 11, "助攻", f_th, TEXT_DIM)
        draw.line([(mx, 574), (OUT_W - mx, 574)], fill=HAIRLINE_STRONG, width=1)

        f_rk = self.fonts.get(26, bold=True)
        f_pn = self.fonts.get(28, bold=True)
        f_st = self.fonts.get(32, bold=True)
        f_hon = self.fonts.get(19, bold=True)

        shown = all_rows[:8]
        row_h = min(116, max(78, int(740 / max(1, len(shown)))))
        y_row = 582

        for rank, st in enumerate(shown, start=1):
            pid = st.player_id
            p_rgb = self._player_rgb(pid)
            is_focus = pid == self.focus_id
            if is_focus:
                draw.rectangle([mx, y_row, OUT_W - mx, y_row + row_h], fill=SURFACE_ROW_HL)
                draw.rectangle([mx, y_row, mx + 4, y_row + row_h], fill=p_rgb)
            elif rank == 1:
                draw.rectangle([mx, y_row, OUT_W - mx, y_row + row_h], fill=SURFACE_ELEV)

            rmid = y_row + row_h / 2
            rk_col = ACCENT_ORANGE_HI if rank == 1 else (TEXT_PRIMARY if rank <= 3 else TEXT_DIM)
            _draw_left_mid_text(draw, mx + 12, rmid, f"#{rank}", f_rk, rk_col)

            draw.ellipse([156, rmid - 8, 172, rmid + 8], fill=p_rgb)
            _draw_left_mid_text(
                draw,
                186,
                rmid,
                _truncate_text(draw, self._player_name(pid), f_pn, 180),
                f_pn,
                TEXT_PRIMARY,
            )

            honors: list[str] = []
            if mvp and mvp.player_id == pid:
                honors.append("MVP")
            if scorer and scorer.player_id == pid and scorer.points > 0:
                honors.append("得分王")
            if rebounder and rebounder.player_id == pid and rebounder.rebounds > 0:
                honors.append("篮板王")
            if assister and assister.player_id == pid and assister.assists > 0:
                honors.append("助攻王")
            if honors:
                h_col = ACCENT_ORANGE_HI if "MVP" in honors else TEXT_SECONDARY
                _draw_left_mid_text(draw, 386, rmid, " · ".join(honors[:2]), f_hon, h_col)

            _draw_centered_text(
                draw, 690, rmid, str(st.points), f_st, ACCENT_ORANGE_HI if st.points > 0 else TEXT_DIM
            )
            _draw_centered_text(
                draw, 830, rmid, str(st.rebounds), f_st, TEXT_PRIMARY if st.rebounds > 0 else TEXT_DIM
            )
            _draw_centered_text(
                draw, 968, rmid, str(st.assists), f_st, TEXT_PRIMARY if st.assists > 0 else TEXT_DIM
            )

            draw.line([(mx, y_row + row_h), (OUT_W - mx, y_row + row_h)], fill=HAIRLINE, width=1)
            y_row += row_h

        band_y0 = 1410
        band_y1 = 1860
        draw.rectangle([0, band_y0, OUT_W, band_y1], fill=SURFACE_ELEV)
        draw.line([(0, band_y0), (OUT_W, band_y0)], fill=HAIRLINE_STRONG, width=1)
        draw.line([(0, band_y1), (OUT_W, band_y1)], fill=HAIRLINE, width=1)

        _draw_left_mid_text(draw, mx, band_y0 + 46, "各场次速览", self.fonts.get(26, bold=True), TEXT_PRIMARY)
        _draw_right_mid_text(
            draw,
            OUT_W - mx,
            band_y0 + 46,
            "下一页查看单场明细",
            self.fonts.get(18, bold=False),
            TEXT_SECONDARY,
        )
        draw.line([(mx, band_y0 + 82), (OUT_W - mx, band_y0 + 82)], fill=HAIRLINE, width=1)

        n_show = min(3, len(self.index.games))
        gw = strip_w / max(1, n_show)
        for idx, g in enumerate(self.index.games[:n_show]):
            gx0 = int(round(mx + idx * gw))
            if idx > 0:
                draw.line([(gx0, band_y0 + 104), (gx0, band_y1 - 36)], fill=HAIRLINE, width=1)
            px = gx0 + (0 if idx == 0 else 28)
            col_inner_w = int(gw) - (24 if idx == 0 else 44)

            draw.rectangle([px, band_y0 + 108, px + 36, band_y0 + 112], fill=ACCENT_ORANGE)
            draw.text((px, band_y0 + 126), f"第 {g.index} 场", font=self.fonts.get(30, bold=True), fill=TEXT_PRIMARY)
            draw.text(
                (px, band_y0 + 172),
                f"{_format_mmss(g.start_sec)} / {_format_mmss(g.end_sec)}  ·  {len(g.roster)} 人在场",
                font=self.fonts.get(19, bold=False),
                fill=TEXT_SECONDARY,
            )

            ordered_g_roster = sorted(g.roster, key=lambda pid: (player_order.get(pid, 999), pid))
            roster_str = " · ".join(self._player_name(pid) for pid in ordered_g_roster[:6])
            draw.text(
                (px, band_y0 + 218),
                _truncate_text(draw, f"阵容  {roster_str}", self.fonts.get(20, bold=False), col_inner_w),
                font=self.fonts.get(20, bold=False),
                fill=TEXT_PRIMARY,
            )

            gm = gstats.get(g.game_id, {})
            g_top = max(gm.values(), key=lambda s: (s.points, s.rebounds, s.assists)) if gm else None
            g_pts = sum(s.points for s in gm.values())
            g_reb = sum(s.rebounds for s in gm.values())
            g_ast = sum(s.assists for s in gm.values())
            draw.text(
                (px, band_y0 + 266),
                f"本场总计  {g_pts} 分  {g_reb} 板  {g_ast} 助",
                font=self.fonts.get(20, bold=False),
                fill=TEXT_SECONDARY,
            )
            if g_top:
                top_line = f"本场最高  {self._player_name(g_top.player_id)} ({g_top.points}分 {g_top.rebounds}板 {g_top.assists}助)"
                draw.text(
                    (px, band_y0 + 314),
                    _truncate_text(draw, top_line, self.fonts.get(22, bold=True), col_inner_w),
                    font=self.fonts.get(22, bold=True),
                    fill=ACCENT_ORANGE_HI,
                )

        return img

    def render_outro_game_slide(
        self, game: GameSegment, slide_idx: int, total_slides: int
    ) -> Image.Image:
        """Slide 2+: Editorial per-game breakdown with roster, box score table, and key plays."""
        img = Image.new("RGB", (OUT_W, OUT_H), BG_BASE)
        draw = ImageDraw.Draw(img, "RGBA")
        _, gstats = self._compute_final_totals()
        gm = dict(gstats.get(game.game_id, {}))

        for pid in game.roster:
            gm.setdefault(pid, PlayerStats(player_id=pid))

        mx = 56
        draw.rectangle([0, 0, OUT_W, 5], fill=ACCENT_ORANGE)

        draw.text((mx, 64), f"第 {game.index} 场 数据明细", font=self.fonts.get(58, bold=True), fill=TEXT_PRIMARY)
        _draw_right_mid_text(
            draw,
            OUT_W - mx,
            100,
            f"单场明细  {slide_idx} / {total_slides}",
            self.fonts.get(24, bold=True),
            ACCENT_ORANGE_HI,
        )
        sub_txt = (
            f"比赛时段 {_format_mmss(game.start_sec)} / {_format_mmss(game.end_sec)}"
            f"  ·  出战球员 {len(game.roster)} 人  ·  {_scoring_rule_label(self.result.meta.scoring_rule)}"
        )
        draw.text((mx, 146), sub_txt, font=self.fonts.get(22, bold=False), fill=TEXT_SECONDARY)
        draw.line([(mx, 198), (OUT_W - mx, 198)], fill=HAIRLINE_STRONG, width=1)

        player_order = self.index.player_order
        ordered_roster = sorted(game.roster, key=lambda pid: (player_order.get(pid, 999), pid))
        _draw_left_mid_text(draw, mx, 242, "出战阵容", self.fonts.get(20, bold=True), TEXT_SECONDARY)
        rx = mx + 114
        f_rost = self.fonts.get(22, bold=True)
        for pid in ordered_roster:
            pname = self._player_name(pid)
            p_rgb = self._player_rgb(pid)
            tw, _ = _text_size(draw, pname, f_rost)
            if rx + tw + 40 > OUT_W - mx:
                break
            draw.ellipse([rx, 236, rx + 12, 248], fill=p_rgb)
            _draw_left_mid_text(draw, rx + 20, 242, pname, f_rost, TEXT_PRIMARY)
            rx += tw + 44
        draw.line([(mx, 286), (OUT_W - mx, 286)], fill=HAIRLINE, width=1)

        draw.text((mx, 318), "个人技术统计", font=self.fonts.get(28, bold=True), fill=TEXT_PRIMARY)

        f_th = self.fonts.get(20, bold=False)
        hy = 382
        draw.text((mx, hy), "排名", font=f_th, fill=TEXT_DIM)
        draw.text((166, hy), "球员", font=f_th, fill=TEXT_DIM)
        _draw_centered_text(draw, 640, hy + 11, "得分", f_th, TEXT_DIM)
        _draw_centered_text(draw, 796, hy + 11, "篮板", f_th, TEXT_DIM)
        _draw_centered_text(draw, 952, hy + 11, "助攻", f_th, TEXT_DIM)
        draw.line([(mx, 418), (OUT_W - mx, 418)], fill=HAIRLINE_STRONG, width=1)

        rows = sorted(
            gm.values(),
            key=lambda s: (
                -round(s.points * 1.5 + s.rebounds * 1.2 + s.assists * 1.3, 4),
                -s.points,
                -s.assists,
                -s.rebounds,
                player_order.get(s.player_id, 999),
                s.player_id,
            ),
        )
        f_rk = self.fonts.get(28, bold=True)
        f_pn = self.fonts.get(30, bold=True)
        f_st = self.fonts.get(34, bold=True)

        shown = rows[:7]
        row_h = min(124, max(84, int(680 / max(1, len(shown)))))
        y_row = 426
        for rank, st in enumerate(shown, start=1):
            pid = st.player_id
            p_rgb = self._player_rgb(pid)
            is_focus = pid == self.focus_id
            if is_focus:
                draw.rectangle([mx, y_row, OUT_W - mx, y_row + row_h], fill=SURFACE_ROW_HL)
                draw.rectangle([mx, y_row, mx + 4, y_row + row_h], fill=p_rgb)
            elif rank == 1:
                draw.rectangle([mx, y_row, OUT_W - mx, y_row + row_h], fill=SURFACE_ELEV)

            rmid = y_row + row_h / 2
            _draw_left_mid_text(
                draw, mx + 14, rmid, f"#{rank}", f_rk, ACCENT_ORANGE_HI if rank == 1 else TEXT_SECONDARY
            )
            draw.ellipse([166, rmid - 9, 184, rmid + 9], fill=p_rgb)
            _draw_left_mid_text(
                draw,
                200,
                rmid,
                _truncate_text(draw, self._player_name(pid), f_pn, 320),
                f_pn,
                TEXT_PRIMARY,
            )

            _draw_centered_text(
                draw, 640, rmid, str(st.points), f_st, ACCENT_ORANGE_HI if st.points > 0 else TEXT_DIM
            )
            _draw_centered_text(
                draw, 796, rmid, str(st.rebounds), f_st, TEXT_PRIMARY if st.rebounds > 0 else TEXT_DIM
            )
            _draw_centered_text(
                draw, 952, rmid, str(st.assists), f_st, TEXT_PRIMARY if st.assists > 0 else TEXT_DIM
            )

            draw.line([(mx, y_row + row_h), (OUT_W - mx, y_row + row_h)], fill=HAIRLINE, width=1)
            y_row += row_h

        band_y0 = 1170
        band_y1 = 1860
        draw.rectangle([0, band_y0, OUT_W, band_y1], fill=SURFACE_ELEV)
        draw.line([(0, band_y0), (OUT_W, band_y0)], fill=HAIRLINE_STRONG, width=1)
        draw.line([(0, band_y1), (OUT_W, band_y1)], fill=HAIRLINE, width=1)

        draw.text(
            (mx, band_y0 + 36),
            f"第 {game.index} 场 关键回合回顾",
            font=self.fonts.get(28, bold=True),
            fill=TEXT_PRIMARY,
        )
        draw.line([(mx, band_y0 + 86), (OUT_W - mx, band_y0 + 86)], fill=HAIRLINE, width=1)

        g_events = [
            e
            for e in self.index.events
            if e.game_id == game.game_id and e.type.upper() in TOAST_EVENT_TYPES
        ]
        ey = band_y0 + 106
        ev_h = 84
        f_ets = self.fonts.get(21, bold=False)
        f_etag = self.fonts.get(22, bold=True)
        f_ebody = self.fonts.get(23, bold=False)

        for idx, ev in enumerate(g_events[:6]):
            tag, col = _event_style(ev)
            pname = self._player_name(ev.player_id)
            emid = ey + ev_h / 2

            draw.rectangle([mx, ey + 20, mx + 4, ey + ev_h - 20], fill=col)
            _draw_left_mid_text(draw, mx + 22, emid, _format_mmss(ev.t), f_ets, TEXT_DIM)
            _draw_left_mid_text(draw, mx + 114, emid, tag, f_etag, col)
            txt = _format_event_detail(pname, ev.description)
            _draw_left_mid_text(
                draw,
                mx + 236,
                emid,
                _truncate_text(draw, txt, f_ebody, OUT_W - mx * 2 - 240),
                f_ebody,
                TEXT_PRIMARY,
            )
            if idx < min(6, len(g_events)) - 1:
                draw.line([(mx, ey + ev_h), (OUT_W - mx, ey + ev_h)], fill=HAIRLINE, width=1)
            ey += ev_h

        if not g_events:
            draw.text((mx, band_y0 + 124), "本场暂无技术统计高光事件", font=f_ebody, fill=TEXT_DIM)

        return img


# Backward-compatible alias
Renderer9x16 = SplitScreenCompositor


# ---------------------------------------------------------------------------
# FFmpeg Encoder Probing & Audio Detection
# ---------------------------------------------------------------------------

def _check_ffmpeg_available() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("未找到 ffmpeg，请确保 ffmpeg 已安装并在系统 PATH 中。")
    return ffmpeg_bin


def _probe_nvenc(ffmpeg_bin: str) -> bool:
    """Test whether h264_nvenc actually encodes on this GPU/driver."""
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.05",
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _has_audio_stream(video_path: str) -> bool:
    """Check via ffprobe if the source video contains an audio stream."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return False
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                video_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def _build_ffmpeg_cmd(
    ffmpeg_bin: str,
    output_path: str,
    use_nvenc: bool,
    audio_source: Optional[str],
) -> list[str]:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{OUT_W}x{OUT_H}",
        "-r",
        str(OUT_FPS),
        "-i",
        "pipe:0",
    ]
    if audio_source:
        cmd.extend(["-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        cmd.extend(["-map", "0:v:0"])

    if use_nvenc:
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])

    if audio_source:
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])

    cmd.extend(["-movflags", "+faststart", output_path])
    return cmd


# ---------------------------------------------------------------------------
# Public Rendering Entry Point
# ---------------------------------------------------------------------------

def render_split_screen_video(
    video_path: str,
    result: AnalysisResult,
    output_path: str,
    focus_player_id: Optional[str] = None,
    outro_sec: float = 7.0,
    prefer_nvenc: bool = True,
) -> str:
    """Render the 9:16 (1080x1920 @ 30fps) split-screen basketball analysis video.

    Args:
        video_path: Path to the original half-court video.
        result: Completed AnalysisResult (players, games, events, frames, stats).
        output_path: Destination MP4 file path.
        focus_player_id: Optional player ID (or name) to highlight & track closely.
        outro_sec: Duration (seconds) of end-of-video summary outro cards (default 7.0s).
        prefer_nvenc: Auto-detect and prefer NVIDIA h264_nvenc with libx264 fallback.

    Returns:
        Absolute string path of the rendered MP4 file.
    """
    src_path = Path(video_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"输入视频不存在: {video_path}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = _check_ffmpeg_available()
    use_nvenc = bool(prefer_nvenc and _probe_nvenc(ffmpeg_bin))
    audio_source = str(src_path) if _has_audio_stream(str(src_path)) else None

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV 无法打开视频: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1.0 or math.isnan(src_fps):
        src_fps = float(result.meta.fps or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or result.calibration.image_width or 1280)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or result.calibration.image_height or 720)
    src_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (
        src_frame_count / src_fps
        if src_frame_count > 0
        else max(1.0, float(result.meta.duration_sec))
    )
    total_main_frames = max(1, int(round(duration_sec * OUT_FPS)))

    compositor = SplitScreenCompositor(
        result,
        focus_player_id=focus_player_id,
        src_size=(src_w, src_h),
        duration_sec=duration_sec,
    )
    cmd = _build_ffmpeg_cmd(ffmpeg_bin, str(out_path), use_nvenc=use_nvenc, audio_source=audio_source)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    try:
        cur_src_idx = -1
        last_bgr: Optional[np.ndarray] = None

        for out_idx in range(total_main_frames):
            t = out_idx / float(OUT_FPS)
            target_src_idx = int(math.floor(t * src_fps + 1e-6))
            while cur_src_idx < target_src_idx:
                ok, frame = cap.read()
                if not ok:
                    break
                last_bgr = frame
                cur_src_idx += 1

            composed = compositor.render_main_frame(last_bgr, t)
            proc.stdin.write(composed.tobytes())

        if outro_sec > 0.0:
            outro_frames = max(1, int(round(outro_sec * OUT_FPS)))
            slide1_frames = max(1, outro_frames // 2)
            games_frames = max(0, outro_frames - slide1_frames)

            black_img = Image.new("RGB", (OUT_W, OUT_H), BG_BASE)

            def _emit_slide(slide_img: Image.Image, n_frames: int) -> None:
                if n_frames <= 0:
                    return
                fade_n = min(10, max(1, n_frames // 6))
                solid_bytes = slide_img.tobytes()
                for fi in range(n_frames):
                    if fi < fade_n:
                        a = (fi + 1) / float(fade_n)
                        blended = Image.blend(black_img, slide_img, a)
                        proc.stdin.write(blended.tobytes())
                    elif fi >= n_frames - fade_n:
                        a = (n_frames - fi) / float(fade_n)
                        blended = Image.blend(black_img, slide_img, a)
                        proc.stdin.write(blended.tobytes())
                    else:
                        proc.stdin.write(solid_bytes)

            slide1_img = compositor.render_outro_total_slide()
            _emit_slide(slide1_img, slide1_frames)

            if games_frames > 0:
                games = compositor.index.games
                n_games = len(games)
                base_per = games_frames // n_games
                rem = games_frames % n_games
                for g_idx, g in enumerate(games):
                    nf = base_per + (1 if g_idx < rem else 0)
                    g_img = compositor.render_outro_game_slide(g, g_idx + 1, n_games)
                    _emit_slide(g_img, nf)

        proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(
                f"FFmpeg 编码失败 (encoder={'h264_nvenc' if use_nvenc else 'libx264'}, code={ret}): {stderr_data}"
            )
    except BrokenPipeError:
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        proc.wait()
        raise RuntimeError(f"FFmpeg 管道中断: {stderr_data}") from None
    finally:
        cap.release()
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass

    return str(out_path.resolve())
