"""Multi-segment camera-cut detection, lossless FFmpeg splitting, and multi-clip stats merging.

Handles real pickup basketball recordings where a phone/camera changes angle
mid-video or stops/restarts between games:
  1. `detect_video_segments`: fast OpenCV scene/camera-cut & black-fade detector.
  2. `split_video_segments`: FFmpeg stream-copy splitter (with re-encode fallback).
  3. `merge_project_telemetry`: merges independently analyzed clips into one
     unified session leaderboard, leader awards, and sequential game breakdown.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np

from .schema import AnalysisResult, PlayerStats

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


def _frame_scene_signature(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute compact 2D joint HxS histogram and 64x36 luma thumbnail for cut detection."""
    small_hsv_bgr = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small_hsv_bgr, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).astype(np.float32)
    total = float(np.sum(hist))
    if total > 1e-6:
        hist /= total

    gray_small = cv2.resize(
        cv2.cvtColor(small_hsv_bgr, cv2.COLOR_BGR2GRAY),
        (64, 36),
        interpolation=cv2.INTER_AREA,
    )
    luma = gray_small.astype(np.float32) / 255.0
    mean_luma = float(np.mean(luma))
    return hist, luma, mean_luma


def build_segments_from_cuts(
    duration_sec: float,
    cut_times: Sequence[float],
    min_edge_sec: float = 0.5,
) -> list[dict[str, Any]]:
    """Convert a list of cut timestamps into contiguous segment metadata dicts."""
    dur = max(0.0, float(duration_sec))
    cleaned: list[float] = []
    for t in sorted(float(c) for c in cut_times):
        if t <= min_edge_sec or (dur > 0.0 and t >= dur - min_edge_sec):
            continue
        if cleaned and (t - cleaned[-1]) < min_edge_sec:
            continue
        cleaned.append(round(t, 2))

    bounds = [0.0] + cleaned + [round(dur, 2)]
    segments: list[dict[str, Any]] = []
    for idx in range(len(bounds) - 1):
        s0 = bounds[idx]
        s1 = bounds[idx + 1]
        segments.append(
            {
                "index": idx + 1,
                "start_sec": round(s0, 2),
                "end_sec": round(s1, 2),
                "duration_sec": round(max(0.0, s1 - s0), 2),
                "reason": "initial" if idx == 0 else "camera_cut",
            }
        )
    return segments


def detect_video_segments(
    video_path: PathLike,
    min_segment_sec: float = 8.0,
    scene_threshold: float = 0.23,
    sample_fps: float = 2.0,
) -> list[dict[str, Any]]:
    """Detect camera-angle cuts and black-fade transitions in a video.

    Combines global HSV histogram Bhattacharyya distance (`bhat`) with upper-half
    background `64x18` luma MAD (`mad_top`, where players rarely occlude walls or
    banners), so camera-angle switches on the same court fire cleanly while fast
    player motion produces zero false cuts.
    Always returns at least 1 segment covering the full video duration.
    """
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {vpath}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1e-3:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / max(0.25, float(sample_fps)))))

        prev_hist: Optional[np.ndarray] = None
        prev_luma: Optional[np.ndarray] = None
        in_black_fade = False
        fade_start_t: Optional[float] = None
        last_frame_idx = 0

        # Raw candidate cut events: (timestamp, score)
        raw_peaks: list[tuple[float, float]] = []

        frame_idx = 0
        while True:
            if frame_idx % step == 0:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                last_frame_idx = frame_idx
                t = frame_idx / fps
                hist, luma, mean_luma = _frame_scene_signature(frame_bgr)

                if prev_hist is not None and prev_luma is not None:
                    bhat = float(
                        cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                    )
                    top_rows = max(1, luma.shape[0] // 2)
                    mad_top = float(np.mean(np.abs(luma[:top_rows] - prev_luma[:top_rows])))
                    score = 0.55 * bhat + 0.45 * mad_top

                    # Detect fade-to-black -> new scene emergence
                    if mean_luma < 0.055:
                        if not in_black_fade:
                            in_black_fade = True
                            fade_start_t = t
                    elif in_black_fade and mean_luma >= 0.12:
                        cut_t = 0.5 * ((fade_start_t if fade_start_t is not None else t) + t)
                        raw_peaks.append((cut_t, max(score, float(scene_threshold) + 0.25)))
                        in_black_fade = False
                        fade_start_t = None
                    elif score >= float(scene_threshold) and (bhat >= 0.18 or mad_top >= 0.24):
                        raw_peaks.append((t, score))

                prev_hist = hist
                prev_luma = luma
            else:
                if not cap.grab():
                    break
                last_frame_idx = frame_idx
            frame_idx += 1

        duration_sec = (
            total_frames / fps
            if total_frames > 0
            else ((last_frame_idx + 1) / fps if frame_idx > 0 else 0.0)
        )
    finally:
        cap.release()

    if duration_sec <= 0.0 or not raw_peaks:
        return [
            {
                "index": 1,
                "start_sec": 0.0,
                "end_sec": round(max(0.0, duration_sec), 2),
                "duration_sec": round(max(0.0, duration_sec), 2),
                "reason": "initial",
            }
        ]

    # Cluster nearby detections (within 1.5s) and keep the strongest peak per transition.
    clustered: list[tuple[float, float]] = []
    cluster: list[tuple[float, float]] = [raw_peaks[0]]
    for pt in raw_peaks[1:]:
        if (pt[0] - cluster[-1][0]) <= 1.5:
            cluster.append(pt)
        else:
            clustered.append(max(cluster, key=lambda x: x[1]))
            cluster = [pt]
    clustered.append(max(cluster, key=lambda x: x[1]))

    # Enforce min_segment_sec spacing from start, previous cut, and video end.
    min_seg = max(0.5, float(min_segment_sec))
    accepted_cuts: list[float] = []
    last_cut = 0.0
    for cut_t, _ in clustered:
        if (cut_t - last_cut) >= min_seg and (duration_sec - cut_t) >= min_seg:
            accepted_cuts.append(round(cut_t, 2))
            last_cut = cut_t

    return build_segments_from_cuts(duration_sec, accepted_cuts, min_edge_sec=0.5)


def split_video_segments(
    video_path: PathLike,
    segments: Sequence[dict[str, Any]],
    output_dir: PathLike,
) -> list[dict[str, Any]]:
    """Split a source video into segment MP4 files using FFmpeg stream copy (with re-encode fallback)."""
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg not found in PATH; cannot split video segments.")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = vpath.stem

    results: list[dict[str, Any]] = []
    for pos, seg in enumerate(segments, start=1):
        idx = int(seg.get("index", pos))
        start_sec = max(0.0, float(seg["start_sec"]))
        end_sec = float(seg["end_sec"])
        dur = max(0.1, end_sec - start_sec)
        seg_name = str(seg.get("name") or f"片段 {idx}")
        reason = str(seg.get("reason") or ("initial" if idx == 1 else "camera_cut"))
        out_path = out_root / f"{stem}_seg{idx:02d}.mp4"

        copy_cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(vpath),
            "-t",
            f"{dur:.3f}",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(copy_cmd, capture_output=True, text=True)
        copy_ok = proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 1024

        if not copy_ok:
            logger.warning(
                "FFmpeg stream copy failed for segment %d (%s); falling back to libx264 re-encode.",
                idx,
                proc.stderr.strip(),
            )
            enc_cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                str(vpath),
                "-t",
                f"{dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            enc_proc = subprocess.run(enc_cmd, capture_output=True, text=True)
            if enc_proc.returncode != 0 or not out_path.is_file():
                raise RuntimeError(
                    f"FFmpeg failed splitting segment {idx} ({start_sec:.2f}s..{end_sec:.2f}s): "
                    f"{enc_proc.stderr.strip()}"
                )

        results.append(
            {
                "index": idx,
                "name": seg_name,
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
                "duration_sec": round(dur, 3),
                "reason": reason,
                "output_path": str(out_path),
            }
        )

    return results


def _efficiency(points: int, rebounds: int, assists: int) -> float:
    return round(points * 1.5 + rebounds * 1.2 + assists * 1.3, 2)


def _coerce_analysis_result(obj: Any) -> AnalysisResult:
    if isinstance(obj, AnalysisResult):
        return obj
    if isinstance(obj, dict):
        return AnalysisResult.from_dict(obj)
    raise TypeError(f"Expected AnalysisResult or dict for telemetry, got {type(obj).__name__}")


def merge_project_telemetry(
    project_entries: Sequence[dict[str, Any]],
    title: str = "合并多段比赛统计",
    name_aliases: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Merge player statistics across multiple independently processed clips/projects.

    Each entry in `project_entries` must provide:
      - `project_id`: str
      - `name`: str (human-readable clip/project label)
      - `telemetry`: AnalysisResult (or serialized dict)

    Players are unified across clips by confirmed player `name` (applying optional
    `name_aliases`), games are numbered sequentially (`第 1 场`, `第 2 场`, ...),
    and unified leaderboard + leader awards (`mvp`, `top_scorer`, `top_rebounder`,
    `top_assister`) are computed.
    """
    alias_map: dict[str, str] = {}
    if name_aliases:
        for raw_k, target_v in name_aliases.items():
            k = str(raw_k).strip()
            v = str(target_v).strip()
            if k and v:
                alias_map[k] = v

    def _canonical_name(raw_name: str, fallback_id: str) -> str:
        cleaned = str(raw_name or "").strip() or str(fallback_id)
        visited: set[str] = set()
        cur = cleaned
        while cur in alias_map and cur not in visited:
            visited.add(cur)
            cur = alias_map[cur]
        return cur

    total_pts: dict[str, int] = defaultdict(int)
    total_reb: dict[str, int] = defaultdict(int)
    total_ast: dict[str, int] = defaultdict(int)
    player_colors: dict[str, str] = {}
    player_games_played: dict[str, int] = defaultdict(int)
    player_clips_set: dict[str, set[str]] = defaultdict(set)

    clips_summary: list[dict[str, Any]] = []
    merged_games: list[dict[str, Any]] = []
    global_game_idx = 0
    total_duration_sec = 0.0

    for entry in project_entries:
        proj_id = str(entry.get("project_id", ""))
        proj_name = str(entry.get("name", proj_id or "未命名片段"))
        result = _coerce_analysis_result(entry["telemetry"])

        total_duration_sec += float(result.meta.duration_sec or 0.0)

        pid_to_canon: dict[str, str] = {}
        clip_players_ordered: list[str] = []
        for p in result.players:
            cname = _canonical_name(p.name, p.id)
            pid_to_canon[p.id] = cname
            if cname not in player_colors and p.color:
                player_colors[cname] = str(p.color)
            if cname not in clip_players_ordered:
                clip_players_ordered.append(cname)
            player_clips_set[cname].add(proj_id)
            # Ensure player appears in totals even with 0/0/0 box score.
            _ = total_pts[cname]
            _ = total_reb[cname]
            _ = total_ast[cname]

        clips_summary.append(
            {
                "project_id": proj_id,
                "name": proj_name,
                "duration_sec": round(float(result.meta.duration_sec or 0.0), 2),
                "scoring_rule": str(result.meta.scoring_rule),
                "game_count": len(result.games),
                "event_count": len(result.events),
                "players": clip_players_ordered,
            }
        )

        # Build sequential per-game records.
        if result.games:
            for seg in result.games:
                global_game_idx += 1
                raw_gstats: dict[str, PlayerStats] = result.game_stats.get(seg.game_id, {})

                # Fallback: derive from events if game_stats was not populated.
                if not raw_gstats and result.events:
                    derived: dict[str, PlayerStats] = {}
                    for ev in result.events:
                        if ev.game_id != seg.game_id:
                            continue
                        st = derived.setdefault(ev.player_id, PlayerStats(player_id=ev.player_id))
                        if ev.type == "SCORE":
                            st.points += int(ev.points)
                        elif ev.type == "REBOUND":
                            st.rebounds += 1
                        elif ev.type == "ASSIST":
                            st.assists += 1
                    raw_gstats = derived

                game_roster_canon: list[str] = []
                for pid in seg.roster:
                    cname = pid_to_canon.get(pid, _canonical_name(pid, pid))
                    if cname not in game_roster_canon:
                        game_roster_canon.append(cname)

                game_box: dict[str, dict[str, int]] = {}
                for cname in game_roster_canon:
                    game_box[cname] = {"points": 0, "rebounds": 0, "assists": 0}

                for pid, st in raw_gstats.items():
                    cname = pid_to_canon.get(pid, _canonical_name(pid, pid))
                    if cname not in game_box:
                        game_box[cname] = {"points": 0, "rebounds": 0, "assists": 0}
                    if cname not in game_roster_canon:
                        game_roster_canon.append(cname)
                    game_box[cname]["points"] += int(st.points)
                    game_box[cname]["rebounds"] += int(st.rebounds)
                    game_box[cname]["assists"] += int(st.assists)

                game_rows: list[dict[str, Any]] = []
                for cname, vals in game_box.items():
                    pts_i = vals["points"]
                    reb_i = vals["rebounds"]
                    ast_i = vals["assists"]
                    total_pts[cname] += pts_i
                    total_reb[cname] += reb_i
                    total_ast[cname] += ast_i
                    player_games_played[cname] += 1
                    player_clips_set[cname].add(proj_id)
                    game_rows.append(
                        {
                            "name": cname,
                            "color": player_colors.get(cname, "#FB923C"),
                            "points": pts_i,
                            "rebounds": reb_i,
                            "assists": ast_i,
                            "efficiency": _efficiency(pts_i, reb_i, ast_i),
                        }
                    )

                game_rows.sort(
                    key=lambda r: (-r["efficiency"], -r["points"], -r["rebounds"], -r["assists"], r["name"])
                )
                merged_games.append(
                    {
                        "index": global_game_idx,
                        "game_id": f"session_game_{global_game_idx}",
                        "label": f"第 {global_game_idx} 场",
                        "source_project_id": proj_id,
                        "source_project_name": proj_name,
                        "source_game_id": seg.game_id,
                        "start_sec": round(float(seg.start_sec), 2),
                        "end_sec": round(float(seg.end_sec), 2),
                        "roster": game_roster_canon,
                        "stats": game_rows,
                    }
                )
        elif result.total_stats:
            # Fallback if a telemetry file has total_stats without explicit GameSegments.
            for pid, st in result.total_stats.items():
                cname = pid_to_canon.get(pid, _canonical_name(pid, pid))
                total_pts[cname] += int(st.points)
                total_reb[cname] += int(st.rebounds)
                total_ast[cname] += int(st.assists)
                player_clips_set[cname].add(proj_id)

    all_names = sorted(set(total_pts.keys()) | set(total_reb.keys()) | set(total_ast.keys()))
    total_stats: dict[str, dict[str, Any]] = {}
    leaderboard: list[dict[str, Any]] = []

    for cname in all_names:
        pts_i = int(total_pts[cname])
        reb_i = int(total_reb[cname])
        ast_i = int(total_ast[cname])
        eff = _efficiency(pts_i, reb_i, ast_i)
        row = {
            "name": cname,
            "color": player_colors.get(cname, "#FB923C"),
            "points": pts_i,
            "rebounds": reb_i,
            "assists": ast_i,
            "games_played": int(player_games_played[cname]),
            "clips_played": len(player_clips_set[cname]),
            "efficiency": eff,
        }
        total_stats[cname] = row
        leaderboard.append(dict(row))

    leaderboard.sort(
        key=lambda r: (-r["efficiency"], -r["points"], -r["rebounds"], -r["assists"], r["name"])
    )

    def _pick_leader(metric_key: str, require_positive: bool = True) -> Optional[dict[str, Any]]:
        if not leaderboard:
            return None
        best = max(
            leaderboard,
            key=lambda r: (r[metric_key], r["efficiency"], r["points"], -leaderboard.index(r)),
        )
        if require_positive and best[metric_key] <= 0:
            return None
        return {
            "name": best["name"],
            "value": best[metric_key],
            "points": best["points"],
            "rebounds": best["rebounds"],
            "assists": best["assists"],
            "efficiency": best["efficiency"],
        }

    leaders = {
        "mvp": _pick_leader("efficiency", require_positive=True),
        "top_scorer": _pick_leader("points", require_positive=True),
        "top_rebounder": _pick_leader("rebounds", require_positive=True),
        "top_assister": _pick_leader("assists", require_positive=True),
    }

    for rank_idx, row in enumerate(leaderboard, start=1):
        row["rank"] = rank_idx
        tags: list[str] = []
        if leaders["mvp"] and leaders["mvp"]["name"] == row["name"]:
            tags.append("MVP")
        if leaders["top_scorer"] and leaders["top_scorer"]["name"] == row["name"]:
            tags.append("得分王")
        if leaders["top_rebounder"] and leaders["top_rebounder"]["name"] == row["name"]:
            tags.append("篮板王")
        if leaders["top_assister"] and leaders["top_assister"]["name"] == row["name"]:
            tags.append("助攻王")
        row["tags"] = tags

    return {
        "title": str(title),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "clip_count": len(clips_summary),
        "game_count": len(merged_games),
        "player_count": len(leaderboard),
        "total_duration_sec": round(total_duration_sec, 2),
        "leaders": leaders,
        "leaderboard": leaderboard,
        "total_stats": total_stats,
        "clips": clips_summary,
        "games": merged_games,
    }
