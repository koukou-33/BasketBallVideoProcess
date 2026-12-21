"""Unified command-line interface for BasketballVideoMaker.

Usage:
    python -m basketball_maker.cli demo [--output-dir output/demo] [--focus-player p1]
    python -m basketball_maker.cli calibrate --video <path> --output <calib.json>
    python -m basketball_maker.cli scan --video <path> --calibration <calib.json> --output-dir <dir>
    python -m basketball_maker.cli process --scan-dir <dir> [--roster <roster_confirmed.json>] [--output <out.mp4>]
    python -m basketball_maker.cli split --video <path> --output-dir <dir> [--cuts 63.5,140.0]
    python -m basketball_maker.cli merge-stats --telemetries a.json b.json --output merged.json [--title ...]
    python -m basketball_maker.cli analyze --video <path> --calibration <calib.json> --output <telemetry.json>
    python -m basketball_maker.cli render --video <path> --telemetry <telemetry.json> --output <out.mp4> [--focus-player <id>]
    python -m basketball_maker.cli run --video <path> [--output-dir output/run] [--confirm-players] [--focus-player <id>]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from .schema import AnalysisResult


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_result_summary(result: AnalysisResult) -> None:
    player_order = {p.id: idx for idx, p in enumerate(result.players)}
    print(f"  场次数量: {len(result.games)} 场")
    for g in result.games:
        ordered_roster = sorted(g.roster, key=lambda pid: (player_order.get(pid, 999), pid))
        print(
            f"    - 第 {g.index} 场 ({g.start_sec:.1f}s ~ {g.end_sec:.1f}s) | 阵容: {', '.join(ordered_roster)}"
        )
    print(f"  事件总数: {len(result.events)} 条 | 轨迹帧数: {len(result.frames)} 帧")
    if result.total_stats:
        names = {p.id: p.name for p in result.players}
        print("  全片累计数据:")
        ranked = sorted(
            result.total_stats.values(),
            key=lambda s: (
                -s.points,
                -s.rebounds,
                -s.assists,
                player_order.get(s.player_id, 999),
                s.player_id,
            ),
        )
        for st in ranked:
            pname = names.get(st.player_id, st.player_id)
            print(
                f"    - {pname} ({st.player_id}): {st.points} 分 / {st.rebounds} 板 / {st.assists} 助"
            )


def _print_roster_draft(draft: Any) -> None:
    candidates = sorted(draft.candidates, key=lambda c: (c.order, c.id))
    kept = sum(1 for c in candidates if c.included and not c.merge_into)
    print(f"  候选人员总数: {len(candidates)} 人 (默认保留 {kept} 人)")
    print("  序号 | ID   | 姓名       | 状态       | 帧数   | 时长    | 轨迹ID")
    print("  -----+------+------------+------------+--------+---------+----------------")
    for c in candidates:
        if not c.included:
            status = "[默认排除]"
        elif c.merge_into:
            status = f"[合并->{c.merge_into}]"
        else:
            status = "[保留]"
        tids = ",".join(str(t) for t in c.track_ids[:5])
        if len(c.track_ids) > 5:
            tids += f",+{len(c.track_ids) - 5}"
        print(
            f"  {c.order:>4d} | {c.id:<4s} | {c.name:<10s} | {status:<10s} | "
            f"{c.frame_count:>6d} | {c.duration_sec:>6.1f}s | {tids}"
        )


def _run_analysis_pipeline(
    video_path: Path,
    calibration_path: Path,
    telemetry_path: Path,
    scoring_rule: str = "2_3_fiba",
    model_path: str = "yolo11s.pt",
    ball_model_path: Optional[str] = None,
    avatars_dir: Optional[Path] = None,
    use_deep_reid: bool = False,
    device: Optional[str] = None,
    max_frames: Optional[int] = None,
    window_sec: float = 12.0,
    step_sec: float = 2.0,
    min_game_sec: float = 20.0,
) -> AnalysisResult:
    from .analytics import BasketballAnalyticsEngine
    from .calibration import load_calibration
    from .detector_tracker import HalfCourtDetectorTracker
    from .reid_segmentation import GameSegmenter, PlayerReIDClusterer

    t0 = time.perf_counter()
    print(f"[1/4] 加载球场标定: {calibration_path}")
    calib = load_calibration(calibration_path)

    print(f"[2/4] 运行 GPU 目标检测与多目标追踪 (model={model_path})...")
    tracker = HalfCourtDetectorTracker(
        model_path=model_path,
        ball_model_path=ball_model_path,
        device=device,
    )
    tracks = tracker.process_video(
        video_path=video_path,
        calibration=calib,
        max_frames=max_frames,
    )
    print(
        f"      完成追踪: {len(tracks.person_tracks)} 条轨迹片段, "
        f"{len(tracks.ball_dets)} 帧球体检测 ({time.perf_counter() - t0:.1f}s)"
    )

    t1 = time.perf_counter()
    if avatars_dir is None:
        avatars_dir = telemetry_path.parent / "avatars"
    print(f"[3/4] 球员外观 Re-ID 聚类与换人分场 (avatars -> {avatars_dir})...")
    reid = PlayerReIDClusterer(use_deep_embedding=use_deep_reid)
    players, track_to_player = reid.cluster(
        tracks, avatars_dir=avatars_dir, calibration=calib
    )
    segmenter = GameSegmenter(
        window_sec=window_sec,
        step_sec=step_sec,
        min_game_sec=min_game_sec,
    )
    games = segmenter.segment(tracks, track_to_player)
    print(
        f"      识别球员 {len(players)} 人, 自动划分 {len(games)} 场比赛 "
        f"({time.perf_counter() - t1:.1f}s)"
    )

    t2 = time.perf_counter()
    print(f"[4/4] 2D 球场映射、事件状态机与技术统计 (rule={scoring_rule})...")
    engine = BasketballAnalyticsEngine(calibration=calib, scoring_rule=scoring_rule)
    result = engine.analyze(
        raw_tracks=tracks,
        players=players,
        track_to_player=track_to_player,
        games=games,
        video_path=str(video_path.resolve()),
    )
    result.to_json(telemetry_path)
    print(f"      已保存分析数据 -> {telemetry_path} ({time.perf_counter() - t2:.1f}s)")
    _print_result_summary(result)
    return result


def _run_scan_stage(
    video_path: Path,
    calibration_path: Path,
    output_dir: Path,
    scoring_rule: str = "2_3_fiba",
    model_path: str = "yolo11s.pt",
    ball_model_path: Optional[str] = None,
    use_deep_reid: bool = False,
    device: Optional[str] = None,
    max_frames: Optional[int] = None,
    min_active_frames: int = 5,
) -> tuple[Any, dict[str, str]]:
    from .calibration import load_calibration
    from .detector_tracker import HalfCourtDetectorTracker
    from .reid_segmentation import PlayerReIDClusterer
    from .roster_checkpoint import build_roster_draft, save_scan_checkpoint

    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[Scan 1/3] 加载球场标定: {calibration_path}")
    calib = load_calibration(calibration_path)

    print(f"[Scan 2/3] 读取全部视频帧并运行 GPU 检测与追踪 (model={model_path})...")
    tracker = HalfCourtDetectorTracker(
        model_path=model_path,
        ball_model_path=ball_model_path,
        device=device,
    )
    tracks = tracker.process_video(
        video_path=video_path,
        calibration=calib,
        max_frames=max_frames,
    )
    print(
        f"           完成全帧扫描: {len(tracks.person_tracks)} 条轨迹片段, "
        f"{len(tracks.ball_dets)} 帧球体检测 ({time.perf_counter() - t0:.1f}s)"
    )

    t1 = time.perf_counter()
    avatars_dir = output_dir / "avatars"
    print(f"[Scan 3/3] 初始外观 Re-ID 聚类并生成球员确认单 (avatars -> {avatars_dir})...")
    reid = PlayerReIDClusterer(use_deep_embedding=use_deep_reid)
    players, track_to_player = reid.cluster(
        tracks, avatars_dir=avatars_dir, calibration=calib
    )
    draft = build_roster_draft(
        raw_tracks=tracks,
        players=players,
        track_to_player=track_to_player,
        video_path=str(video_path.resolve()),
        calibration_path=str(calibration_path.resolve()),
        scoring_rule=scoring_rule,
        min_active_frames=min_active_frames,
    )
    saved = save_scan_checkpoint(str(output_dir), tracks, calib, draft)
    print(f"           已保存扫描断点 ({time.perf_counter() - t1:.1f}s)")
    _print_roster_draft(draft)
    return draft, saved


def _run_process_stage(
    scan_dir: Path,
    roster_path: Optional[Path] = None,
    telemetry_path: Optional[Path] = None,
    output_mp4: Optional[Path] = None,
    focus_player_id: Optional[str] = None,
    scoring_rule: Optional[str] = None,
    window_sec: float = 12.0,
    step_sec: float = 2.0,
    min_game_sec: float = 20.0,
    outro_sec: float = 7.0,
    no_render: bool = False,
    prefer_nvenc: bool = True,
) -> tuple[AnalysisResult, Optional[str]]:
    from .analytics import BasketballAnalyticsEngine
    from .reid_segmentation import GameSegmenter
    from .renderer_9x16 import render_split_screen_video
    from .roster_checkpoint import apply_confirmed_roster, load_scan_checkpoint

    t0 = time.perf_counter()
    print(f"[Process 1/4] 加载全帧扫描断点: {scan_dir}")
    if roster_path is not None and not roster_path.is_file():
        raise FileNotFoundError(f"指定的确认名单文件不存在: {roster_path}")
    raw_tracks, calib, draft = load_scan_checkpoint(
        str(scan_dir), roster_path=roster_path
    )
    if roster_path is not None:
        print(f"              使用确认名单: {roster_path}")
    elif (scan_dir / "roster_confirmed.json").is_file():
        print(f"              自动加载已确认名单: {scan_dir / 'roster_confirmed.json'}")
    else:
        print(f"              使用扫描名单: {scan_dir / 'roster_draft.json'}")

    effective_rule = scoring_rule or draft.scoring_rule or "2_3_fiba"

    print("[Process 2/4] 应用球员确认、合并、剔除与排布顺序...")
    filtered_tracks, players, track_to_player = apply_confirmed_roster(raw_tracks, draft)
    print(
        f"              最终确认 {len(players)} 名球员: "
        + ", ".join(f"{p.name}({p.id})" for p in players)
    )

    print("[Process 3/4] 自动分场、2D 球场映射与技术统计 (免重扫视频帧)...")
    segmenter = GameSegmenter(
        window_sec=window_sec,
        step_sec=step_sec,
        min_game_sec=min_game_sec,
    )
    games = segmenter.segment(filtered_tracks, track_to_player)
    engine = BasketballAnalyticsEngine(calibration=calib, scoring_rule=effective_rule)
    result = engine.analyze(
        raw_tracks=filtered_tracks,
        players=players,
        track_to_player=track_to_player,
        games=games,
        video_path=draft.video_path,
    )

    out_telemetry = telemetry_path if telemetry_path is not None else (scan_dir / "telemetry.json")
    result.to_json(out_telemetry)
    print(f"              已保存分析数据 -> {out_telemetry} ({time.perf_counter() - t0:.1f}s)")
    _print_result_summary(result)

    if no_render:
        print("[Process 4/4] 已跳过视频渲染 (--no-render)")
        return result, None

    src_video = Path(draft.video_path)
    if not src_video.is_file():
        raise FileNotFoundError(f"原始视频文件不存在，无法渲染: {src_video}")

    if output_mp4 is None:
        stem = src_video.stem
        suffix = f"_{focus_player_id}" if focus_player_id else "_global"
        output_mp4 = scan_dir / f"{stem}_9x16{suffix}.mp4"

    t_render = time.perf_counter()
    mode_desc = f"聚焦球员 {focus_player_id}" if focus_player_id else "全局视角"
    print(f"[Process 4/4] 渲染 9:16 分屏视频 ({mode_desc}) -> {output_mp4} ...")
    rendered = render_split_screen_video(
        video_path=str(src_video),
        result=result,
        output_path=str(output_mp4),
        focus_player_id=focus_player_id,
        outro_sec=outro_sec,
        prefer_nvenc=prefer_nvenc,
    )
    print(f"[完成] 输出视频: {rendered} (渲染耗时 {time.perf_counter() - t_render:.1f}s)")
    return result, rendered


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------

def cmd_demo(args: argparse.Namespace) -> int:
    from .renderer_9x16 import render_split_screen_video
    from .synthetic_demo import generate_demo_dataset

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[Demo 1/2] 生成合成半场篮球示例视频与数据 (rule={args.scoring_rule})...")
    demo_video_path, result = generate_demo_dataset(
        output_dir=str(out_dir),
        scoring_rule=args.scoring_rule,
    )
    print(f"          示例视频: {demo_video_path} ({time.perf_counter() - t0:.1f}s)")
    _print_result_summary(result)

    out_mp4 = Path(args.output) if args.output else (out_dir / "demo_9x16.mp4")
    t1 = time.perf_counter()
    mode_desc = f"聚焦球员 {args.focus_player}" if args.focus_player else "全局视角"
    print(f"[Demo 2/2] 渲染 9:16 分屏视频 ({mode_desc}) -> {out_mp4} ...")
    rendered = render_split_screen_video(
        video_path=demo_video_path,
        result=result,
        output_path=str(out_mp4),
        focus_player_id=args.focus_player,
        outro_sec=args.outro_sec,
        prefer_nvenc=not args.no_nvenc,
    )
    print(f"[完成] 输出视频: {rendered} (耗时 {time.perf_counter() - t1:.1f}s)")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from .calibration import default_calibration, interactive_calibrate, save_calibration

    video_path = Path(args.video)
    out_path = Path(args.output)
    if not video_path.is_file():
        print(f"[错误] 视频文件不存在: {video_path}", file=sys.stderr)
        return 1

    if args.default:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        cap.release()
        calib = default_calibration(width=w, height=h)
        save_calibration(calib, out_path)
        print(f"[完成] 已生成默认球场标定 ({w}x{h}) -> {out_path}")
        return 0

    print(f"正在打开首帧交互标定窗口: {video_path}")
    print("提示: 依次点击 >=4 个可见 FIBA 关键点 -> 框选橙色篮筐 -> 框选篮板 -> 按 Enter 保存。")
    interactive_calibrate(video_path=video_path, output_json_path=out_path)
    print(f"[完成] 球场标定已保存 -> {out_path}")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    calib_path = Path(args.calibration)
    out_dir = Path(args.output_dir)
    if not video_path.is_file():
        print(f"[错误] 视频文件不存在: {video_path}", file=sys.stderr)
        return 1
    if not calib_path.is_file():
        print(f"[错误] 标定文件不存在: {calib_path}", file=sys.stderr)
        return 1

    _, saved = _run_scan_stage(
        video_path=video_path,
        calibration_path=calib_path,
        output_dir=out_dir,
        scoring_rule=args.scoring_rule,
        model_path=args.model,
        ball_model_path=args.ball_model,
        use_deep_reid=args.deep_reid,
        device=args.device,
        max_frames=args.max_frames,
        min_active_frames=args.min_active_frames,
    )
    sheet_path = saved.get("roster_sheet_path", str(out_dir / "roster_sheet.png"))
    draft_path = saved.get("roster_draft_path", str(out_dir / "roster_draft.json"))
    print("")
    print("[下一步：人工确认与排布球员]")
    print(f"  1. 查看球员总览图: {sheet_path}")
    print(f"  2. 按需编辑名单文件: {draft_path}")
    print("     (可修改 name 改名、included=false 剔除路人、merge_into 合并重复ID、order 调整排行顺位)")
    print("  3. 确认后执行处理与渲染（无需重扫视频帧）:")
    print(f"     python -m basketball_maker.cli process --scan-dir \"{out_dir}\"")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    scan_dir = Path(args.scan_dir)
    if not scan_dir.is_dir():
        print(f"[错误] 扫描目录不存在: {scan_dir}", file=sys.stderr)
        return 1

    roster_path = Path(args.roster) if args.roster else None
    telemetry_path = Path(args.telemetry) if args.telemetry else None
    output_mp4 = Path(args.output) if args.output else None

    _run_process_stage(
        scan_dir=scan_dir,
        roster_path=roster_path,
        telemetry_path=telemetry_path,
        output_mp4=output_mp4,
        focus_player_id=args.focus_player,
        scoring_rule=args.scoring_rule,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        min_game_sec=args.min_game_sec,
        outro_sec=args.outro_sec,
        no_render=args.no_render,
        prefer_nvenc=not args.no_nvenc,
    )
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    calib_path = Path(args.calibration)
    out_path = Path(args.output)
    if not video_path.is_file():
        print(f"[错误] 视频文件不存在: {video_path}", file=sys.stderr)
        return 1
    if not calib_path.is_file():
        print(f"[错误] 标定文件不存在: {calib_path}", file=sys.stderr)
        return 1

    avatars_dir = Path(args.avatars_dir) if args.avatars_dir else (out_path.parent / "avatars")
    _run_analysis_pipeline(
        video_path=video_path,
        calibration_path=calib_path,
        telemetry_path=out_path,
        scoring_rule=args.scoring_rule,
        model_path=args.model,
        ball_model_path=args.ball_model,
        avatars_dir=avatars_dir,
        use_deep_reid=args.deep_reid,
        device=args.device,
        max_frames=args.max_frames,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        min_game_sec=args.min_game_sec,
    )
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from .renderer_9x16 import render_split_screen_video

    video_path = Path(args.video)
    telemetry_path = Path(args.telemetry)
    out_path = Path(args.output)
    if not video_path.is_file():
        print(f"[错误] 视频文件不存在: {video_path}", file=sys.stderr)
        return 1
    if not telemetry_path.is_file():
        print(f"[错误] 数据文件不存在: {telemetry_path}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    print(f"加载已分析数据: {telemetry_path}")
    result = AnalysisResult.from_json(telemetry_path)
    mode_desc = f"聚焦球员 {args.focus_player}" if args.focus_player else "全局视角"
    print(f"开始渲染 9:16 分屏视频 ({mode_desc}) -> {out_path} ...")
    rendered = render_split_screen_video(
        video_path=str(video_path),
        result=result,
        output_path=str(out_path),
        focus_player_id=args.focus_player,
        outro_sec=args.outro_sec,
        prefer_nvenc=not args.no_nvenc,
    )
    print(f"[完成] 输出视频: {rendered} (耗时 {time.perf_counter() - t0:.1f}s)")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .calibration import default_calibration, interactive_calibrate, save_calibration
    from .renderer_9x16 import render_split_screen_video

    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"[错误] 视频文件不存在: {video_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem

    calib_path = Path(args.calibration) if args.calibration else (out_dir / f"{stem}_calibration.json")
    telemetry_path = Path(args.telemetry) if args.telemetry else (out_dir / f"{stem}_telemetry.json")
    suffix = f"_{args.focus_player}" if args.focus_player else "_global"
    out_mp4 = Path(args.output) if args.output else (out_dir / f"{stem}_9x16{suffix}.mp4")

    if not calib_path.is_file():
        if args.default_calibration:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            cap.release()
            save_calibration(default_calibration(width=w, height=h), calib_path)
            print(f"[标定] 已自动生成默认球场标定 -> {calib_path}")
        else:
            print(f"[标定] 未找到 {calib_path}，启动交互式首帧标定...")
            interactive_calibrate(video_path=video_path, output_json_path=calib_path)
    else:
        print(f"[标定] 复用已有标定文件: {calib_path}")

    # Two-stage interactive player confirmation mode
    if args.confirm_players:
        _, saved = _run_scan_stage(
            video_path=video_path,
            calibration_path=calib_path,
            output_dir=out_dir,
            scoring_rule=args.scoring_rule,
            model_path=args.model,
            ball_model_path=args.ball_model,
            use_deep_reid=args.deep_reid,
            device=args.device,
            max_frames=args.max_frames,
            min_active_frames=args.min_active_frames,
        )
        sheet_path = saved.get("roster_sheet_path", str(out_dir / "roster_sheet.png"))
        draft_path = saved.get("roster_draft_path", str(out_dir / "roster_draft.json"))
        print("")
        print(f"[暂停确认] 请查看球员总览图: {sheet_path}")
        print(f"           如需修改姓名 / 剔除路人 / 合并重复ID / 调整 order，请直接编辑: {draft_path}")
        try:
            ans = input("确认完毕后按 Enter 继续分析与渲染，输入 q 退出稍后继续: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "q"
        if ans in ("q", "quit", "exit"):
            print("已暂停。稍后确认完成后可运行（免重扫视频帧）：")
            print(f"  python -m basketball_maker.cli process --scan-dir \"{out_dir}\"")
            return 0

        _run_process_stage(
            scan_dir=out_dir,
            roster_path=None,
            telemetry_path=telemetry_path,
            output_mp4=out_mp4,
            focus_player_id=args.focus_player,
            scoring_rule=args.scoring_rule,
            window_sec=args.window_sec,
            step_sec=args.step_sec,
            min_game_sec=args.min_game_sec,
            outro_sec=args.outro_sec,
            no_render=False,
            prefer_nvenc=not args.no_nvenc,
        )
        return 0

    result = _run_analysis_pipeline(
        video_path=video_path,
        calibration_path=calib_path,
        telemetry_path=telemetry_path,
        scoring_rule=args.scoring_rule,
        model_path=args.model,
        ball_model_path=args.ball_model,
        avatars_dir=out_dir / "avatars",
        use_deep_reid=args.deep_reid,
        device=args.device,
        max_frames=args.max_frames,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        min_game_sec=args.min_game_sec,
    )

    t_render = time.perf_counter()
    mode_desc = f"聚焦球员 {args.focus_player}" if args.focus_player else "全局视角"
    print(f"[渲染] 合成 9:16 分屏视频 ({mode_desc}) -> {out_mp4} ...")
    rendered = render_split_screen_video(
        video_path=str(video_path),
        result=result,
        output_path=str(out_mp4),
        focus_player_id=args.focus_player,
        outro_sec=args.outro_sec,
        prefer_nvenc=not args.no_nvenc,
    )
    print(f"[全部完成] 输出视频: {rendered} (渲染耗时 {time.perf_counter() - t_render:.1f}s)")
    return 0


def _format_mmss_cli(sec: float) -> str:
    total = max(0, int(round(sec)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _parse_cut_points(cuts_str: str) -> list[float]:
    """Parse comma-separated timestamps in seconds ('63.5') or MM:SS ('1:03.5')."""
    pts: list[float] = []
    for raw in cuts_str.split(","):
        token = raw.strip()
        if not token:
            continue
        if ":" in token:
            parts = token.split(":")
            if len(parts) == 2:
                val = float(parts[0]) * 60.0 + float(parts[1])
            elif len(parts) == 3:
                val = float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
            else:
                raise ValueError(f"无法解析切分时间点: {token}")
        else:
            val = float(token)
        if val > 0.0:
            pts.append(round(val, 3))
    return sorted(set(pts))


def cmd_split(args: argparse.Namespace) -> int:
    from .video_splitter import detect_video_segments, split_video_segments

    video_path = Path(args.video)
    out_dir = Path(args.output_dir)
    if not video_path.is_file():
        print(f"[错误] 视频文件不存在: {video_path}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    if args.cuts:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[错误] 无法打开视频: {video_path}", file=sys.stderr)
            return 1
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        duration_sec = n_frames / fps if (fps > 0 and n_frames > 0) else 0.0
        if duration_sec <= 0.0:
            print(f"[错误] 无法读取视频时长: {video_path}", file=sys.stderr)
            return 1

        try:
            raw_cuts = _parse_cut_points(args.cuts)
        except ValueError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 1
        valid_cuts = [c for c in raw_cuts if 0.5 < c < duration_sec - 0.5]
        bounds = [0.0] + valid_cuts + [round(duration_sec, 3)]
        segments = [
            {
                "index": idx + 1,
                "start_sec": round(bounds[idx], 3),
                "end_sec": round(bounds[idx + 1], 3),
                "duration_sec": round(bounds[idx + 1] - bounds[idx], 3),
                "reason": "initial" if idx == 0 else "manual_cut",
            }
            for idx in range(len(bounds) - 1)
        ]
        print(f"[Split 1/2] 使用手动切分点 ({len(segments)} 段): {valid_cuts}")
    else:
        print(
            f"[Split 1/2] 自动检测镜头切换分段 "
            f"(min_sec={args.min_segment_sec}, threshold={args.threshold})..."
        )
        segments = detect_video_segments(
            str(video_path),
            min_segment_sec=args.min_segment_sec,
            scene_threshold=args.threshold,
            sample_fps=args.sample_fps,
        )
        print(f"            检测到 {len(segments)} 个独立镜头片段 ({time.perf_counter() - t0:.1f}s)")

    t1 = time.perf_counter()
    print(f"[Split 2/2] 导出分段视频 -> {out_dir} ...")
    exported = split_video_segments(str(video_path), segments, str(out_dir))
    print(f"[完成] 共导出 {len(exported)} 个片段 (耗时 {time.perf_counter() - t1:.1f}s):")
    for idx, seg in enumerate(exported, start=1):
        s_t = float(seg.get("start_sec", 0.0))
        e_t = float(seg.get("end_sec", 0.0))
        d_t = float(seg.get("duration_sec", max(0.0, e_t - s_t)))
        reason = seg.get("reason", "")
        out_p = seg.get("output_path", "")
        print(
            f"  - 片段 {seg.get('index', idx)}: "
            f"{_format_mmss_cli(s_t)} ~ {_format_mmss_cli(e_t)} ({d_t:.1f}s"
            + (f", {reason}" if reason else "")
            + f") -> {out_p}"
        )
    print("")
    print("提示: 可分别对每个片段执行 calibrate -> scan -> process，最后用 merge-stats 合并总榜。")
    return 0


def cmd_merge_stats(args: argparse.Namespace) -> int:
    from .video_splitter import merge_project_telemetry

    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw_path in enumerate(args.telemetries, start=1):
        tpath = Path(raw_path)
        if not tpath.is_file():
            print(f"[错误] 数据文件不存在: {tpath}", file=sys.stderr)
            return 1
        result = AnalysisResult.from_json(tpath)
        base_name = (
            tpath.parent.name
            if tpath.stem.lower() in ("telemetry", "demo_telemetry") and tpath.parent.name
            else tpath.stem
        )
        pid = base_name
        if pid in seen_ids:
            pid = f"{base_name}_{idx}"
        seen_ids.add(pid)
        entries.append({"project_id": pid, "name": base_name, "telemetry": result})

    name_aliases: dict[str, str] = {}
    for pair in (args.alias or []):
        if "=" not in pair:
            print(f"[警告] 忽略无效别名格式（应为 旧名=新名）: {pair}", file=sys.stderr)
            continue
        src_name, dst_name = pair.split("=", 1)
        src_name, dst_name = src_name.strip(), dst_name.strip()
        if src_name and dst_name:
            name_aliases[src_name] = dst_name

    report = merge_project_telemetry(
        entries,
        title=args.title,
        name_aliases=name_aliases or None,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"[完成] 已合并 {len(entries)} 个片段统计 -> {out_path}")
    print(f"  标题: {report.get('title', args.title)}")
    clips = report.get("clips", [])
    games = report.get("games", [])
    print(f"  汇总规模: {len(clips)} 个视频片段 / {len(games)} 场比赛")

    leaders = report.get("leaders", {}) or {}
    if leaders:
        leader_parts: list[str] = []
        for key, label in (
            ("mvp", "MVP"),
            ("top_scorer", "得分王"),
            ("top_rebounder", "篮板王"),
            ("top_assister", "助攻王"),
        ):
            item = leaders.get(key)
            if isinstance(item, dict) and item.get("name"):
                leader_parts.append(f"{label}: {item['name']}")
        if leader_parts:
            print("  荣誉领跑: " + " | ".join(leader_parts))

    leaderboard = report.get("leaderboard", []) or []
    if leaderboard:
        print("  合并总榜:")
        print("    排名 | 球员       | 得分 | 篮板 | 助攻")
        print("    -----+------------+------+------+-----")
        for rank, row in enumerate(leaderboard, start=1):
            pname = str(row.get("name", row.get("player_id", "")))
            pts = int(row.get("points", 0))
            reb = int(row.get("rebounds", 0))
            ast = int(row.get("assists", 0))
            print(f"    #{rank:<3d} | {pname:<10s} | {pts:>4d} | {reb:>4d} | {ast:>4d}")

    if clips:
        print("  各分段明细:")
        for c in clips:
            cname = c.get("name", c.get("project_id", ""))
            g_cnt = c.get("game_count", len(c.get("games", [])))
            dur = float(c.get("duration_sec", 0.0))
            print(f"    - {cname}: {g_cnt} 场 ({dur:.1f}s)")
    return 0


def cmd_shot3d(args: argparse.Namespace) -> int:
    """Render a 3D court bullet-time shot close-up highlight (SMPL / Xbot / capsule)."""
    from .shot_3d_closeup import ShotHighlightSpec, generate_shot_3d_closeup

    video_path = Path(args.video)
    telemetry_path = Path(args.telemetry)
    output_path = Path(args.output)
    if not video_path.is_file():
        raise FileNotFoundError(f"输入视频不存在: {video_path}")
    if not telemetry_path.is_file():
        raise FileNotFoundError(f"分析结果 telemetry.json 不存在: {telemetry_path}")

    res = generate_shot_3d_closeup(
        ShotHighlightSpec(
            video_path=video_path,
            telemetry_path=telemetry_path,
            output_path=output_path,
            event_id=args.event_id,
            focus_player_id=args.focus_player,
            t_release=args.t_release,
            t_swish=args.t_swish,
            layout=args.layout,
            body_model=args.body_model,
            use_nvenc=not args.no_nvenc,
        )
    )
    print(f"[shot3d] 3D 进球特写生成完成: {res['output_path']}")
    print(
        f"  球员={res['shooter']} | +{res['points']}分 | 打板={res['is_bank_shot']} | "
        f"距离={res['distance_m']}m | 弧顶={res['apex_z_m']}m | 入筐角={res['entry_deg']}° | "
        f"时长={res['duration_sec']}s"
    )
    return 0


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m basketball_maker.cli",
        description="固定机位半场篮球 AI 分析与 9:16 分屏战术视频生成工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. demo
    p_demo = sub.add_parser("demo", help="生成合成半场示例视频并直接渲染 9:16 成品 MP4")
    p_demo.add_argument("--output-dir", default="output/demo", help="输出目录 (默认: output/demo)")
    p_demo.add_argument("--output", default=None, help="自定义输出 MP4 路径")
    p_demo.add_argument("--focus-player", default=None, help="聚焦球员 ID 或姓名 (如 p1 / 小王)")
    p_demo.add_argument(
        "--scoring-rule",
        choices=["1_2_pickup", "2_3_fiba"],
        default="1_2_pickup",
        help="计分规则 (默认: 1_2_pickup)",
    )
    p_demo.add_argument("--outro-sec", type=float, default=7.0, help="片尾数据汇总卡片时长(秒)")
    p_demo.add_argument("--no-nvenc", action="store_true", help="禁用 NVENC，强制使用 CPU libx264")
    p_demo.set_defaults(func=cmd_demo)

    # 2. calibrate
    p_cal = sub.add_parser("calibrate", help="首帧交互式半场球场关键点与篮筐标定")
    p_cal.add_argument("--video", required=True, help="输入半场视频路径")
    p_cal.add_argument("--output", required=True, help="输出标定 JSON 路径")
    p_cal.add_argument("--default", action="store_true", help="非交互模式：生成默认球场标定")
    p_cal.set_defaults(func=cmd_calibrate)

    # 3. scan (Stage 1 of two-stage post-scan player confirmation)
    p_scan = sub.add_parser(
        "scan",
        help="阶段 1：读取全部视频帧完成追踪与初步 Re-ID，生成球员确认图与草稿名单",
    )
    p_scan.add_argument("--video", required=True, help="输入半场视频路径")
    p_scan.add_argument("--calibration", required=True, help="球场标定 JSON 路径")
    p_scan.add_argument("--output-dir", required=True, help="扫描断点与确认文件输出目录")
    p_scan.add_argument(
        "--scoring-rule",
        choices=["1_2_pickup", "2_3_fiba"],
        default="2_3_fiba",
        help="默认计分规则 (默认: 2_3_fiba)",
    )
    p_scan.add_argument("--model", default="yolo11s.pt", help="YOLO 权重路径 (默认: yolo11s.pt)")
    p_scan.add_argument("--ball-model", default=None, help="可选专用篮球检测权重路径")
    p_scan.add_argument("--deep-reid", action="store_true", help="启用 torchvision ResNet18 深度外观特征")
    p_scan.add_argument("--device", default=None, help="推理设备 (默认自动选择 cuda:0 / cpu)")
    p_scan.add_argument("--max-frames", type=int, default=None, help="仅处理前 N 帧 (调试用)")
    p_scan.add_argument("--min-active-frames", type=int, default=5, help="低于该帧数的短轨默认标记排除")
    p_scan.set_defaults(func=cmd_scan)

    # 4. process (Stage 2 of two-stage post-scan player confirmation)
    p_proc = sub.add_parser(
        "process",
        help="阶段 2：读取人工确认与排布后的名单，执行分场统计与 9:16 渲染（免重扫视频帧）",
    )
    p_proc.add_argument("--scan-dir", required=True, help="scan 阶段生成的断点目录")
    p_proc.add_argument("--roster", default=None, help="自定义已确认名单 JSON 路径 (默认读取 roster_confirmed.json 或 roster_draft.json)")
    p_proc.add_argument("--telemetry", default=None, help="自定义输出 telemetry.json 路径")
    p_proc.add_argument("--output", default=None, help="自定义输出 9:16 MP4 路径")
    p_proc.add_argument("--focus-player", default=None, help="聚焦球员 ID 或姓名 (留空为全局视角)")
    p_proc.add_argument(
        "--scoring-rule",
        choices=["1_2_pickup", "2_3_fiba"],
        default=None,
        help="覆盖计分规则 (默认沿用扫描阶段配置)",
    )
    p_proc.add_argument("--window-sec", type=float, default=12.0, help="分场滑动窗口长度(秒)")
    p_proc.add_argument("--step-sec", type=float, default=2.0, help="分场滑动步长(秒)")
    p_proc.add_argument("--min-game-sec", type=float, default=20.0, help="单场最短时长(秒)")
    p_proc.add_argument("--outro-sec", type=float, default=7.0, help="片尾数据汇总卡片时长(秒)")
    p_proc.add_argument("--no-render", action="store_true", help="仅生成 telemetry.json，不渲染视频")
    p_proc.add_argument("--no-nvenc", action="store_true", help="禁用 NVENC，强制使用 CPU libx264")
    p_proc.set_defaults(func=cmd_process)

    # 5. analyze
    p_ana = sub.add_parser("analyze", help="运行 GPU 追踪、Re-ID、自动分场与技术统计并导出 JSON")
    p_ana.add_argument("--video", required=True, help="输入半场视频路径")
    p_ana.add_argument("--calibration", required=True, help="球场标定 JSON 路径")
    p_ana.add_argument("--output", required=True, help="输出分析数据 telemetry.json 路径")
    p_ana.add_argument(
        "--scoring-rule",
        choices=["1_2_pickup", "2_3_fiba"],
        default="2_3_fiba",
        help="计分规则 (默认: 2_3_fiba)",
    )
    p_ana.add_argument("--model", default="yolo11s.pt", help="YOLO 权重路径 (默认: yolo11s.pt)")
    p_ana.add_argument("--ball-model", default=None, help="可选专用篮球检测权重路径")
    p_ana.add_argument("--avatars-dir", default=None, help="球员头像输出目录")
    p_ana.add_argument("--deep-reid", action="store_true", help="启用 torchvision ResNet18 深度外观特征")
    p_ana.add_argument("--device", default=None, help="推理设备 (默认自动选择 cuda:0 / cpu)")
    p_ana.add_argument("--max-frames", type=int, default=None, help="仅处理前 N 帧 (调试用)")
    p_ana.add_argument("--window-sec", type=float, default=12.0, help="分场滑动窗口长度(秒)")
    p_ana.add_argument("--step-sec", type=float, default=2.0, help="分场滑动步长(秒)")
    p_ana.add_argument("--min-game-sec", type=float, default=20.0, help="单场最短时长(秒)")
    p_ana.set_defaults(func=cmd_analyze)

    # 6. render
    p_ren = sub.add_parser("render", help="基于已有 telemetry.json 渲染 9:16 分屏视频（切换球员免重算）")
    p_ren.add_argument("--video", required=True, help="原始半场视频路径")
    p_ren.add_argument("--telemetry", required=True, help="分析结果 telemetry.json 路径")
    p_ren.add_argument("--output", required=True, help="输出 9:16 MP4 路径")
    p_ren.add_argument("--focus-player", default=None, help="聚焦球员 ID 或姓名 (留空为全局视角)")
    p_ren.add_argument("--outro-sec", type=float, default=7.0, help="片尾数据汇总卡片时长(秒)")
    p_ren.add_argument("--no-nvenc", action="store_true", help="禁用 NVENC，强制使用 CPU libx264")
    p_ren.set_defaults(func=cmd_render)

    # 7. run (end-to-end, optionally pausing for player confirmation)
    p_run = sub.add_parser("run", help="一键全流程：自动标定(若缺失) + GPU 分析 + 9:16 分屏渲染")
    p_run.add_argument("--video", required=True, help="输入半场视频路径")
    p_run.add_argument("--output-dir", default="output/run", help="输出目录 (默认: output/run)")
    p_run.add_argument("--calibration", default=None, help="指定标定 JSON 路径")
    p_run.add_argument("--telemetry", default=None, help="指定分析 JSON 输出路径")
    p_run.add_argument("--output", default=None, help="指定最终 9:16 MP4 输出路径")
    p_run.add_argument("--focus-player", default=None, help="聚焦球员 ID 或姓名 (留空为全局视角)")
    p_run.add_argument(
        "--scoring-rule",
        choices=["1_2_pickup", "2_3_fiba"],
        default="2_3_fiba",
        help="计分规则 (默认: 2_3_fiba)",
    )
    p_run.add_argument("--model", default="yolo11s.pt", help="YOLO 权重路径 (默认: yolo11s.pt)")
    p_run.add_argument("--ball-model", default=None, help="可选专用篮球检测权重路径")
    p_run.add_argument("--deep-reid", action="store_true", help="启用 torchvision ResNet18 深度外观特征")
    p_run.add_argument("--device", default=None, help="推理设备 (默认自动选择 cuda:0 / cpu)")
    p_run.add_argument("--max-frames", type=int, default=None, help="仅处理前 N 帧 (调试用)")
    p_run.add_argument("--min-active-frames", type=int, default=5, help="低于该帧数的短轨默认标记排除")
    p_run.add_argument("--window-sec", type=float, default=12.0, help="分场滑动窗口长度(秒)")
    p_run.add_argument("--step-sec", type=float, default=2.0, help="分场滑动步长(秒)")
    p_run.add_argument("--min-game-sec", type=float, default=20.0, help="单场最短时长(秒)")
    p_run.add_argument("--outro-sec", type=float, default=7.0, help="片尾数据汇总卡片时长(秒)")
    p_run.add_argument("--default-calibration", action="store_true", help="无标定时使用默认球场标定")
    p_run.add_argument(
        "--confirm-players",
        action="store_true",
        help="全帧扫描后暂停并生成 roster_sheet.png，待人工确认/排布球员后再执行统计与渲染",
    )
    p_run.add_argument("--no-nvenc", action="store_true", help="禁用 NVENC，强制使用 CPU libx264")
    p_run.set_defaults(func=cmd_run)

    # 8. split (multi-segment camera-cut video splitting)
    p_split = sub.add_parser(
        "split",
        help="自动检测机位/镜头切换（或按手动切分点）将长视频无损拆分为多个独立半场片段",
    )
    p_split.add_argument("--video", required=True, help="输入长视频路径")
    p_split.add_argument("--output-dir", required=True, help="拆分片段 MP4 输出目录")
    p_split.add_argument(
        "--cuts",
        default=None,
        help="可选手动切分时间点，逗号分隔，支持秒或 MM:SS (如 63.5,140.0 或 1:03.5,2:20)",
    )
    p_split.add_argument("--min-segment-sec", type=float, default=8.0, help="单段最短时长(秒，默认 8.0)")
    p_split.add_argument("--threshold", type=float, default=0.34, help="镜头切换检测灵敏度阈值 (默认 0.34)")
    p_split.add_argument("--sample-fps", type=float, default=2.0, help="镜头检测采样帧率 (默认 2.0)")
    p_split.set_defaults(func=cmd_split)

    # 9. merge-stats (multi-clip telemetry stats merging)
    p_merge = sub.add_parser(
        "merge-stats",
        help="将多个独立处理片段的 telemetry.json 按球员姓名合并为统一全场总榜",
    )
    p_merge.add_argument(
        "--telemetries",
        nargs="+",
        required=True,
        help="多个分段分析结果 telemetry.json 路径（按时间顺序传入）",
    )
    p_merge.add_argument("--output", required=True, help="输出合并统计 JSON 路径")
    p_merge.add_argument("--title", default="合并多段比赛统计", help="合并会话标题")
    p_merge.add_argument(
        "--alias",
        action="append",
        default=None,
        help="可选姓名映射（可多次指定），格式 旧名=新名，如 --alias 老张=张哥",
    )
    p_merge.set_defaults(func=cmd_merge_stats)

    # 10. shot3d (3D court modeling & SMPL/Xbot bullet-time shot close-up highlight)
    p_3d = sub.add_parser(
        "shot3d",
        help="基于单次进球生成 3D 球场建模 + SMPL/素模人体子弹时间特写（支持 9:16 上下同屏与自动打板识别）",
    )
    p_3d.add_argument("--video", required=True, help="原始半场视频路径")
    p_3d.add_argument("--telemetry", required=True, help="分析结果 telemetry.json 路径")
    p_3d.add_argument("--output", required=True, help="输出 3D 特写 MP4 路径")
    p_3d.add_argument("--event-id", default=None, help="指定进球事件 ID (如 ev_0005；留空则取首个匹配进球)")
    p_3d.add_argument("--focus-player", default=None, help="聚焦球员 ID (如 p4)")
    p_3d.add_argument("--t-release", type=float, default=None, help="可选手动微调出手时刻(秒)")
    p_3d.add_argument("--t-swish", type=float, default=None, help="可选手动微调入网时刻(秒)")
    p_3d.add_argument(
        "--layout",
        choices=["split_9x16", "cut_16x9"],
        default="split_9x16",
        help="排版模式：split_9x16 上下同屏同步(默认) 或 cut_16x9 四幕电影转场",
    )
    p_3d.add_argument(
        "--body-model",
        choices=["smpl", "xbot", "capsule"],
        default="smpl",
        help="3D 人体模型：smpl(单目真实6890顶点SMPL，默认) / xbot(67骨骼雕塑素模) / capsule(轻量几何)",
    )
    p_3d.add_argument("--no-nvenc", action="store_true", help="禁用 NVENC，强制使用 CPU libx264")
    p_3d.set_defaults(func=cmd_shot3d)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
