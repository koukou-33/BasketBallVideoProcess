import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/scheduler.dart';
import 'package:provider/provider.dart';
import 'package:video_player/video_player.dart';

import '../models/telemetry.dart';
import '../services/api_client.dart';
import '../theme/broadcast_theme.dart';
import '../widgets/court_2d_painter.dart';
import '../widgets/stats_panel.dart';
import 'calibration_screen.dart';
import 'player_review_screen.dart';

/// Exact 9:16 vertical split-screen interactive player in Arena Graphite & Hardwood Orange:
/// - Flush 16:9 top video (`y = 0`, zero letterbox bars) + AR focus halo + top-right editorial toast
/// - Clean `1px`-divided status strip (`第 1 场 · 00:04 / 00:24` | `聚焦 · 小王  1/2分制`)
/// - Hairline-divided lower stage: 2D FIBA Half-Court (left) + Live Telemetry (right)
/// - Compact bottom scrubber & connected game selector
class SplitPreviewScreen extends StatefulWidget {
  const SplitPreviewScreen({
    super.key,
    required this.project,
    required this.initialAnalysis,
  });

  final ProjectSummary project;
  final AnalysisResult initialAnalysis;

  @override
  State<SplitPreviewScreen> createState() => _SplitPreviewScreenState();
}

class _SplitPreviewScreenState extends State<SplitPreviewScreen>
    with SingleTickerProviderStateMixin {
  late AnalysisResult _analysis;
  late Ticker _ticker;

  VideoPlayerController? _videoController;
  bool _videoReady = false;

  bool _isPlaying = true;
  double _currentTime = 0.0;
  Duration _lastTick = Duration.zero;
  double _pulsePhase = 0.0;

  String? _selectedPlayerId;
  String _selectedGameScope = '';

  @override
  void initState() {
    super.initState();
    _analysis = widget.initialAnalysis;
    _initVideoIfAvailable();
    _ticker = createTicker(_onTick)..start();
  }

  Future<void> _initVideoIfAvailable() async {
    final api = context.read<ApiClient>();
    if (!api.isConnected ||
        widget.project.isOfflineDemo ||
        !widget.project.hasVideo) {
      return;
    }
    try {
      final controller = VideoPlayerController.networkUrl(
        Uri.parse(api.sourceVideoUrl(widget.project.projectId)),
      );
      await controller.initialize();
      await controller.setLooping(true);
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() {
        _videoController = controller;
        _videoReady = true;
      });
      if (_isPlaying) {
        await controller.play();
      }
    } catch (_) {
      // Fall back to calibrated camera canvas
    }
  }

  void _onTick(Duration elapsed) {
    final dt = _lastTick == Duration.zero
        ? 0.0
        : (elapsed - _lastTick).inMicroseconds / 1e6;
    _lastTick = elapsed;

    final duration = math.max(1.0, _analysis.meta.durationSec);
    double nextTime = _currentTime;

    if (_videoReady &&
        _videoController != null &&
        _videoController!.value.isInitialized) {
      nextTime = _videoController!.value.position.inMilliseconds / 1000.0;
    } else if (_isPlaying) {
      nextTime = _currentTime + dt;
      if (nextTime >= duration) {
        nextTime = nextTime % duration;
      }
    }

    setState(() {
      _currentTime = nextTime.clamp(0.0, duration);
      _pulsePhase = (_pulsePhase + dt * 0.9) % 1.0;
    });
  }

  @override
  void dispose() {
    _ticker.dispose();
    _videoController?.dispose();
    super.dispose();
  }

  void _togglePlayPause() {
    setState(() => _isPlaying = !_isPlaying);
    if (_videoReady && _videoController != null) {
      if (_isPlaying) {
        _videoController!.play();
      } else {
        _videoController!.pause();
      }
    }
  }

  void _seekTo(double sec) {
    final clamped =
        sec.clamp(0.0, math.max(1.0, _analysis.meta.durationSec)).toDouble();
    setState(() => _currentTime = clamped);
    if (_videoReady && _videoController != null) {
      _videoController!
          .seekTo(Duration(milliseconds: (clamped * 1000).round()));
    }
  }

  Future<void> _openPlayerReview() async {
    final wasPlaying = _isPlaying;
    if (wasPlaying) _togglePlayPause();
    final updated = await Navigator.push<AnalysisResult>(
      context,
      MaterialPageRoute<AnalysisResult>(
        builder: (_) => PlayerReviewScreen(
          project: widget.project,
          analysis: _analysis,
        ),
      ),
    );
    if (!mounted) return;
    if (updated != null) {
      setState(() => _analysis = updated);
    }
    if (wasPlaying) _togglePlayPause();
  }

  void _showExportSheet() {
    showModalBottomSheet<void>(
      context: context,
      backgroundColor: BroadcastColors.surfacePanel,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(14)),
      ),
      builder: (_) => _ExportMp4Sheet(
        project: widget.project,
        analysis: _analysis,
        initialFocusPlayerId: _selectedPlayerId,
      ),
    );
  }

  void _showShot3DSheet() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      backgroundColor: BroadcastColors.surfacePanel,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(14)),
      ),
      builder: (_) => _Shot3DHighlightSheet(
        project: widget.project,
        analysis: _analysis,
        initialFocusPlayerId: _selectedPlayerId,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final frame = _analysis.interpolateFrame(_currentTime);
    final activeGame = _analysis.gameAt(_currentTime);
    final duration = math.max(1.0, _analysis.meta.durationSec);
    final recentToasts = _analysis.recentEventsAt(_currentTime, windowSec: 2.5);
    final topToast = recentToasts.isNotEmpty ? recentToasts.first : null;
    final selectedPlayer = _selectedPlayerId == null
        ? null
        : _analysis.playerById(_selectedPlayerId!);

    return Scaffold(
      backgroundColor: BroadcastColors.bgBase,
      appBar: AppBar(
        toolbarHeight: 46,
        title: Text(
          widget.project.name,
          style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w800),
          overflow: TextOverflow.ellipsis,
        ),
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1),
        ),
        actions: [
          TextButton(
            onPressed: () {
              Navigator.push(
                context,
                MaterialPageRoute<void>(
                  builder: (_) => CalibrationScreen(project: widget.project),
                ),
              );
            },
            child: const Text(
              '标定',
              style: TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.w600,
                color: BroadcastColors.textSecondary,
              ),
            ),
          ),
          TextButton(
            onPressed: _openPlayerReview,
            child: const Text(
              '球员排布',
              style: TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.w600,
                color: BroadcastColors.textSecondary,
              ),
            ),
          ),
          TextButton(
            onPressed: _showShot3DSheet,
            child: const Text(
              '3D特写',
              style: TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.w700,
                color: BroadcastColors.accentOrange,
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.only(right: 10, left: 4),
            child: ElevatedButton(
              onPressed: _showExportSheet,
              style: ElevatedButton.styleFrom(
                padding:
                    const EdgeInsets.symmetric(horizontal: 12, vertical: 0),
                minimumSize: const Size(0, 32),
              ),
              child: const Text('导出视频', style: TextStyle(fontSize: 13)),
            ),
          ),
        ],
      ),
      body: SafeArea(
        top: false,
        child: Center(
          child: AspectRatio(
            aspectRatio: 9 / 16,
            child: Container(
              decoration: const BoxDecoration(
                color: BroadcastColors.bgBase,
                border: Border.symmetric(
                  vertical: BorderSide(
                    color: BroadcastColors.borderSubtle,
                    width: 1,
                  ),
                ),
              ),
              child: Column(
                children: [
                  // 1. #1 HERO REAL VIDEO (~45% height, clean cover framing, zero letterbox bars)
                  Expanded(
                    flex: 46,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        if (_videoReady && _videoController != null)
                          FittedBox(
                            fit: BoxFit.cover,
                            clipBehavior: Clip.hardEdge,
                            child: SizedBox(
                              width: _videoController!.value.size.width,
                              height: _videoController!.value.size.height,
                              child: VideoPlayer(_videoController!),
                            ),
                          )
                        else
                          CustomPaint(
                            painter: _SimulatedCameraPainter(
                              analysis: _analysis,
                              frame: frame,
                            ),
                          ),
                        // Real-time AR focus halo overlay
                        CustomPaint(
                          painter: _ArHaloOverlayPainter(
                            frame: frame,
                            playersMeta: {
                              for (final p in _analysis.players) p.id: p,
                            },
                            selectedPlayerId: _selectedPlayerId,
                            pulsePhase: _pulsePhase,
                          ),
                        ),
                        // Top-right editorial broadcast toast (3px left accent bar, zero pill outline)
                        if (topToast != null)
                          Positioned(
                            top: 10,
                            right: 10,
                            child: _buildEditorialToast(topToast),
                          ),
                      ],
                    ),
                  ),

                  // 2. QUIET SINGLE-LINE DIVIDER
                  Container(
                    height: 34,
                    decoration: const BoxDecoration(
                      color: BroadcastColors.bgHeader,
                      border: Border(
                        top: BorderSide(color: BroadcastColors.borderSubtle),
                        bottom: BorderSide(color: BroadcastColors.borderSubtle),
                      ),
                    ),
                    padding: const EdgeInsets.symmetric(horizontal: 12),
                    child: Row(
                      children: [
                        Text(
                          '第 ${activeGame?.index ?? 1} 场',
                          style: const TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w800,
                            color: BroadcastColors.textPrimary,
                          ),
                        ),
                        const SizedBox(width: 10),
                        Text(
                          '${BroadcastColors.formatMmSs(_currentTime)} / ${BroadcastColors.formatMmSs(duration)}',
                          style: const TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w600,
                            color: BroadcastColors.textSecondary,
                            fontFeatures: [FontFeature.tabularFigures()],
                          ),
                        ),
                        const Spacer(),
                        if (selectedPlayer != null) ...[
                          Container(
                            width: 7,
                            height: 7,
                            decoration: BoxDecoration(
                              color:
                                  BroadcastColors.parseHex(selectedPlayer.color),
                              shape: BoxShape.circle,
                            ),
                          ),
                          const SizedBox(width: 6),
                          Text(
                            '聚焦 · ${selectedPlayer.name}',
                            style: const TextStyle(
                              fontSize: 13,
                              fontWeight: FontWeight.w700,
                              color: BroadcastColors.textPrimary,
                            ),
                          ),
                        ] else
                          const Text(
                            '全局视角',
                            style: TextStyle(
                              fontSize: 13,
                              fontWeight: FontWeight.w600,
                              color: BroadcastColors.textSecondary,
                            ),
                          ),
                        const SizedBox(width: 10),
                        Text(
                          BroadcastColors.scoringRuleLabel(
                            _analysis.meta.scoringRule,
                          ),
                          style: const TextStyle(
                            fontSize: 12,
                            color: BroadcastColors.textSecondary,
                          ),
                        ),
                      ],
                    ),
                  ),

                  // 3. CALM 2-PANE LOWER SPLIT (50/50 separated by 1px vertical hairline)
                  Expanded(
                    flex: 54,
                    child: Row(
                      children: [
                        Expanded(
                          flex: 50,
                          child: Court2DWidget(
                            analysis: _analysis,
                            currentTime: _currentTime,
                            selectedPlayerId: _selectedPlayerId,
                            pulsePhase: _pulsePhase,
                            onPlayerTap: (pid) =>
                                setState(() => _selectedPlayerId = pid),
                          ),
                        ),
                        Expanded(
                          flex: 50,
                          child: StatsPanel(
                            analysis: _analysis,
                            currentTime: _currentTime,
                            selectedGameScope: _selectedGameScope,
                            selectedPlayerId: _selectedPlayerId,
                            onGameScopeChanged: (scope) {
                              setState(() => _selectedGameScope = scope);
                              if (scope != 'all') {
                                final seg = _analysis.games
                                    .where((g) => g.gameId == scope)
                                    .firstOrNull;
                                if (seg != null) _seekTo(seg.startSec);
                              }
                            },
                            onSelectPlayer: (pid) =>
                                setState(() => _selectedPlayerId = pid),
                            onEventTap: (ev) =>
                                _seekTo(math.max(0.0, ev.t - 1.2)),
                          ),
                        ),
                      ],
                    ),
                  ),

                  // 4. COMPACT BOTTOM PLAYBACK BAR
                  Container(
                    decoration: const BoxDecoration(
                      color: BroadcastColors.bgHeader,
                      border: Border(
                        top: BorderSide(color: BroadcastColors.borderSubtle),
                      ),
                    ),
                    padding: const EdgeInsets.fromLTRB(8, 4, 10, 6),
                    child: Row(
                      children: [
                        IconButton(
                          padding: EdgeInsets.zero,
                          constraints: const BoxConstraints(
                            minWidth: 34,
                            minHeight: 34,
                          ),
                          onPressed: _togglePlayPause,
                          icon: Icon(
                            _isPlaying
                                ? Icons.pause_rounded
                                : Icons.play_arrow_rounded,
                            color: BroadcastColors.accentGold,
                            size: 26,
                          ),
                        ),
                        Expanded(
                          child: SliderTheme(
                            data: SliderTheme.of(context).copyWith(
                              trackHeight: 2.5,
                              thumbShape: const RoundSliderThumbShape(
                                enabledThumbRadius: 5.5,
                              ),
                              overlayShape: const RoundSliderOverlayShape(
                                overlayRadius: 11,
                              ),
                            ),
                            child: Slider(
                              value: _currentTime.clamp(0.0, duration),
                              min: 0.0,
                              max: duration,
                              activeColor: BroadcastColors.accentOrange,
                              inactiveColor: BroadcastColors.borderBright,
                              onChanged: _seekTo,
                            ),
                          ),
                        ),
                        if (_analysis.games.isNotEmpty)
                          Container(
                            decoration: BoxDecoration(
                              color: BroadcastColors.bgBase,
                              borderRadius: BorderRadius.circular(6),
                              border: Border.all(
                                color: BroadcastColors.borderSubtle,
                              ),
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                for (int i = 0; i < _analysis.games.length; i++) ...[
                                  if (i > 0)
                                    Container(
                                      width: 1,
                                      height: 22,
                                      color: BroadcastColors.borderSubtle,
                                    ),
                                  InkWell(
                                    onTap: () {
                                      final g = _analysis.games[i];
                                      setState(() => _selectedGameScope = g.gameId);
                                      _seekTo(g.startSec);
                                    },
                                    child: Container(
                                      padding: const EdgeInsets.symmetric(
                                        horizontal: 8,
                                        vertical: 4,
                                      ),
                                      color: activeGame?.gameId ==
                                              _analysis.games[i].gameId
                                          ? BroadcastColors.surfaceCard
                                          : Colors.transparent,
                                      child: Text(
                                        '第${_analysis.games[i].index}场',
                                        style: TextStyle(
                                          fontSize: 12,
                                          fontWeight: FontWeight.w700,
                                          color: activeGame?.gameId ==
                                                  _analysis.games[i].gameId
                                              ? BroadcastColors.accentGold
                                              : BroadcastColors.textSecondary,
                                        ),
                                      ),
                                    ),
                                  ),
                                ],
                              ],
                            ),
                          ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  /// Editorial top-right broadcast banner (3px solid left accent bar, sharp dark scrim).
  Widget _buildEditorialToast(GameEvent ev) {
    final color = switch (ev.type.toUpperCase()) {
      'SCORE' => BroadcastColors.accentOrange,
      'REBOUND' => BroadcastColors.accentCyan,
      'ASSIST' => BroadcastColors.accentEmerald,
      _ => BroadcastColors.accentCoral,
    };
    final label = switch (ev.type.toUpperCase()) {
      'SCORE' => '+${ev.points > 0 ? ev.points : 1} 得分',
      'REBOUND' => '篮板',
      'ASSIST' => '助攻',
      _ => ev.type,
    };
    final player = _analysis.playerById(ev.playerId);

    return Container(
      constraints: const BoxConstraints(maxWidth: 210),
      decoration: BoxDecoration(
        color: BroadcastColors.bgBase.withOpacity(0.86),
        border: Border(left: BorderSide(color: color, width: 3)),
      ),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            label,
            style: TextStyle(
              fontSize: 13,
              fontWeight: FontWeight.w800,
              color: color,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
          const SizedBox(width: 8),
          Flexible(
            child: Text(
              player?.name ?? ev.playerId,
              style: const TextStyle(
                fontSize: 13,
                fontWeight: FontWeight.w700,
                color: BroadcastColors.textPrimary,
              ),
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }
}

/// Real-time AR Focus Halo rendered over the top 16:9 video panel.
class _ArHaloOverlayPainter extends CustomPainter {
  const _ArHaloOverlayPainter({
    required this.frame,
    required this.playersMeta,
    required this.selectedPlayerId,
    required this.pulsePhase,
  });

  final TelemetryFrame? frame;
  final Map<String, PlayerInfo> playersMeta;
  final String? selectedPlayerId;
  final double pulsePhase;

  @override
  void paint(Canvas canvas, Size size) {
    if (frame == null || selectedPlayerId == null) return;
    final target =
        frame!.players.where((p) => p.id == selectedPlayerId).firstOrNull;
    if (target == null || target.bbox.length < 4) return;

    final meta = playersMeta[target.id];
    final color = BroadcastColors.parseHex(meta?.color ?? '#FB923C');

    final x1 = target.bbox[0] * size.width;
    final y1 = target.bbox[1] * size.height;
    final x2 = target.bbox[2] * size.width;
    final y2 = target.bbox[3] * size.height;
    final cx = (x1 + x2) / 2;
    final bw = math.max(18.0, x2 - x1);
    final pulse = 0.5 + 0.5 * math.sin(pulsePhase * 2 * math.pi);

    final footRect = Rect.fromCenter(
      center: Offset(cx, y2),
      width: bw * (1.45 + pulse * 0.22),
      height: bw * 0.44,
    );
    canvas.drawOval(
      footRect,
      Paint()..color = color.withOpacity(0.22),
    );
    canvas.drawOval(
      footRect,
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.2,
    );

    final label = meta?.name ?? target.id;
    final tp = TextPainter(
      text: TextSpan(
        text: label,
        style: const TextStyle(
          color: BroadcastColors.textPrimary,
          fontSize: 11.5,
          fontWeight: FontWeight.w800,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();

    final tagW = tp.width + 12;
    final tagH = tp.height + 6;
    final tagLeft = (cx - tagW / 2).clamp(4.0, size.width - tagW - 4.0);
    final tagTop = math.max(6.0, y1 - tagH - 6.0);
    canvas.drawRect(
      Rect.fromLTWH(tagLeft, tagTop, tagW, tagH),
      Paint()..color = BroadcastColors.bgBase.withOpacity(0.84),
    );
    canvas.drawRect(
      Rect.fromLTWH(tagLeft, tagTop, 3, tagH),
      Paint()..color = color,
    );
    tp.paint(canvas, Offset(tagLeft + 7, tagTop + 3));
  }

  @override
  bool shouldRepaint(covariant _ArHaloOverlayPainter oldDelegate) => true;
}

/// Calibrated Arena Graphite camera canvas fallback when playing offline without MP4 streaming.
class _SimulatedCameraPainter extends CustomPainter {
  const _SimulatedCameraPainter({
    required this.analysis,
    required this.frame,
  });

  final AnalysisResult analysis;
  final TelemetryFrame? frame;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawRect(
      Offset.zero & size,
      Paint()
        ..shader = const LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [Color(0xFF0D0E11), Color(0xFF171A21)],
        ).createShader(Offset.zero & size),
    );

    final calib = analysis.calibration;
    final imgW = math.max(1, calib.imageWidth).toDouble();
    final imgH = math.max(1, calib.imageHeight).toDouble();

    if (calib.courtPolygonPx.length >= 3) {
      final path = Path();
      for (int i = 0; i < calib.courtPolygonPx.length; i++) {
        final pt = calib.courtPolygonPx[i];
        final ox = (pt[0] / imgW) * size.width;
        final oy = (pt[1] / imgH) * size.height;
        if (i == 0) {
          path.moveTo(ox, oy);
        } else {
          path.lineTo(ox, oy);
        }
      }
      path.close();
      canvas.drawPath(path, Paint()..color = const Color(0xFF1C2028));
      canvas.drawPath(
        path,
        Paint()
          ..color = BroadcastColors.courtLine.withOpacity(0.45)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.4,
      );
    }

    if (calib.backboardBbox.length == 4) {
      final bb = Rect.fromLTRB(
        (calib.backboardBbox[0] / imgW) * size.width,
        (calib.backboardBbox[1] / imgH) * size.height,
        (calib.backboardBbox[2] / imgW) * size.width,
        (calib.backboardBbox[3] / imgH) * size.height,
      );
      canvas.drawRect(
        bb,
        Paint()
          ..color = BroadcastColors.courtLine.withOpacity(0.85)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.6,
      );
    }
    if (calib.rimBbox.length == 4) {
      final rim = Rect.fromLTRB(
        (calib.rimBbox[0] / imgW) * size.width,
        (calib.rimBbox[1] / imgH) * size.height,
        (calib.rimBbox[2] / imgW) * size.width,
        (calib.rimBbox[3] / imgH) * size.height,
      );
      canvas.drawOval(
        rim,
        Paint()
          ..color = BroadcastColors.accentOrange
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.2,
      );
    }

    final current = frame;
    if (current == null) return;
    final playersMap = {for (final p in analysis.players) p.id: p};
    for (final fp in current.players) {
      if (fp.bbox.length < 4) continue;
      final meta = playersMap[fp.id];
      final color = BroadcastColors.parseHex(meta?.color ?? '#FB923C');
      final rect = Rect.fromLTRB(
        fp.bbox[0] * size.width,
        fp.bbox[1] * size.height,
        fp.bbox[2] * size.width,
        fp.bbox[3] * size.height,
      );
      final headR = math.max(4.0, rect.width * 0.24);
      canvas.drawCircle(
        Offset(rect.center.dx, rect.top + headR),
        headR,
        Paint()..color = color.withOpacity(0.92),
      );
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTRB(
            rect.left + rect.width * 0.14,
            rect.top + headR * 1.9,
            rect.right - rect.width * 0.14,
            rect.bottom,
          ),
          const Radius.circular(5),
        ),
        Paint()..color = color.withOpacity(0.78),
      );
    }

    final ball = current.ball;
    if (ball != null && ball.bbox != null && ball.bbox!.length == 4) {
      final cx = ((ball.bbox![0] + ball.bbox![2]) / 2) * size.width;
      final cy = ((ball.bbox![1] + ball.bbox![3]) / 2) * size.height;
      canvas.drawCircle(
        Offset(cx, cy),
        5.0,
        Paint()..color = BroadcastColors.accentOrange,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _SimulatedCameraPainter oldDelegate) =>
      oldDelegate.frame != frame;
}

class _ExportMp4Sheet extends StatefulWidget {
  const _ExportMp4Sheet({
    required this.project,
    required this.analysis,
    required this.initialFocusPlayerId,
  });

  final ProjectSummary project;
  final AnalysisResult analysis;
  final String? initialFocusPlayerId;

  @override
  State<_ExportMp4Sheet> createState() => _ExportMp4SheetState();
}

class _ExportMp4SheetState extends State<_ExportMp4Sheet> {
  String? _focusPlayerId;
  String _scoringRule = '1_2_pickup';
  double _outroSec = 7.0;
  bool _isExporting = false;
  JobStatus? _job;
  String? _error;
  StreamSubscription<JobStatus>? _sub;

  @override
  void initState() {
    super.initState();
    _focusPlayerId = widget.initialFocusPlayerId;
    _scoringRule = widget.analysis.meta.scoringRule;
  }

  @override
  void dispose() {
    _sub?.cancel();
    super.dispose();
  }

  Future<void> _startExport() async {
    final api = context.read<ApiClient>();
    if (!api.isConnected || widget.project.isOfflineDemo) {
      setState(() {
        _error = '当前为离线模式，请先连接局域网 RTX 3060 电脑以调用 NVENC 导出 1080×1920 MP4。';
      });
      return;
    }

    setState(() {
      _isExporting = true;
      _error = null;
    });
    try {
      final jobId = await api.startExport(
        widget.project.projectId,
        focusPlayerId: _focusPlayerId,
        scoringRule: _scoringRule,
        outroSec: _outroSec,
      );
      _sub?.cancel();
      _sub = api.pollJob(jobId).listen(
        (status) {
          if (!mounted) return;
          setState(() {
            _job = status;
            if (status.isFinished) _isExporting = false;
            if (status.isFailed) _error = status.error ?? '导出失败';
          });
        },
        onError: (Object err) {
          if (!mounted) return;
          setState(() {
            _isExporting = false;
            _error = '导出轮询异常: $err';
          });
        },
      );
    } catch (e) {
      setState(() {
        _isExporting = false;
        _error = '触发导出失败: $e';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final api = context.read<ApiClient>();
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 16, 16, 24),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          const Text(
            '导出 9:16 竖屏成片',
            style: TextStyle(
              fontSize: 16,
              fontWeight: FontWeight.w800,
              color: BroadcastColors.textPrimary,
            ),
          ),
          const SizedBox(height: 14),
          DropdownButtonFormField<String?>(
            value: _focusPlayerId,
            decoration: const InputDecoration(labelText: '光环聚焦球员'),
            items: [
              const DropdownMenuItem<String?>(
                value: null,
                child: Text('全局视角'),
              ),
              ...widget.analysis.players.map(
                (p) => DropdownMenuItem<String?>(
                  value: p.id,
                  child: Text('${p.name} (${p.id})'),
                ),
              ),
            ],
            onChanged: (v) => setState(() => _focusPlayerId = v),
          ),
          const SizedBox(height: 12),
          DropdownButtonFormField<String>(
            value: _scoringRule,
            decoration: const InputDecoration(labelText: '计分规则'),
            items: const [
              DropdownMenuItem(value: '1_2_pickup', child: Text('1/2分制 (野球)')),
              DropdownMenuItem(value: '2_3_fiba', child: Text('2/3分制 (FIBA)')),
            ],
            onChanged: (v) {
              if (v != null) setState(() => _scoringRule = v);
            },
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Text(
                '片尾数据总结时长: ${_outroSec.toStringAsFixed(0)} 秒',
                style: const TextStyle(
                  fontSize: 13,
                  color: BroadcastColors.textSecondary,
                ),
              ),
              Expanded(
                child: Slider(
                  value: _outroSec,
                  min: 0,
                  max: 12,
                  divisions: 12,
                  activeColor: BroadcastColors.accentOrange,
                  onChanged: (v) => setState(() => _outroSec = v),
                ),
              ),
            ],
          ),
          if (_job != null) ...[
            LinearProgressIndicator(
              value: _job!.progress,
              color: BroadcastColors.accentOrange,
              backgroundColor: BroadcastColors.surfaceCard,
            ),
            const SizedBox(height: 6),
            Text(
              _job!.isCompleted
                  ? '渲染完成: ${api.exportVideoUrl(widget.project.projectId)}'
                  : '${_job!.message} (${(_job!.progress * 100).round()}%)',
              style: TextStyle(
                fontSize: 13,
                color: _job!.isCompleted
                    ? BroadcastColors.accentEmerald
                    : BroadcastColors.textSecondary,
              ),
            ),
            const SizedBox(height: 10),
          ],
          if (_error != null) ...[
            Text(
              _error!,
              style: const TextStyle(
                fontSize: 13,
                color: BroadcastColors.accentCoral,
              ),
            ),
            const SizedBox(height: 10),
          ],
          ElevatedButton(
            onPressed: _isExporting ? null : _startExport,
            style: ElevatedButton.styleFrom(
              padding: const EdgeInsets.symmetric(vertical: 13),
            ),
            child: Text(_isExporting ? 'RTX 3060 渲染中...' : '导出 9:16 视频'),
          ),
        ],
      ),
    );
  }
}

class _Shot3DHighlightSheet extends StatefulWidget {
  const _Shot3DHighlightSheet({
    required this.project,
    required this.analysis,
    required this.initialFocusPlayerId,
  });

  final ProjectSummary project;
  final AnalysisResult analysis;
  final String? initialFocusPlayerId;

  @override
  State<_Shot3DHighlightSheet> createState() => _Shot3DHighlightSheetState();
}

class _Shot3DHighlightSheetState extends State<_Shot3DHighlightSheet> {
  String? _eventId;
  String _bodyModel = 'smpl';
  String _layout = 'split_9x16';
  bool _isRunning = false;
  JobStatus? _job;
  String? _error;
  StreamSubscription<JobStatus>? _sub;

  List<GameEvent> get _scoreEvents => widget.analysis.events
      .where((e) => e.type.toUpperCase() == 'SCORE')
      .toList();

  @override
  void initState() {
    super.initState();
    final scores = _scoreEvents;
    if (scores.isNotEmpty) {
      if (widget.initialFocusPlayerId != null) {
        final match = scores.where(
          (e) => e.playerId == widget.initialFocusPlayerId,
        );
        _eventId = match.isNotEmpty ? match.first.id : scores.first.id;
      } else {
        _eventId = scores.first.id;
      }
    }
  }

  @override
  void dispose() {
    _sub?.cancel();
    super.dispose();
  }

  String _formatSec(double sec) {
    final s = sec.round();
    final mm = (s ~/ 60).toString().padLeft(2, '0');
    final ss = (s % 60).toString().padLeft(2, '0');
    return '$mm:$ss';
  }

  Future<void> _startShot3D() async {
    final api = context.read<ApiClient>();
    if (!api.isConnected || widget.project.isOfflineDemo) {
      setState(() {
        _error = '当前为离线模式，请先连接局域网 RTX 3060 电脑以生成 3D 球场特写视频。';
      });
      return;
    }
    if (_eventId == null) {
      setState(() => _error = '当前项目中没有检测到得分事件。');
      return;
    }

    GameEvent? chosen;
    for (final e in _scoreEvents) {
      if (e.id == _eventId) {
        chosen = e;
        break;
      }
    }

    setState(() {
      _isRunning = true;
      _error = null;
    });
    try {
      final jobId = await api.startShot3D(
        widget.project.projectId,
        eventId: _eventId,
        focusPlayerId: chosen?.playerId ?? widget.initialFocusPlayerId,
        layout: _layout,
        bodyModel: _bodyModel,
      );
      _sub?.cancel();
      _sub = api.pollJob(jobId).listen(
        (status) {
          if (!mounted) return;
          setState(() {
            _job = status;
            if (status.isFinished) _isRunning = false;
            if (status.isFailed) _error = status.error ?? '3D 特写生成失败';
          });
        },
        onError: (Object err) {
          if (!mounted) return;
          setState(() {
            _isRunning = false;
            _error = '轮询任务失败: $err';
          });
        },
      );
    } catch (e) {
      setState(() {
        _isRunning = false;
        _error = '触发 3D 特写失败: $e';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final api = context.read<ApiClient>();
    final scores = _scoreEvents;
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 16, 16, 24),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          const Text(
            '生成 3D 球场进球特写 (自动打板识别)',
            style: TextStyle(
              fontSize: 16,
              fontWeight: FontWeight.w800,
              color: BroadcastColors.textPrimary,
            ),
          ),
          const SizedBox(height: 14),
          if (scores.isEmpty)
            const Text(
              '当前分析结果暂无得分事件，请先完成视频分析。',
              style: TextStyle(
                fontSize: 13,
                color: BroadcastColors.textSecondary,
              ),
            )
          else
            DropdownButtonFormField<String>(
              value: _eventId,
              isExpanded: true,
              decoration: const InputDecoration(labelText: '选择进球回合'),
              items: scores.map((e) {
                final pname =
                    widget.analysis.playerById(e.playerId)?.name ?? e.playerId;
                final label =
                    '${_formatSec(e.t)}  $pname  +${e.points}分 (${e.id})';
                return DropdownMenuItem<String>(
                  value: e.id,
                  child: Text(label, overflow: TextOverflow.ellipsis),
                );
              }).toList(),
              onChanged: (v) => setState(() => _eventId = v),
            ),
          const SizedBox(height: 12),
          DropdownButtonFormField<String>(
            value: _bodyModel,
            decoration: const InputDecoration(labelText: '3D 人体模型'),
            items: const [
              DropdownMenuItem(
                value: 'smpl',
                child: Text('SMPL 单目真实人体重建 (推荐 · 高亮主角+无脸素模)'),
              ),
              DropdownMenuItem(
                value: 'xbot',
                child: Text('Xbot 67骨骼雕塑素模 (轻快免大权重)'),
              ),
              DropdownMenuItem(
                value: 'capsule',
                child: Text('轻量几何素模 (极速)'),
              ),
            ],
            onChanged: (v) {
              if (v != null) setState(() => _bodyModel = v);
            },
          ),
          const SizedBox(height: 12),
          DropdownButtonFormField<String>(
            value: _layout,
            decoration: const InputDecoration(labelText: '成片排版'),
            items: const [
              DropdownMenuItem(
                value: 'split_9x16',
                child: Text('9:16 上下同屏同步 (推荐 · 手机全屏不切镜)'),
              ),
              DropdownMenuItem(
                value: 'cut_16x9',
                child: Text('16:9 四幕电影转场 (实拍 <-> 3D环绕)'),
              ),
            ],
            onChanged: (v) {
              if (v != null) setState(() => _layout = v);
            },
          ),
          const SizedBox(height: 14),
          if (_job != null) ...[
            LinearProgressIndicator(
              value: _job!.progress,
              color: BroadcastColors.accentOrange,
              backgroundColor: BroadcastColors.surfaceCard,
            ),
            const SizedBox(height: 6),
            SelectableText(
              _job!.isCompleted && _job!.resultUrl != null
                  ? '3D 特写已生成: ${api.resolveMediaUrl(_job!.resultUrl)}'
                  : '${_job!.message} (${(_job!.progress * 100).round()}%)',
              style: TextStyle(
                fontSize: 13,
                color: _job!.isCompleted
                    ? BroadcastColors.accentEmerald
                    : BroadcastColors.textSecondary,
              ),
            ),
            const SizedBox(height: 10),
          ],
          if (_error != null) ...[
            Text(
              _error!,
              style: const TextStyle(
                fontSize: 13,
                color: BroadcastColors.accentCoral,
              ),
            ),
            const SizedBox(height: 10),
          ],
          ElevatedButton(
            onPressed: (_isRunning || scores.isEmpty) ? null : _startShot3D,
            style: ElevatedButton.styleFrom(
              padding: const EdgeInsets.symmetric(vertical: 13),
            ),
            child: Text(_isRunning ? 'GPU 重建与 3D 渲染中...' : '生成 3D 进球特写'),
          ),
        ],
      ),
    );
  }
}
