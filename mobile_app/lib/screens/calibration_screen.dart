import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../models/telemetry.dart';
import '../services/api_client.dart';
import '../theme/broadcast_theme.dart';
import 'split_preview_screen.dart';

enum _CalibEditMode { landmarks, rim, backboard }

/// Oblique-camera-ready free-point calibration UI in Arena Graphite & Hardwood Orange:
/// - Flush 16:9 top frame with tappable landmark pins & draggable rim/backboard boxes
/// - Connected segmented mode switcher (`球场点 | 篮筐框 | 篮板框`)
/// - Interactive 2D FIBA 16-landmark picker supporting any >= 4 visible points
class CalibrationScreen extends StatefulWidget {
  const CalibrationScreen({
    super.key,
    required this.project,
  });

  final ProjectSummary project;

  @override
  State<CalibrationScreen> createState() => _CalibrationScreenState();
}

class _CalibrationScreenState extends State<CalibrationScreen> {
  static const int _refWidth = 1280;
  static const int _refHeight = 720;

  _CalibEditMode _mode = _CalibEditMode.landmarks;
  String _previewAnglePreset = 'left';
  String _activeLandmarkId = 'ft_elbow_left';

  final Map<String, Offset> _placedPointsPx = {};

  Rect _rimNorm = const Rect.fromLTRB(0.48, 0.28, 0.52, 0.31);
  Rect _backboardNorm = const Rect.fromLTRB(0.45, 0.23, 0.55, 0.31);

  bool _isSubmitting = false;
  CalibrationResponse? _calibResult;
  String? _errorMsg;

  bool _isAnalyzing = false;
  JobStatus? _analysisJob;
  StreamSubscription<JobStatus>? _jobSub;

  @override
  void initState() {
    super.initState();
    _previewAnglePreset = widget.project.cameraAngle.isNotEmpty
        ? widget.project.cameraAngle
        : 'left';
    _applyPresetRecommendation(_previewAnglePreset, seedPoints: false);
  }

  @override
  void dispose() {
    _jobSub?.cancel();
    super.dispose();
  }

  List<String> _recommendedIdsForAngle(String angle) {
    switch (angle) {
      case 'left':
        return const [
          'baseline_left',
          'paint_baseline_left',
          'paint_baseline_right',
          'ft_elbow_left',
          'ft_elbow_right',
          'three_pt_left_wing',
        ];
      case 'right':
        return const [
          'baseline_right',
          'paint_baseline_left',
          'paint_baseline_right',
          'ft_elbow_left',
          'ft_elbow_right',
          'three_pt_right_wing',
        ];
      default:
        return const [
          'baseline_left',
          'baseline_right',
          'ft_elbow_left',
          'ft_elbow_right',
          'paint_baseline_left',
          'paint_baseline_right',
        ];
    }
  }

  void _applyPresetRecommendation(String angle, {bool seedPoints = false}) {
    setState(() {
      _previewAnglePreset = angle;
      final recs = _recommendedIdsForAngle(angle);
      _activeLandmarkId = recs.first;
      if (seedPoints) {
        _placedPointsPx.clear();
        for (final id in recs.take(5)) {
          final lm = context
              .read<ApiClient>()
              .landmarks
              .where((l) => l.id == id)
              .firstOrNull;
          if (lm != null) {
            final pt = _projectSyntheticCamera(lm.xNorm, lm.yNorm, angle);
            _placedPointsPx[id] = Offset(pt.dx * _refWidth, pt.dy * _refHeight);
          }
        }
        final rimCenter = _projectSyntheticCamera(0.5, 0.1125, angle);
        _rimNorm = Rect.fromCenter(
          center: Offset(rimCenter.dx, rimCenter.dy - 0.12),
          width: 0.045,
          height: 0.025,
        );
        _backboardNorm = Rect.fromCenter(
          center: Offset(rimCenter.dx, rimCenter.dy - 0.155),
          width: 0.10,
          height: 0.075,
        );
      }
    });
  }

  static Offset _projectSyntheticCamera(double xn, double yn, String angle) {
    final shift = angle == 'left' ? 0.18 : (angle == 'right' ? -0.18 : 0.0);
    final depth = 0.25 + yn * 0.75;
    final perspScale = 0.42 + depth * 0.62;
    final u = 0.5 + (xn - 0.5) * perspScale + shift * (1.0 - yn * 0.65);
    final v = 0.34 + yn * 0.54;
    return Offset(u.clamp(0.03, 0.97), v.clamp(0.08, 0.95));
  }

  void _onFrameTap(Offset localPos, Size boxSize, List<LandmarkPreset> landmarks) {
    final nx = (localPos.dx / boxSize.width).clamp(0.0, 1.0);
    final ny = (localPos.dy / boxSize.height).clamp(0.0, 1.0);

    setState(() {
      if (_mode == _CalibEditMode.landmarks) {
        _placedPointsPx[_activeLandmarkId] =
            Offset(nx * _refWidth, ny * _refHeight);
        final recs = _recommendedIdsForAngle(_previewAnglePreset);
        for (final id in recs) {
          if (!_placedPointsPx.containsKey(id)) {
            _activeLandmarkId = id;
            return;
          }
        }
        for (final lm in landmarks) {
          if (!_placedPointsPx.containsKey(lm.id)) {
            _activeLandmarkId = lm.id;
            return;
          }
        }
      } else if (_mode == _CalibEditMode.rim) {
        _rimNorm = Rect.fromCenter(
          center: Offset(nx, ny),
          width: _rimNorm.width,
          height: _rimNorm.height,
        );
      } else {
        _backboardNorm = Rect.fromCenter(
          center: Offset(nx, ny),
          width: _backboardNorm.width,
          height: _backboardNorm.height,
        );
      }
    });
  }

  void _onFrameDrag(DragUpdateDetails details, Size boxSize) {
    final dx = details.delta.dx / boxSize.width;
    final dy = details.delta.dy / boxSize.height;
    setState(() {
      if (_mode == _CalibEditMode.rim) {
        _rimNorm = _rimNorm.shift(Offset(dx, dy));
      } else if (_mode == _CalibEditMode.backboard) {
        _backboardNorm = _backboardNorm.shift(Offset(dx, dy));
      }
    });
  }

  Future<void> _submitCalibration() async {
    if (_placedPointsPx.length < 4) {
      setState(() => _errorMsg = '请至少标注 4 个画面中可见的 FIBA 球场关键点。');
      return;
    }

    final api = context.read<ApiClient>();
    setState(() {
      _isSubmitting = true;
      _errorMsg = null;
    });

    final rimPx = [
      _rimNorm.left * _refWidth,
      _rimNorm.top * _refHeight,
      _rimNorm.right * _refWidth,
      _rimNorm.bottom * _refHeight,
    ];
    final bbPx = [
      _backboardNorm.left * _refWidth,
      _backboardNorm.top * _refHeight,
      _backboardNorm.right * _refWidth,
      _backboardNorm.bottom * _refHeight,
    ];

    try {
      if (api.isConnected && !widget.project.isOfflineDemo) {
        final pts = _placedPointsPx.entries
            .map((e) => (landmarkId: e.key, xPx: e.value.dx, yPx: e.value.dy))
            .toList();
        final res = await api.submitCalibration(
          projectId: widget.project.projectId,
          points: pts,
          rimBbox: rimPx,
          backboardBbox: bbPx,
          imageWidth: _refWidth,
          imageHeight: _refHeight,
        );
        if (!mounted) return;
        setState(() => _calibResult = res);
      } else {
        final avgX = _placedPointsPx.values.fold<double>(0, (s, o) => s + o.dx) /
            _placedPointsPx.length /
            _refWidth;
        final detectedAngle =
            avgX > 0.56 ? 'left' : (avgX < 0.44 ? 'right' : 'center');
        final fakeCalib = CourtCalibration(
          imageWidth: _refWidth,
          imageHeight: _refHeight,
          courtPointsPx: _placedPointsPx.values.map((o) => [o.dx, o.dy]).toList(),
          courtPointsM: _placedPointsPx.keys.map((id) {
            final lm = api.landmarks.where((l) => l.id == id).firstOrNull;
            return [lm?.xM ?? 7.5, lm?.yM ?? 5.8];
          }).toList(),
          homography: const [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
          ],
          rimBbox: rimPx,
          backboardBbox: bbPx,
          rimCourtXy: const [0.5, 0.1125],
          courtPolygonPx: const [],
          cameraAngle: detectedAngle,
        );
        setState(() {
          _calibResult = CalibrationResponse(
            calibration: fakeCalib,
            reprojectionErrorM: 0.06,
            cameraAngle: detectedAngle,
          );
        });
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => _errorMsg = '标定失败: $e');
    } finally {
      if (mounted) setState(() => _isSubmitting = false);
    }
  }

  Future<void> _startAiAnalysis() async {
    final api = context.read<ApiClient>();
    if (!api.isConnected || widget.project.isOfflineDemo) {
      final demo = await api.loadOfflineDemo();
      if (!mounted) return;
      Navigator.pushReplacement(
        context,
        MaterialPageRoute<void>(
          builder: (_) => SplitPreviewScreen(
            project: widget.project,
            initialAnalysis: demo,
          ),
        ),
      );
      return;
    }

    setState(() {
      _isAnalyzing = true;
      _errorMsg = null;
    });
    try {
      final jobId = await api.startAnalysis(widget.project.projectId);
      _jobSub?.cancel();
      _jobSub = api.pollJob(jobId).listen(
        (status) async {
          if (!mounted) return;
          setState(() => _analysisJob = status);
          if (status.isCompleted) {
            final analysis = await api.fetchTelemetry(widget.project.projectId);
            if (!mounted) return;
            Navigator.pushReplacement(
              context,
              MaterialPageRoute<void>(
                builder: (_) => SplitPreviewScreen(
                  project: widget.project,
                  initialAnalysis: analysis,
                ),
              ),
            );
          } else if (status.isFailed) {
            setState(() {
              _isAnalyzing = false;
              _errorMsg = status.error ?? 'AI 分析任务失败';
            });
          }
        },
        onError: (Object err) {
          if (!mounted) return;
          setState(() {
            _isAnalyzing = false;
            _errorMsg = '轮询任务失败: $err';
          });
        },
      );
    } catch (e) {
      setState(() {
        _isAnalyzing = false;
        _errorMsg = '无法启动 AI 分析: $e';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final api = context.watch<ApiClient>();
    final landmarks = api.landmarks;
    final activeLm =
        landmarks.where((l) => l.id == _activeLandmarkId).firstOrNull ??
            landmarks.first;

    return Scaffold(
      appBar: AppBar(
        title: const Text('斜角自由标定'),
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1),
        ),
        actions: [
          PopupMenuButton<String>(
            tooltip: '填充示例视角',
            onSelected: (ang) => _applyPresetRecommendation(ang, seedPoints: true),
            itemBuilder: (_) => const [
              PopupMenuItem(value: 'left', child: Text('左侧 45° 斜拍示例')),
              PopupMenuItem(value: 'center', child: Text('正面中轴示例')),
              PopupMenuItem(value: 'right', child: Text('右侧 45° 斜拍示例')),
            ],
            child: const Padding(
              padding: EdgeInsets.symmetric(horizontal: 10),
              child: Center(
                child: Text(
                  '视角示例',
                  style: TextStyle(
                    fontSize: 13,
                    color: BroadcastColors.textSecondary,
                  ),
                ),
              ),
            ),
          ),
          TextButton(
            onPressed: () {
              setState(() {
                _placedPointsPx.clear();
                _calibResult = null;
              });
            },
            child: const Text(
              '清空',
              style: TextStyle(
                fontSize: 13,
                color: BroadcastColors.textSecondary,
              ),
            ),
          ),
        ],
      ),
      body: Column(
        children: [
          // Flush 16:9 Frame 0 canvas
          AspectRatio(
            aspectRatio: 16 / 9,
            child: LayoutBuilder(
              builder: (context, constraints) {
                final size = Size(constraints.maxWidth, constraints.maxHeight);
                return GestureDetector(
                  onTapDown: (d) => _onFrameTap(d.localPosition, size, landmarks),
                  onPanUpdate: (d) => _onFrameDrag(d, size),
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      if (api.isConnected &&
                          widget.project.hasVideo &&
                          !widget.project.isOfflineDemo)
                        Image.network(
                          api.frame0Url(widget.project.projectId),
                          fit: BoxFit.cover,
                          errorBuilder: (_, __, ___) => CustomPaint(
                            painter: _SyntheticFramePainter(
                              anglePreset: _previewAnglePreset,
                            ),
                          ),
                        )
                      else
                        CustomPaint(
                          painter: _SyntheticFramePainter(
                            anglePreset: _previewAnglePreset,
                          ),
                        ),
                      CustomPaint(
                        painter: _CalibrationOverlayPainter(
                          placedPointsPx: _placedPointsPx,
                          refWidth: _refWidth.toDouble(),
                          refHeight: _refHeight.toDouble(),
                          rimNorm: _rimNorm,
                          backboardNorm: _backboardNorm,
                          activeLandmarkId: _activeLandmarkId,
                        ),
                      ),
                    ],
                  ),
                );
              },
            ),
          ),

          // Connected mode bar
          Container(
            decoration: const BoxDecoration(
              color: BroadcastColors.bgHeader,
              border: Border(
                top: BorderSide(color: BroadcastColors.borderSubtle),
                bottom: BorderSide(color: BroadcastColors.borderSubtle),
              ),
            ),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                SegmentedButton<_CalibEditMode>(
                  segments: const [
                    ButtonSegment(
                      value: _CalibEditMode.landmarks,
                      label: Text('球场关键点', style: TextStyle(fontSize: 13)),
                    ),
                    ButtonSegment(
                      value: _CalibEditMode.rim,
                      label: Text('篮筐位置', style: TextStyle(fontSize: 13)),
                    ),
                    ButtonSegment(
                      value: _CalibEditMode.backboard,
                      label: Text('篮板区域', style: TextStyle(fontSize: 13)),
                    ),
                  ],
                  selected: {_mode},
                  onSelectionChanged: (s) => setState(() => _mode = s.first),
                ),
                const SizedBox(height: 6),
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: [
                    Expanded(
                      child: Text(
                        _mode == _CalibEditMode.landmarks
                            ? '当前点位: ${activeLm.label}'
                            : (_mode == _CalibEditMode.rim
                                ? '在上方画面点击或拖动橙色框对准篮筐'
                                : '在上方画面点击或拖动浅色框对准篮板'),
                        style: const TextStyle(
                          fontSize: 13,
                          color: BroadcastColors.textPrimary,
                          fontWeight: FontWeight.w600,
                        ),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    Text(
                      '已标 ${_placedPointsPx.length} / ≥4 点',
                      style: TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.w700,
                        color: _placedPointsPx.length >= 4
                            ? BroadcastColors.accentEmerald
                            : BroadcastColors.accentGold,
                        fontFeatures: const [FontFeature.tabularFigures()],
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),

          // Bottom interactive 2D FIBA landmark picker + submit
          Expanded(
            child: Padding(
              padding: const EdgeInsets.fromLTRB(14, 8, 14, 12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Expanded(
                    child: LayoutBuilder(
                      builder: (context, constraints) {
                        final size =
                            Size(constraints.maxWidth, constraints.maxHeight);
                        return GestureDetector(
                          onTapDown: (d) {
                            final lm = _hitTestLandmark(
                              d.localPosition,
                              size,
                              landmarks,
                            );
                            if (lm != null) {
                              setState(() {
                                _activeLandmarkId = lm.id;
                                _mode = _CalibEditMode.landmarks;
                              });
                            }
                          },
                          child: CustomPaint(
                            size: size,
                            painter: _LandmarkPickerPainter(
                              landmarks: landmarks,
                              activeId: _activeLandmarkId,
                              placedIds: _placedPointsPx.keys.toSet(),
                              recommendedIds:
                                  _recommendedIdsForAngle(_previewAnglePreset)
                                      .toSet(),
                            ),
                          ),
                        );
                      },
                    ),
                  ),
                  if (_errorMsg != null) ...[
                    const SizedBox(height: 6),
                    Text(
                      _errorMsg!,
                      style: const TextStyle(
                        fontSize: 13,
                        color: BroadcastColors.accentCoral,
                      ),
                    ),
                  ],
                  if (_calibResult != null) ...[
                    const SizedBox(height: 6),
                    _buildCalibrationResultStrip(_calibResult!),
                  ],
                  if (_isAnalyzing && _analysisJob != null) ...[
                    const SizedBox(height: 6),
                    LinearProgressIndicator(
                      value: _analysisJob!.progress,
                      backgroundColor: BroadcastColors.surfaceCard,
                      color: BroadcastColors.accentOrange,
                    ),
                    const SizedBox(height: 4),
                    Text(
                      '${_analysisJob!.message} (${(_analysisJob!.progress * 100).round()}%)',
                      style: const TextStyle(
                        fontSize: 13,
                        color: BroadcastColors.textSecondary,
                      ),
                    ),
                  ],
                  const SizedBox(height: 10),
                  if (_calibResult == null)
                    ElevatedButton(
                      onPressed: _isSubmitting ? null : _submitCalibration,
                      style: ElevatedButton.styleFrom(
                        padding: const EdgeInsets.symmetric(vertical: 13),
                      ),
                      child: Text(
                        _isSubmitting
                            ? '正在计算单应矩阵...'
                            : '提交球场标定 (${_placedPointsPx.length} 点)',
                      ),
                    )
                  else
                    Row(
                      children: [
                        Expanded(
                          child: OutlinedButton(
                            onPressed: _isSubmitting ? null : _submitCalibration,
                            style: OutlinedButton.styleFrom(
                              padding: const EdgeInsets.symmetric(vertical: 13),
                            ),
                            child: const Text('重新标定'),
                          ),
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: ElevatedButton(
                            onPressed: _isAnalyzing ? null : _startAiAnalysis,
                            style: ElevatedButton.styleFrom(
                              padding: const EdgeInsets.symmetric(vertical: 13),
                            ),
                            child: Text(_isAnalyzing ? 'AI 分析中...' : '启动 AI 追踪'),
                          ),
                        ),
                      ],
                    ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  LandmarkPreset? _hitTestLandmark(
    Offset tap,
    Size size,
    List<LandmarkPreset> landmarks,
  ) {
    final rect = _pickerRect(size);
    LandmarkPreset? best;
    double bestDist = 30.0;
    for (final lm in landmarks) {
      final pos = Offset(
        rect.left + lm.xNorm * rect.width,
        rect.top + lm.yNorm * rect.height,
      );
      final d = (pos - tap).distance;
      if (d < bestDist) {
        bestDist = d;
        best = lm;
      }
    }
    return best;
  }

  static Rect _pickerRect(Size size) {
    const pad = 16.0;
    final availW = math.max(10.0, size.width - pad * 2);
    final availH = math.max(10.0, size.height - pad * 2);
    const aspect = 15.0 / 14.0;
    double w = availW;
    double h = w / aspect;
    if (h > availH) {
      h = availH;
      w = h * aspect;
    }
    return Rect.fromLTWH((size.width - w) / 2, (size.height - h) / 2, w, h);
  }

  Widget _buildCalibrationResultStrip(CalibrationResponse res) {
    final isGood = res.reprojectionErrorM <= 0.15;
    final color =
        isGood ? BroadcastColors.accentEmerald : BroadcastColors.accentGold;
    return Container(
      decoration: BoxDecoration(
        color: BroadcastColors.surfacePanel,
        border: Border(left: BorderSide(color: color, width: 3)),
      ),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      child: Text(
        '机位识别: ${BroadcastColors.cameraAngleLabel(res.cameraAngle)} (${res.cameraAngle})  ·  重投影误差: ${(res.reprojectionErrorM * 100).toStringAsFixed(1)} cm',
        style: TextStyle(
          fontSize: 13,
          fontWeight: FontWeight.w700,
          color: color,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
    );
  }
}

class _SyntheticFramePainter extends CustomPainter {
  const _SyntheticFramePainter({required this.anglePreset});

  final String anglePreset;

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

    Offset proj(double xn, double yn) {
      final p = _CalibrationScreenState._projectSyntheticCamera(
        xn,
        yn,
        anglePreset,
      );
      return Offset(p.dx * size.width, p.dy * size.height);
    }

    final courtPoly = Path()
      ..moveTo(proj(0, 0).dx, proj(0, 0).dy)
      ..lineTo(proj(1, 0).dx, proj(1, 0).dy)
      ..lineTo(proj(1, 1).dx, proj(1, 1).dy)
      ..lineTo(proj(0, 1).dx, proj(0, 1).dy)
      ..close();
    canvas.drawPath(courtPoly, Paint()..color = BroadcastColors.courtFloor);
    canvas.drawPath(
      courtPoly,
      Paint()
        ..color = BroadcastColors.courtLine.withOpacity(0.55)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.6,
    );

    final paintPoly = Path()
      ..moveTo(proj(5.05 / 15, 0).dx, proj(5.05 / 15, 0).dy)
      ..lineTo(proj(9.95 / 15, 0).dx, proj(9.95 / 15, 0).dy)
      ..lineTo(proj(9.95 / 15, 5.8 / 14).dx, proj(9.95 / 15, 5.8 / 14).dy)
      ..lineTo(proj(5.05 / 15, 5.8 / 14).dx, proj(5.05 / 15, 5.8 / 14).dy)
      ..close();
    canvas.drawPath(paintPoly, Paint()..color = BroadcastColors.courtPaint);
    canvas.drawPath(
      paintPoly,
      Paint()
        ..color = BroadcastColors.courtLine.withOpacity(0.6)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.4,
    );
  }

  @override
  bool shouldRepaint(covariant _SyntheticFramePainter oldDelegate) =>
      oldDelegate.anglePreset != anglePreset;
}

class _CalibrationOverlayPainter extends CustomPainter {
  const _CalibrationOverlayPainter({
    required this.placedPointsPx,
    required this.refWidth,
    required this.refHeight,
    required this.rimNorm,
    required this.backboardNorm,
    required this.activeLandmarkId,
  });

  final Map<String, Offset> placedPointsPx;
  final double refWidth;
  final double refHeight;
  final Rect rimNorm;
  final Rect backboardNorm;
  final String activeLandmarkId;

  @override
  void paint(Canvas canvas, Size size) {
    final bbRect = Rect.fromLTRB(
      backboardNorm.left * size.width,
      backboardNorm.top * size.height,
      backboardNorm.right * size.width,
      backboardNorm.bottom * size.height,
    );
    canvas.drawRect(
      bbRect,
      Paint()
        ..color = BroadcastColors.courtLine
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.8,
    );

    final rimRect = Rect.fromLTRB(
      rimNorm.left * size.width,
      rimNorm.top * size.height,
      rimNorm.right * size.width,
      rimNorm.bottom * size.height,
    );
    canvas.drawRect(
      rimRect,
      Paint()
        ..color = BroadcastColors.accentOrange
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.2,
    );

    int idx = 1;
    placedPointsPx.forEach((id, pt) {
      final pos = Offset(
        (pt.dx / refWidth) * size.width,
        (pt.dy / refHeight) * size.height,
      );
      final isActive = id == activeLandmarkId;
      canvas.drawCircle(
        pos,
        isActive ? 8.5 : 6.5,
        Paint()
          ..color = isActive
              ? BroadcastColors.accentOrange
              : BroadcastColors.accentEmerald,
      );
      canvas.drawCircle(
        pos,
        isActive ? 8.5 : 6.5,
        Paint()
          ..color = Colors.white
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.5,
      );
      final tp = TextPainter(
        text: TextSpan(
          text: '$idx',
          style: const TextStyle(
            color: BroadcastColors.bgBase,
            fontSize: 9.5,
            fontWeight: FontWeight.w900,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, pos - Offset(tp.width / 2, tp.height / 2));
      idx++;
    });
  }

  @override
  bool shouldRepaint(covariant _CalibrationOverlayPainter oldDelegate) => true;
}

class _LandmarkPickerPainter extends CustomPainter {
  const _LandmarkPickerPainter({
    required this.landmarks,
    required this.activeId,
    required this.placedIds,
    required this.recommendedIds,
  });

  final List<LandmarkPreset> landmarks;
  final String activeId;
  final Set<String> placedIds;
  final Set<String> recommendedIds;

  @override
  void paint(Canvas canvas, Size size) {
    final rect = _CalibrationScreenState._pickerRect(size);

    canvas.drawRRect(
      RRect.fromRectAndRadius(rect, const Radius.circular(6)),
      Paint()..color = BroadcastColors.courtFloor,
    );
    final linePaint = Paint()
      ..color = BroadcastColors.courtLine.withOpacity(0.5)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.3;
    canvas.drawRect(rect, linePaint);

    final keyRect = Rect.fromLTRB(
      rect.left + (5.05 / 15.0) * rect.width,
      rect.top,
      rect.left + (9.95 / 15.0) * rect.width,
      rect.top + (5.8 / 14.0) * rect.height,
    );
    canvas.drawRect(keyRect, Paint()..color = BroadcastColors.courtPaint);
    canvas.drawRect(keyRect, linePaint);

    final arcPath = Path();
    final startAngle = math.atan2(2.99 - 1.575, 14.1 - 7.5);
    final endAngle = math.pi - startAngle;
    for (int i = 0; i <= 36; i++) {
      final a = startAngle + (endAngle - startAngle) * (i / 36);
      final xm = 7.5 + 6.75 * math.cos(a);
      final ym = 1.575 + 6.75 * math.sin(a);
      final pt = Offset(
        rect.left + (xm / 15.0) * rect.width,
        rect.top + (ym / 14.0) * rect.height,
      );
      if (i == 0) {
        arcPath.moveTo(pt.dx, pt.dy);
      } else {
        arcPath.lineTo(pt.dx, pt.dy);
      }
    }
    canvas.drawPath(arcPath, linePaint);

    for (final lm in landmarks) {
      final pos = Offset(
        rect.left + lm.xNorm * rect.width,
        rect.top + lm.yNorm * rect.height,
      );
      final isPlaced = placedIds.contains(lm.id);
      final isActive = lm.id == activeId;
      final isRec = recommendedIds.contains(lm.id);

      if (isActive) {
        canvas.drawCircle(
          pos,
          12.0,
          Paint()..color = BroadcastColors.accentOrange.withOpacity(0.32),
        );
      }

      final fillColor = isPlaced
          ? BroadcastColors.accentEmerald
          : (isActive
              ? BroadcastColors.accentOrange
              : (isRec
                  ? BroadcastColors.accentGold
                  : BroadcastColors.textMuted));

      canvas.drawCircle(pos, isActive ? 7.5 : 5.8, Paint()..color = fillColor);
      canvas.drawCircle(
        pos,
        isActive ? 7.5 : 5.8,
        Paint()
          ..color = Colors.white.withOpacity(0.85)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.2,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _LandmarkPickerPainter oldDelegate) => true;
}
