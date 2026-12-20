import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/telemetry.dart';
import '../theme/broadcast_theme.dart';

/// Active zoomed FIBA half-court dimensions (15.0m width x 11.2m active depth)
/// matching `renderer_9x16.py` to trim empty mid-court void.
const double _fibaCourtW = 15.0;
const double _fibaFullL = 14.0;
const double _fibaVisibleL = 11.2;

/// Compute the fitted zoomed FIBA 15m x 11.2m court rectangle inside `size`.
Rect computeCourtRect(Size size, {double padding = 8.0}) {
  final availW = math.max(10.0, size.width - padding * 2);
  final availH = math.max(10.0, size.height - padding * 2);
  const aspect = _fibaCourtW / _fibaVisibleL;
  double courtW = availW;
  double courtH = courtW / aspect;
  if (courtH > availH) {
    courtH = availH;
    courtW = courtH * aspect;
  }
  final left = (size.width - courtW) / 2.0;
  final top = (size.height - courtH) / 2.0;
  return Rect.fromLTWH(left, top, courtW, courtH);
}

/// Interactive 60fps 2D FIBA half-court widget matching the calm 1-2-3 hierarchy:
/// - Zoomed active half-court depth (y = 0..11.2m)
/// - Muted off-ball tokens, crisp highlight ring on `ball.owner`, bold orange ring + 2.5s trail on focused player
/// - Strictly respects `ball == null` (zero ghost ball when unseen)
/// - Quiet single-line bottom caption
class Court2DWidget extends StatelessWidget {
  const Court2DWidget({
    super.key,
    required this.analysis,
    required this.currentTime,
    required this.selectedPlayerId,
    required this.onPlayerTap,
    this.pulsePhase = 0.0,
  });

  final AnalysisResult analysis;
  final double currentTime;
  final String? selectedPlayerId;
  final ValueChanged<String?> onPlayerTap;
  final double pulsePhase;

  @override
  Widget build(BuildContext context) {
    final frame = analysis.interpolateFrame(currentTime);
    final hasBall = frame?.ball != null;
    final trail = selectedPlayerId == null
        ? const <({double x, double y, double ageRatio})>[]
        : analysis.playerTrailAt(selectedPlayerId!, currentTime, windowSec: 2.5);
    final ballArc = hasBall
        ? analysis.recentBallArcAt(currentTime, windowSec: 1.2)
        : const <({double x, double y, double h, String state})>[];
    final recentEvents = analysis.recentEventsAt(currentTime, windowSec: 1.6);

    double rimRippleProgress = -1.0;
    for (final ev in recentEvents) {
      if (ev.type.toUpperCase() == 'SCORE' || ev.type.toUpperCase() == 'MISS') {
        rimRippleProgress = ((currentTime - ev.t) / 1.4).clamp(0.0, 1.0);
        break;
      }
    }

    String caption = '等待发球';
    final ball = frame?.ball;
    if (ball != null) {
      final ownerName = ball.owner == null
          ? null
          : (analysis.playerById(ball.owner!)?.name ?? ball.owner);
      final bs = BroadcastColors.ballStateStyle(ball.state);
      caption = (ownerName != null && ball.state.toUpperCase() == 'POSSESSION')
          ? '持球 · $ownerName'
          : bs.label;
    }

    return Container(
      color: BroadcastColors.bgBase,
      padding: const EdgeInsets.fromLTRB(8, 8, 8, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          const Text(
            '2D 战术半场',
            style: TextStyle(
              fontSize: 13,
              fontWeight: FontWeight.w700,
              color: BroadcastColors.textPrimary,
            ),
          ),
          const SizedBox(height: 6),
          Expanded(
            child: LayoutBuilder(
              builder: (context, constraints) {
                final size = Size(constraints.maxWidth, constraints.maxHeight);
                return GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTapDown: (details) {
                    if (frame == null) return;
                    final courtRect = computeCourtRect(size);
                    final tap = details.localPosition;
                    String? hitId;
                    double bestDist = 30.0;
                    for (final p in frame.players) {
                      final px = courtRect.left +
                          p.x.clamp(0.0, 1.0) * courtRect.width;
                      final py = courtRect.top +
                          ((p.y * _fibaFullL) / _fibaVisibleL).clamp(0.0, 1.0) *
                              courtRect.height;
                      final d = (Offset(px, py) - tap).distance;
                      if (d < bestDist) {
                        bestDist = d;
                        hitId = p.id;
                      }
                    }
                    if (hitId != null) {
                      onPlayerTap(hitId == selectedPlayerId ? null : hitId);
                    } else {
                      onPlayerTap(null);
                    }
                  },
                  child: CustomPaint(
                    size: size,
                    painter: Court2DPainter(
                      frame: frame,
                      playersMeta: {for (final p in analysis.players) p.id: p},
                      playerIndexMap: {
                        for (int i = 0; i < analysis.players.length; i++)
                          analysis.players[i].id: i + 1,
                      },
                      selectedPlayerId: selectedPlayerId,
                      selectedTrail: trail,
                      ballArc: ballArc,
                      rimRippleProgress: rimRippleProgress,
                      pulsePhase: pulsePhase,
                      rimCourtXy: analysis.calibration.rimCourtXy,
                    ),
                  ),
                );
              },
            ),
          ),
          const SizedBox(height: 6),
          Text(
            caption,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.w600,
              color: BroadcastColors.textSecondary,
            ),
          ),
        ],
      ),
    );
  }
}

/// 60fps `CustomPainter` for zoomed Arena Graphite FIBA half-court.
class Court2DPainter extends CustomPainter {
  const Court2DPainter({
    required this.frame,
    required this.playersMeta,
    required this.playerIndexMap,
    required this.selectedPlayerId,
    required this.selectedTrail,
    required this.ballArc,
    required this.rimRippleProgress,
    required this.pulsePhase,
    this.rimCourtXy = const [0.5, 0.1125],
  });

  final TelemetryFrame? frame;
  final Map<String, PlayerInfo> playersMeta;
  final Map<String, int> playerIndexMap;
  final String? selectedPlayerId;
  final List<({double x, double y, double ageRatio})> selectedTrail;
  final List<({double x, double y, double h, String state})> ballArc;
  final double rimRippleProgress;
  final double pulsePhase;
  final List<double> rimCourtXy;

  @override
  void paint(Canvas canvas, Size size) {
    final rect = computeCourtRect(size);
    _drawCourtSurface(canvas, rect);
    _drawFibaLines(canvas, rect);
    _drawRimAndRipple(canvas, rect);
    _drawPlayerTrail(canvas, rect);
    _drawBallArc(canvas, rect);
    _drawPlayers(canvas, rect);
    _drawBall(canvas, rect);
  }

  Offset _mToPx(Rect rect, double xm, double ym) {
    return Offset(
      rect.left + (xm / _fibaCourtW) * rect.width,
      rect.top + (ym / _fibaVisibleL) * rect.height,
    );
  }

  Offset _normToPx(Rect rect, double xn, double yn) {
    final ym = (yn * _fibaFullL).clamp(-0.3, _fibaVisibleL);
    return Offset(
      rect.left + xn.clamp(-0.04, 1.04) * rect.width,
      rect.top + (ym / _fibaVisibleL) * rect.height,
    );
  }

  void _drawCourtSurface(Canvas canvas, Rect rect) {
    final rrect = RRect.fromRectAndRadius(rect, const Radius.circular(6));
    canvas.drawRRect(rrect, Paint()..color = BroadcastColors.courtFloor);

    canvas.save();
    canvas.clipRRect(rrect);
    final plankPaint = Paint()..color = Colors.white.withOpacity(0.022);
    const plankCount = 14;
    final plankH = rect.height / plankCount;
    for (int i = 0; i < plankCount; i += 2) {
      canvas.drawRect(
        Rect.fromLTWH(rect.left, rect.top + i * plankH, rect.width, plankH),
        plankPaint,
      );
    }

    final keyRect = Rect.fromPoints(
      _mToPx(rect, 5.05, 0.0),
      _mToPx(rect, 9.95, 5.8),
    );
    canvas.drawRect(keyRect, Paint()..color = BroadcastColors.courtPaint);
    canvas.restore();
  }

  void _drawFibaLines(Canvas canvas, Rect rect) {
    final linePaint = Paint()
      ..color = BroadcastColors.courtLine.withOpacity(0.72)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.6;

    final subtleLine = Paint()
      ..color = BroadcastColors.courtLine.withOpacity(0.34)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.2;

    canvas.drawRRect(
      RRect.fromRectAndRadius(rect, const Radius.circular(6)),
      linePaint,
    );

    final keyRect = Rect.fromPoints(
      _mToPx(rect, 5.05, 0.0),
      _mToPx(rect, 9.95, 5.8),
    );
    canvas.drawRect(keyRect, linePaint);

    final ftCenter = _mToPx(rect, 7.5, 5.8);
    final ftRx = (1.8 / _fibaCourtW) * rect.width;
    final ftRy = (1.8 / _fibaVisibleL) * rect.height;
    final ftOval =
        Rect.fromCenter(center: ftCenter, width: ftRx * 2, height: ftRy * 2);
    canvas.drawArc(ftOval, 0, math.pi, false, linePaint);
    canvas.drawArc(ftOval, math.pi, math.pi, false, subtleLine);

    final rimPos = _mToPx(rect, 7.5, 1.575);
    final raRx = (1.25 / _fibaCourtW) * rect.width;
    final raRy = (1.25 / _fibaVisibleL) * rect.height;
    canvas.drawArc(
      Rect.fromCenter(center: rimPos, width: raRx * 2, height: raRy * 2),
      0,
      math.pi,
      false,
      subtleLine,
    );

    canvas.drawLine(_mToPx(rect, 0.9, 0.0), _mToPx(rect, 0.9, 2.99), linePaint);
    canvas.drawLine(
      _mToPx(rect, 14.1, 0.0),
      _mToPx(rect, 14.1, 2.99),
      linePaint,
    );

    final threePath = Path();
    const steps = 44;
    final startAngle = math.atan2(2.99 - 1.575, 14.1 - 7.5);
    final endAngle = math.pi - startAngle;
    for (int i = 0; i <= steps; i++) {
      final a = startAngle + (endAngle - startAngle) * (i / steps);
      final pt =
          _mToPx(rect, 7.5 + 6.75 * math.cos(a), 1.575 + 6.75 * math.sin(a));
      if (i == 0) {
        threePath.moveTo(pt.dx, pt.dy);
      } else {
        threePath.lineTo(pt.dx, pt.dy);
      }
    }
    canvas.drawPath(threePath, linePaint);
  }

  void _drawRimAndRipple(Canvas canvas, Rect rect) {
    final rimNormX = rimCourtXy.length >= 2 ? rimCourtXy[0] : 0.5;
    final rimNormY = rimCourtXy.length >= 2 ? rimCourtXy[1] : 0.1125;
    final rimPos = _normToPx(rect, rimNormX, rimNormY);

    canvas.drawLine(
      _mToPx(rect, 6.6, 1.2),
      _mToPx(rect, 8.4, 1.2),
      Paint()
        ..color = BroadcastColors.courtLine
        ..strokeWidth = 3.0
        ..strokeCap = StrokeCap.round,
    );

    if (rimRippleProgress >= 0.0 && rimRippleProgress < 1.0) {
      final r = 7.0 + rimRippleProgress * 26.0;
      final alpha = (1.0 - rimRippleProgress).clamp(0.0, 1.0);
      canvas.drawCircle(
        rimPos,
        r,
        Paint()
          ..color = BroadcastColors.accentGold.withOpacity(alpha * 0.85)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.4,
      );
    }

    canvas.drawCircle(
      rimPos,
      7.5,
      Paint()..color = BroadcastColors.accentOrange.withOpacity(0.24),
    );
    canvas.drawCircle(
      rimPos,
      5.2,
      Paint()
        ..color = BroadcastColors.accentOrange
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.4,
    );
  }

  void _drawPlayerTrail(Canvas canvas, Rect rect) {
    if (selectedPlayerId == null || selectedTrail.length < 2) return;
    final meta = playersMeta[selectedPlayerId!];
    final color = BroadcastColors.parseHex(meta?.color ?? '#FB923C');

    for (int i = 1; i < selectedTrail.length; i++) {
      final prev = selectedTrail[i - 1];
      final curr = selectedTrail[i];
      final opacity = (1.0 - curr.ageRatio).clamp(0.08, 0.88);
      final stroke = 1.4 + (1.0 - curr.ageRatio) * 3.0;
      canvas.drawLine(
        _normToPx(rect, prev.x, prev.y),
        _normToPx(rect, curr.x, curr.y),
        Paint()
          ..color = color.withOpacity(opacity * 0.72)
          ..strokeWidth = stroke
          ..strokeCap = StrokeCap.round,
      );
    }
  }

  void _drawBallArc(Canvas canvas, Rect rect) {
    // Strictly respect ball == null: no ghost arc when ball is unseen.
    if (frame?.ball == null || ballArc.length < 2) return;
    for (int i = 1; i < ballArc.length; i++) {
      if (i.isOdd) continue;
      final a = ballArc[i - 1];
      final b = ballArc[i];
      final isShot = b.state == 'SHOT' || b.state == 'RIM';
      final color =
          isShot ? BroadcastColors.accentGold : BroadcastColors.accentEmerald;
      final p0 = _normToPx(rect, a.x, a.y) - Offset(0, a.h * 20.0);
      final p1 = _normToPx(rect, b.x, b.y) - Offset(0, b.h * 20.0);
      canvas.drawLine(
        p0,
        p1,
        Paint()
          ..color = color.withOpacity(0.8)
          ..strokeWidth = isShot ? 2.4 : 1.9
          ..strokeCap = StrokeCap.round,
      );
    }
  }

  void _drawPlayers(Canvas canvas, Rect rect) {
    final currentFrame = frame;
    if (currentFrame == null) return;
    final ballOwner = currentFrame.ball?.owner;

    for (final p in currentFrame.players) {
      final pos = _normToPx(rect, p.x, p.y);
      final meta = playersMeta[p.id];
      final color = BroadcastColors.parseHex(meta?.color ?? '#FB923C');
      final name = meta?.name ?? p.id;
      final indexNum = playerIndexMap[p.id] ?? 0;
      final isSelected = p.id == selectedPlayerId;
      final isOwner = p.id == ballOwner;
      final isMuted = !isSelected && !isOwner;

      if (isSelected) {
        final pulse = 0.5 + 0.5 * math.sin(pulsePhase * 2 * math.pi);
        canvas.drawCircle(
          pos,
          16.5 + pulse * 3.5,
          Paint()
            ..color = BroadcastColors.accentOrange.withOpacity(0.32 + pulse * 0.25)
            ..style = PaintingStyle.stroke
            ..strokeWidth = 2.5,
        );
      }

      if (isOwner) {
        canvas.drawCircle(
          pos,
          13.2,
          Paint()
            ..color = BroadcastColors.accentGold
            ..style = PaintingStyle.stroke
            ..strokeWidth = 2.0,
        );
      }

      final radius = isSelected ? 10.8 : (isOwner ? 10.0 : 8.6);
      canvas.drawCircle(
        pos,
        radius,
        Paint()..color = isMuted ? color.withOpacity(0.62) : color,
      );
      canvas.drawCircle(
        pos,
        radius,
        Paint()
          ..color = isSelected
              ? Colors.white
              : Colors.white.withOpacity(isMuted ? 0.45 : 0.85)
          ..style = PaintingStyle.stroke
          ..strokeWidth = isSelected ? 2.1 : 1.2,
      );

      if (indexNum > 0) {
        final numTp = TextPainter(
          text: TextSpan(
            text: '$indexNum',
            style: const TextStyle(
              color: BroadcastColors.bgBase,
              fontSize: 9.5,
              fontWeight: FontWeight.w900,
            ),
          ),
          textDirection: TextDirection.ltr,
        )..layout();
        numTp.paint(canvas, pos - Offset(numTp.width / 2, numTp.height / 2));
      }

      final nameTp = TextPainter(
        text: TextSpan(
          text: name,
          style: TextStyle(
            color: isSelected
                ? BroadcastColors.accentGold
                : (isMuted
                    ? BroadcastColors.textSecondary
                    : BroadcastColors.textPrimary),
            fontSize: 10.5,
            fontWeight:
                (isSelected || isOwner) ? FontWeight.w700 : FontWeight.w500,
            shadows: const [Shadow(color: Colors.black, blurRadius: 4)],
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      nameTp.paint(
        canvas,
        Offset(pos.dx - nameTp.width / 2, pos.dy + radius + 3.0),
      );
    }
  }

  void _drawBall(Canvas canvas, Rect rect) {
    // Strictly respect ball == null: never draw a ghost ball when unseen.
    final ball = frame?.ball;
    if (ball == null) return;
    final groundPos = _normToPx(rect, ball.x, ball.y);
    final h = ball.h.clamp(0.0, 1.5);

    final shadowR = (4.8 + h * 3.0).clamp(4.0, 9.5);
    canvas.drawOval(
      Rect.fromCenter(
        center: groundPos + Offset(h * 5.0, 2.0 + h * 3.0),
        width: shadowR * 2.1,
        height: shadowR * 1.15,
      ),
      Paint()..color = Colors.black.withOpacity((0.52 - h * 0.2).clamp(0.18, 0.55)),
    );

    final ballPos = groundPos - Offset(0, h * 20.0);
    final ballR = (5.2 * (1.0 + h * 0.72)).clamp(5.0, 11.5);

    if (ball.state == 'SHOT' || ball.state == 'RIM') {
      canvas.drawCircle(
        ballPos,
        ballR + 4.5,
        Paint()..color = BroadcastColors.accentGold.withOpacity(0.32),
      );
    }

    canvas.drawCircle(ballPos, ballR, Paint()..color = BroadcastColors.accentOrange);
    canvas.drawCircle(
      ballPos,
      ballR,
      Paint()
        ..color = const Color(0xFF431407)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.2,
    );
  }

  @override
  bool shouldRepaint(covariant Court2DPainter oldDelegate) {
    return oldDelegate.frame != frame ||
        oldDelegate.selectedPlayerId != selectedPlayerId ||
        oldDelegate.rimRippleProgress != rimRippleProgress ||
        oldDelegate.pulsePhase != pulsePhase ||
        oldDelegate.selectedTrail.length != selectedTrail.length;
  }
}
