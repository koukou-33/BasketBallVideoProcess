import 'dart:convert';
import 'dart:math' as math;

double _toDouble(dynamic value, [double fallback = 0.0]) {
  if (value is num) return value.toDouble();
  if (value is String) return double.tryParse(value) ?? fallback;
  return fallback;
}

int _toInt(dynamic value, [int fallback = 0]) {
  if (value is int) return value;
  if (value is num) return value.toInt();
  if (value is String) return int.tryParse(value) ?? fallback;
  return fallback;
}

List<double> _toDoubleList(dynamic raw) {
  if (raw is List) {
    return raw.map((e) => _toDouble(e)).toList();
  }
  return <double>[];
}

List<List<double>> _toDoubleMatrix(dynamic raw) {
  if (raw is List) {
    return raw.map((row) => _toDoubleList(row)).toList();
  }
  return <List<double>>[];
}

/// First-frame court geometry, homography, static hoop calibration, and camera angle.
/// Mirrors `CourtCalibration` in `src/basketball_maker/schema.py`.
class CourtCalibration {
  final int imageWidth;
  final int imageHeight;
  final List<List<double>> courtPointsPx;
  final List<List<double>> courtPointsM;
  final List<List<double>> homography;
  final List<double> rimBbox;
  final List<double> backboardBbox;
  final List<double> rimCourtXy;
  final List<List<double>> courtPolygonPx;
  final String cameraAngle;

  const CourtCalibration({
    required this.imageWidth,
    required this.imageHeight,
    required this.courtPointsPx,
    required this.courtPointsM,
    required this.homography,
    required this.rimBbox,
    required this.backboardBbox,
    required this.rimCourtXy,
    required this.courtPolygonPx,
    this.cameraAngle = 'center',
  });

  factory CourtCalibration.fromJson(Map<String, dynamic> json) {
    return CourtCalibration(
      imageWidth: _toInt(json['image_width'], 1280),
      imageHeight: _toInt(json['image_height'], 720),
      courtPointsPx: _toDoubleMatrix(json['court_points_px']),
      courtPointsM: _toDoubleMatrix(json['court_points_m']),
      homography: _toDoubleMatrix(json['homography']),
      rimBbox: _toDoubleList(json['rim_bbox']),
      backboardBbox: _toDoubleList(json['backboard_bbox']),
      rimCourtXy: json['rim_court_xy'] != null
          ? _toDoubleList(json['rim_court_xy'])
          : <double>[0.5, 0.1125],
      courtPolygonPx: _toDoubleMatrix(json['court_polygon_px']),
      cameraAngle: (json['camera_angle'] ?? 'center').toString(),
    );
  }

  Map<String, dynamic> toJson() => {
        'image_width': imageWidth,
        'image_height': imageHeight,
        'court_points_px': courtPointsPx,
        'court_points_m': courtPointsM,
        'homography': homography,
        'rim_bbox': rimBbox,
        'backboard_bbox': backboardBbox,
        'rim_court_xy': rimCourtXy,
        'court_polygon_px': courtPolygonPx,
        'camera_angle': cameraAngle,
      };
}

/// Persistent player identity across the video session.
class PlayerInfo {
  final String id;
  final String name;
  final String color;
  final String? avatarPath;

  const PlayerInfo({
    required this.id,
    required this.name,
    required this.color,
    this.avatarPath,
  });

  PlayerInfo copyWith({
    String? id,
    String? name,
    String? color,
    String? avatarPath,
  }) {
    return PlayerInfo(
      id: id ?? this.id,
      name: name ?? this.name,
      color: color ?? this.color,
      avatarPath: avatarPath ?? this.avatarPath,
    );
  }

  factory PlayerInfo.fromJson(Map<String, dynamic> json) {
    return PlayerInfo(
      id: (json['id'] ?? '').toString(),
      name: (json['name'] ?? '').toString(),
      color: (json['color'] ?? '#38BDF8').toString(),
      avatarPath: json['avatar_path']?.toString(),
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'color': color,
        'avatar_path': avatarPath,
      };
}

/// A single continuous pickup game segment within the video.
class GameSegment {
  final String gameId;
  final int index;
  final double startSec;
  final double endSec;
  final List<String> roster;

  const GameSegment({
    required this.gameId,
    required this.index,
    required this.startSec,
    required this.endSec,
    required this.roster,
  });

  factory GameSegment.fromJson(Map<String, dynamic> json) {
    final rawRoster = json['roster'];
    return GameSegment(
      gameId: (json['game_id'] ?? '').toString(),
      index: _toInt(json['index'], 1),
      startSec: _toDouble(json['start_sec']),
      endSec: _toDouble(json['end_sec']),
      roster: rawRoster is List
          ? rawRoster.map((e) => e.toString()).toList()
          : <String>[],
    );
  }

  Map<String, dynamic> toJson() => {
        'game_id': gameId,
        'index': index,
        'start_sec': startSec,
        'end_sec': endSec,
        'roster': roster,
      };
}

/// A detected basketball event (`SCORE`, `MISS`, `REBOUND`, `ASSIST`, `PASS`).
class GameEvent {
  final String id;
  final String gameId;
  final double t;
  final String type;
  final String playerId;
  final int points;
  final List<double>? shotXy;
  final String? linkedEventId;
  final double confidence;
  final String description;

  const GameEvent({
    required this.id,
    required this.gameId,
    required this.t,
    required this.type,
    required this.playerId,
    this.points = 0,
    this.shotXy,
    this.linkedEventId,
    this.confidence = 1.0,
    this.description = '',
  });

  GameEvent copyWith({
    String? id,
    String? gameId,
    double? t,
    String? type,
    String? playerId,
    int? points,
    List<double>? shotXy,
    String? linkedEventId,
    double? confidence,
    String? description,
  }) {
    return GameEvent(
      id: id ?? this.id,
      gameId: gameId ?? this.gameId,
      t: t ?? this.t,
      type: type ?? this.type,
      playerId: playerId ?? this.playerId,
      points: points ?? this.points,
      shotXy: shotXy ?? this.shotXy,
      linkedEventId: linkedEventId ?? this.linkedEventId,
      confidence: confidence ?? this.confidence,
      description: description ?? this.description,
    );
  }

  factory GameEvent.fromJson(Map<String, dynamic> json) {
    return GameEvent(
      id: (json['id'] ?? '').toString(),
      gameId: (json['game_id'] ?? '').toString(),
      t: _toDouble(json['t']),
      type: (json['type'] ?? '').toString(),
      playerId: (json['player_id'] ?? '').toString(),
      points: _toInt(json['points'], 0),
      shotXy: json['shot_xy'] == null ? null : _toDoubleList(json['shot_xy']),
      linkedEventId: json['linked_event_id']?.toString(),
      confidence: _toDouble(json['confidence'], 1.0),
      description: (json['description'] ?? '').toString(),
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'game_id': gameId,
        't': t,
        'type': type,
        'player_id': playerId,
        'points': points,
        'shot_xy': shotXy,
        'linked_event_id': linkedEventId,
        'confidence': confidence,
        'description': description,
      };
}

/// Player court position (0..1 normalized) and normalized video bbox `[x1, y1, x2, y2]`.
class FramePlayerState {
  final String id;
  final double x;
  final double y;
  final List<double> bbox;

  const FramePlayerState({
    required this.id,
    required this.x,
    required this.y,
    required this.bbox,
  });

  factory FramePlayerState.fromJson(Map<String, dynamic> json) {
    return FramePlayerState(
      id: (json['id'] ?? '').toString(),
      x: _toDouble(json['x']),
      y: _toDouble(json['y']),
      bbox: _toDoubleList(json['bbox']),
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'x': x,
        'y': y,
        'bbox': bbox,
      };
}

/// Ball court position (0..1), normalized height `h`, motion `state`, and optional `owner`/`bbox`.
class FrameBallState {
  final double x;
  final double y;
  final double h;
  final String state;
  final String? owner;
  final List<double>? bbox;

  const FrameBallState({
    required this.x,
    required this.y,
    required this.h,
    required this.state,
    this.owner,
    this.bbox,
  });

  factory FrameBallState.fromJson(Map<String, dynamic> json) {
    return FrameBallState(
      x: _toDouble(json['x']),
      y: _toDouble(json['y']),
      h: _toDouble(json['h']),
      state: (json['state'] ?? 'IDLE').toString(),
      owner: json['owner']?.toString(),
      bbox: json['bbox'] == null ? null : _toDoubleList(json['bbox']),
    );
  }

  Map<String, dynamic> toJson() => {
        'x': x,
        'y': y,
        'h': h,
        'state': state,
        'owner': owner,
        'bbox': bbox,
      };
}

/// Single telemetry timestamp snapshot of ball and active players.
class TelemetryFrame {
  final double t;
  final String gameId;
  final FrameBallState? ball;
  final List<FramePlayerState> players;

  const TelemetryFrame({
    required this.t,
    required this.gameId,
    required this.ball,
    required this.players,
  });

  factory TelemetryFrame.fromJson(Map<String, dynamic> json) {
    final rawPlayers = json['players'];
    return TelemetryFrame(
      t: _toDouble(json['t']),
      gameId: (json['game_id'] ?? '').toString(),
      ball: json['ball'] == null
          ? null
          : FrameBallState.fromJson(Map<String, dynamic>.from(json['ball'] as Map)),
      players: rawPlayers is List
          ? rawPlayers
              .map((p) => FramePlayerState.fromJson(Map<String, dynamic>.from(p as Map)))
              .toList()
          : <FramePlayerState>[],
    );
  }

  Map<String, dynamic> toJson() => {
        't': t,
        'game_id': gameId,
        'ball': ball?.toJson(),
        'players': players.map((p) => p.toJson()).toList(),
      };
}

/// Aggregated player box-score statistics.
class PlayerStats {
  final String playerId;
  final int points;
  final int rebounds;
  final int assists;

  const PlayerStats({
    required this.playerId,
    this.points = 0,
    this.rebounds = 0,
    this.assists = 0,
  });

  PlayerStats copyWith({
    String? playerId,
    int? points,
    int? rebounds,
    int? assists,
  }) {
    return PlayerStats(
      playerId: playerId ?? this.playerId,
      points: points ?? this.points,
      rebounds: rebounds ?? this.rebounds,
      assists: assists ?? this.assists,
    );
  }

  factory PlayerStats.fromJson(Map<String, dynamic> json) {
    return PlayerStats(
      playerId: (json['player_id'] ?? '').toString(),
      points: _toInt(json['points'], 0),
      rebounds: _toInt(json['rebounds'], 0),
      assists: _toInt(json['assists'], 0),
    );
  }

  Map<String, dynamic> toJson() => {
        'player_id': playerId,
        'points': points,
        'rebounds': rebounds,
        'assists': assists,
      };
}

/// Video and analysis metadata.
class ProjectMeta {
  final String videoPath;
  final double fps;
  final double telemetryHz;
  final double durationSec;
  final String scoringRule;
  final List<double> courtSizeM;

  const ProjectMeta({
    required this.videoPath,
    required this.fps,
    required this.telemetryHz,
    required this.durationSec,
    this.scoringRule = '1_2_pickup',
    this.courtSizeM = const [15.0, 14.0],
  });

  factory ProjectMeta.fromJson(Map<String, dynamic> json) {
    final size = _toDoubleList(json['court_size_m']);
    return ProjectMeta(
      videoPath: (json['video_path'] ?? '').toString(),
      fps: _toDouble(json['fps'], 30.0),
      telemetryHz: _toDouble(json['telemetry_hz'], 15.0),
      durationSec: _toDouble(json['duration_sec'], 0.0),
      scoringRule: (json['scoring_rule'] ?? '1_2_pickup').toString(),
      courtSizeM: size.length == 2 ? size : const [15.0, 14.0],
    );
  }

  Map<String, dynamic> toJson() => {
        'video_path': videoPath,
        'fps': fps,
        'telemetry_hz': telemetryHz,
        'duration_sec': durationSec,
        'scoring_rule': scoringRule,
        'court_size_m': courtSizeM,
      };
}

/// Named FIBA half-court calibration landmark matching `/api/landmarks`.
class LandmarkPreset {
  final String id;
  final String label;
  final double xM;
  final double yM;
  final double xNorm;
  final double yNorm;

  const LandmarkPreset({
    required this.id,
    required this.label,
    required this.xM,
    required this.yM,
    required this.xNorm,
    required this.yNorm,
  });

  factory LandmarkPreset.fromJson(Map<String, dynamic> json) {
    final xm = _toDouble(json['x_m']);
    final ym = _toDouble(json['y_m']);
    return LandmarkPreset(
      id: (json['id'] ?? '').toString(),
      label: (json['label'] ?? json['id'] ?? '').toString(),
      xM: xm,
      yM: ym,
      xNorm: json['x_norm'] != null ? _toDouble(json['x_norm']) : xm / 15.0,
      yNorm: json['y_norm'] != null ? _toDouble(json['y_norm']) : ym / 14.0,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'label': label,
        'x_m': xM,
        'y_m': yM,
        'x_norm': xNorm,
        'y_norm': yNorm,
      };

  /// Complete 16-point FIBA half-court catalog aligned with `calibration.py`
  /// so oblique left/right cameras can calibrate with any >= 4 visible landmarks.
  static const List<LandmarkPreset> defaultFibaLandmarks = [
    LandmarkPreset(
      id: 'baseline_left',
      label: '左底角 (0, 0)',
      xM: 0.0,
      yM: 0.0,
      xNorm: 0.0,
      yNorm: 0.0,
    ),
    LandmarkPreset(
      id: 'baseline_right',
      label: '右底角 (15, 0)',
      xM: 15.0,
      yM: 0.0,
      xNorm: 1.0,
      yNorm: 0.0,
    ),
    LandmarkPreset(
      id: 'paint_baseline_left',
      label: '油漆区左底 (5.05, 0)',
      xM: 5.05,
      yM: 0.0,
      xNorm: 5.05 / 15.0,
      yNorm: 0.0,
    ),
    LandmarkPreset(
      id: 'paint_baseline_right',
      label: '油漆区右底 (9.95, 0)',
      xM: 9.95,
      yM: 0.0,
      xNorm: 9.95 / 15.0,
      yNorm: 0.0,
    ),
    LandmarkPreset(
      id: 'ft_elbow_left',
      label: '罚球线左肘 (5.05, 5.8)',
      xM: 5.05,
      yM: 5.8,
      xNorm: 5.05 / 15.0,
      yNorm: 5.8 / 14.0,
    ),
    LandmarkPreset(
      id: 'ft_elbow_right',
      label: '罚球线右肘 (9.95, 5.8)',
      xM: 9.95,
      yM: 5.8,
      xNorm: 9.95 / 15.0,
      yNorm: 5.8 / 14.0,
    ),
    LandmarkPreset(
      id: 'ft_center',
      label: '罚球线中点 (7.5, 5.8)',
      xM: 7.5,
      yM: 5.8,
      xNorm: 0.5,
      yNorm: 5.8 / 14.0,
    ),
    LandmarkPreset(
      id: 'rim_ground',
      label: '篮筐投影点 (7.5, 1.575)',
      xM: 7.5,
      yM: 1.575,
      xNorm: 0.5,
      yNorm: 1.575 / 14.0,
    ),
    LandmarkPreset(
      id: 'three_pt_left_corner',
      label: '左底角三分拐点 (0.9, 2.99)',
      xM: 0.9,
      yM: 2.99,
      xNorm: 0.9 / 15.0,
      yNorm: 2.99 / 14.0,
    ),
    LandmarkPreset(
      id: 'three_pt_right_corner',
      label: '右底角三分拐点 (14.1, 2.99)',
      xM: 14.1,
      yM: 2.99,
      xNorm: 14.1 / 15.0,
      yNorm: 2.99 / 14.0,
    ),
    LandmarkPreset(
      id: 'three_pt_left_wing',
      label: '左45°三分翼 (2.73, 6.35)',
      xM: 2.73,
      yM: 6.35,
      xNorm: 2.73 / 15.0,
      yNorm: 6.35 / 14.0,
    ),
    LandmarkPreset(
      id: 'three_pt_right_wing',
      label: '右45°三分翼 (12.27, 6.35)',
      xM: 12.27,
      yM: 6.35,
      xNorm: 12.27 / 15.0,
      yNorm: 6.35 / 14.0,
    ),
    LandmarkPreset(
      id: 'three_pt_top',
      label: '三分弧顶 (7.5, 8.325)',
      xM: 7.5,
      yM: 8.325,
      xNorm: 0.5,
      yNorm: 8.325 / 14.0,
    ),
    LandmarkPreset(
      id: 'halfcourt_left',
      label: '中场左边线 (0, 14)',
      xM: 0.0,
      yM: 14.0,
      xNorm: 0.0,
      yNorm: 1.0,
    ),
    LandmarkPreset(
      id: 'halfcourt_center',
      label: '中场中圈点 (7.5, 14)',
      xM: 7.5,
      yM: 14.0,
      xNorm: 0.5,
      yNorm: 1.0,
    ),
    LandmarkPreset(
      id: 'halfcourt_right',
      label: '中场右边线 (15, 14)',
      xM: 15.0,
      yM: 14.0,
      xNorm: 1.0,
      yNorm: 1.0,
    ),
  ];
}

/// Complete serialized output of the basketball analysis pipeline.
/// Includes smooth frame interpolation (`interpolateFrame`) and time-sliced live stats (`computeLiveStatsAt`).
class AnalysisResult {
  final String version;
  final ProjectMeta meta;
  final CourtCalibration calibration;
  final List<PlayerInfo> players;
  final List<GameSegment> games;
  final List<GameEvent> events;
  final List<TelemetryFrame> frames;
  final Map<String, Map<String, PlayerStats>> gameStats;
  final Map<String, PlayerStats> totalStats;

  const AnalysisResult({
    this.version = '1.0',
    required this.meta,
    required this.calibration,
    required this.players,
    required this.games,
    required this.events,
    required this.frames,
    required this.gameStats,
    required this.totalStats,
  });

  factory AnalysisResult.fromJsonString(String rawJson) {
    final decoded = jsonDecode(rawJson) as Map<String, dynamic>;
    return AnalysisResult.fromJson(decoded);
  }

  factory AnalysisResult.fromJson(Map<String, dynamic> json) {
    final rawGameStats = json['game_stats'] as Map<String, dynamic>? ?? {};
    final parsedGameStats = <String, Map<String, PlayerStats>>{};
    rawGameStats.forEach((gameId, rosterMap) {
      final map = <String, PlayerStats>{};
      if (rosterMap is Map) {
        rosterMap.forEach((pid, statsVal) {
          if (statsVal is Map) {
            map[pid.toString()] =
                PlayerStats.fromJson(Map<String, dynamic>.from(statsVal));
          }
        });
      }
      parsedGameStats[gameId] = map;
    });

    final rawTotalStats = json['total_stats'] as Map<String, dynamic>? ?? {};
    final parsedTotalStats = <String, PlayerStats>{};
    rawTotalStats.forEach((pid, statsVal) {
      if (statsVal is Map) {
        parsedTotalStats[pid] =
            PlayerStats.fromJson(Map<String, dynamic>.from(statsVal));
      }
    });

    return AnalysisResult(
      version: (json['version'] ?? '1.0').toString(),
      meta: ProjectMeta.fromJson(
        Map<String, dynamic>.from(json['meta'] as Map? ?? const {}),
      ),
      calibration: CourtCalibration.fromJson(
        Map<String, dynamic>.from(json['calibration'] as Map? ?? const {}),
      ),
      players: (json['players'] as List? ?? const [])
          .map((e) => PlayerInfo.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList(),
      games: (json['games'] as List? ?? const [])
          .map((e) => GameSegment.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList(),
      events: (json['events'] as List? ?? const [])
          .map((e) => GameEvent.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList(),
      frames: (json['frames'] as List? ?? const [])
          .map((e) => TelemetryFrame.fromJson(Map<String, dynamic>.from(e as Map)))
          .toList(),
      gameStats: parsedGameStats,
      totalStats: parsedTotalStats,
    );
  }

  Map<String, dynamic> toJson() => {
        'version': version,
        'meta': meta.toJson(),
        'calibration': calibration.toJson(),
        'players': players.map((p) => p.toJson()).toList(),
        'games': games.map((g) => g.toJson()).toList(),
        'events': events.map((e) => e.toJson()).toList(),
        'frames': frames.map((f) => f.toJson()).toList(),
        'game_stats': gameStats.map(
          (gid, roster) => MapEntry(
            gid,
            roster.map((pid, stats) => MapEntry(pid, stats.toJson())),
          ),
        ),
        'total_stats': totalStats.map((pid, stats) => MapEntry(pid, stats.toJson())),
      };

  PlayerInfo? playerById(String id) {
    for (final p in players) {
      if (p.id == id) return p;
    }
    return null;
  }

  GameSegment? gameAt(double t) {
    if (games.isEmpty) return null;
    for (final g in games) {
      if (t >= g.startSec && t <= g.endSec) return g;
    }
    return t < games.first.startSec ? games.first : games.last;
  }

  /// Binary-search + smooth linear interpolation of player positions, bboxes, and ball state at `t`.
  TelemetryFrame? interpolateFrame(double t) {
    if (frames.isEmpty) return null;
    if (frames.length == 1 || t <= frames.first.t) return frames.first;
    if (t >= frames.last.t) return frames.last;

    // Binary search for largest index lo where frames[lo].t <= t
    int lo = 0;
    int hi = frames.length - 1;
    while (lo + 1 < hi) {
      final mid = (lo + hi) >> 1;
      if (frames[mid].t <= t) {
        lo = mid;
      } else {
        hi = mid;
      }
    }

    final f0 = frames[lo];
    final f1 = frames[hi];
    final dt = f1.t - f0.t;
    final alpha = dt > 1e-6 ? ((t - f0.t) / dt).clamp(0.0, 1.0) : 0.0;

    // Interpolate players present in both frames; hold single-frame players cleanly.
    final map1 = <String, FramePlayerState>{
      for (final p in f1.players) p.id: p,
    };
    final interpPlayers = <FramePlayerState>[];
    final seen = <String>{};

    for (final p0 in f0.players) {
      seen.add(p0.id);
      final p1 = map1[p0.id];
      if (p1 == null) {
        if (alpha < 0.5) interpPlayers.add(p0);
      } else {
        final bbox = (p0.bbox.length == 4 && p1.bbox.length == 4)
            ? List<double>.generate(
                4,
                (i) => _lerp(p0.bbox[i], p1.bbox[i], alpha),
              )
            : p0.bbox;
        interpPlayers.add(
          FramePlayerState(
            id: p0.id,
            x: _lerp(p0.x, p1.x, alpha),
            y: _lerp(p0.y, p1.y, alpha),
            bbox: bbox,
          ),
        );
      }
    }
    if (alpha >= 0.5) {
      for (final p1 in f1.players) {
        if (!seen.contains(p1.id)) {
          interpPlayers.add(p1);
        }
      }
    }

    // Interpolate ball
    FrameBallState? interpBall;
    final b0 = f0.ball;
    final b1 = f1.ball;
    if (b0 != null && b1 != null) {
      final bbox = (b0.bbox != null &&
              b1.bbox != null &&
              b0.bbox!.length == 4 &&
              b1.bbox!.length == 4)
          ? List<double>.generate(
              4,
              (i) => _lerp(b0.bbox![i], b1.bbox![i], alpha),
            )
          : (alpha < 0.5 ? b0.bbox : b1.bbox);
      interpBall = FrameBallState(
        x: _lerp(b0.x, b1.x, alpha),
        y: _lerp(b0.y, b1.y, alpha),
        h: _lerp(b0.h, b1.h, alpha),
        state: alpha < 0.5 ? b0.state : b1.state,
        owner: alpha < 0.5 ? b0.owner : b1.owner,
        bbox: bbox,
      );
    } else {
      interpBall = alpha < 0.5 ? b0 : b1;
    }

    return TelemetryFrame(
      t: t,
      gameId: alpha < 0.5 ? f0.gameId : f1.gameId,
      ball: interpBall,
      players: interpPlayers,
    );
  }

  /// Shared timestamp tolerance so live stats and event feeds always stay in lockstep.
  static const double eventTimeEps = 0.05;

  /// Compute live per-player statistics up to timestamp `t`.
  /// Pass `gameId = 'all'` (or empty string) for cumulative total stats across all games,
  /// or a specific `gameId` (e.g. `'game_1'`) for single-game stats.
  Map<String, PlayerStats> computeLiveStatsAt(double t, String gameId) {
    final isAll = gameId.isEmpty || gameId == 'all';
    final pts = <String, int>{};
    final reb = <String, int>{};
    final ast = <String, int>{};

    // Seed roster so players with 0 stats still appear in the leaderboard.
    if (isAll) {
      for (final p in players) {
        pts[p.id] = 0;
        reb[p.id] = 0;
        ast[p.id] = 0;
      }
    } else {
      final seg = games.where((g) => g.gameId == gameId).firstOrNull;
      final ids = seg != null && seg.roster.isNotEmpty
          ? seg.roster
          : players.map((p) => p.id);
      for (final pid in ids) {
        pts[pid] = 0;
        reb[pid] = 0;
        ast[pid] = 0;
      }
    }

    for (final ev in events) {
      if (ev.t > t + eventTimeEps) continue;
      if (!isAll && ev.gameId != gameId) continue;

      final pid = ev.playerId;
      pts.putIfAbsent(pid, () => 0);
      reb.putIfAbsent(pid, () => 0);
      ast.putIfAbsent(pid, () => 0);

      switch (ev.type.toUpperCase()) {
        case 'SCORE':
          pts[pid] = pts[pid]! + (ev.points > 0 ? ev.points : 1);
          break;
        case 'REBOUND':
          reb[pid] = reb[pid]! + 1;
          break;
        case 'ASSIST':
          ast[pid] = ast[pid]! + 1;
          break;
      }
    }

    return {
      for (final pid in pts.keys)
        pid: PlayerStats(
          playerId: pid,
          points: pts[pid] ?? 0,
          rebounds: reb[pid] ?? 0,
          assists: ast[pid] ?? 0,
        ),
    };
  }

  /// Extract a player's recent normalized court path `[x, y]` over the past `windowSec`.
  List<({double x, double y, double ageRatio})> playerTrailAt(
    String playerId,
    double t, {
    double windowSec = 2.5,
  }) {
    if (frames.isEmpty) return const [];
    final tStart = math.max(0.0, t - windowSec);
    final result = <({double x, double y, double ageRatio})>[];
    for (final f in frames) {
      if (f.t < tStart) continue;
      if (f.t > t) break;
      for (final p in f.players) {
        if (p.id == playerId) {
          final age = windowSec > 0 ? ((t - f.t) / windowSec).clamp(0.0, 1.0) : 0.0;
          result.add((x: p.x, y: p.y, ageRatio: age));
          break;
        }
      }
    }
    final current = interpolateFrame(t);
    if (current != null) {
      for (final p in current.players) {
        if (p.id == playerId) {
          result.add((x: p.x, y: p.y, ageRatio: 0.0));
          break;
        }
      }
    }
    return result;
  }

  /// Extract recent airborne ball samples (`PASS`, `SHOT`, `RIM`) for drawing dashed flight arcs.
  List<({double x, double y, double h, String state})> recentBallArcAt(
    double t, {
    double windowSec = 1.2,
  }) {
    if (frames.isEmpty) return const [];
    final tStart = math.max(0.0, t - windowSec);
    final arc = <({double x, double y, double h, String state})>[];
    for (final f in frames) {
      if (f.t < tStart) continue;
      if (f.t > t) break;
      final b = f.ball;
      if (b != null && (b.state == 'SHOT' || b.state == 'PASS' || b.state == 'RIM' || b.h > 0.15)) {
        arc.add((x: b.x, y: b.y, h: b.h, state: b.state));
      }
    }
    return arc;
  }

  /// Return events occurring shortly before `t` (for toast overlay / rim ripple).
  List<GameEvent> recentEventsAt(double t, {double windowSec = 2.6}) {
    return events
        .where((e) => e.t <= t && (t - e.t) <= windowSec)
        .toList()
      ..sort((a, b) => b.t.compareTo(a.t));
  }

  static double _lerp(double a, double b, double t) => a + (b - a) * t;
}

/// Health response from `GET /api/health`.
class ServerHealth {
  final String status;
  final String gpuName;
  final bool cudaAvailable;
  final bool ffmpegNvenc;
  final List<String> lanIps;
  final String projectDir;

  const ServerHealth({
    required this.status,
    required this.gpuName,
    required this.cudaAvailable,
    required this.ffmpegNvenc,
    required this.lanIps,
    required this.projectDir,
  });

  factory ServerHealth.fromJson(Map<String, dynamic> json) {
    final ips = json['lan_ips'];
    return ServerHealth(
      status: (json['status'] ?? 'unknown').toString(),
      gpuName: (json['gpu_name'] ?? 'Unknown GPU').toString(),
      cudaAvailable: json['cuda_available'] == true,
      ffmpegNvenc: json['ffmpeg_nvenc'] == true,
      lanIps: ips is List ? ips.map((e) => e.toString()).toList() : const [],
      projectDir: (json['project_dir'] ?? '').toString(),
    );
  }
}

/// Project summary item from `GET /api/projects`.
class ProjectSummary {
  final String projectId;
  final String name;
  final bool hasVideo;
  final bool hasCalibration;
  final bool hasTelemetry;
  final bool hasScanCheckpoint;
  final bool hasRoster;
  final String cameraAngle;
  final String createdAt;
  final bool isOfflineDemo;
  final String? parentProjectId;
  final int? segmentIndex;

  const ProjectSummary({
    required this.projectId,
    required this.name,
    required this.hasVideo,
    required this.hasCalibration,
    required this.hasTelemetry,
    this.hasScanCheckpoint = false,
    this.hasRoster = false,
    this.cameraAngle = 'center',
    this.createdAt = '',
    this.isOfflineDemo = false,
    this.parentProjectId,
    this.segmentIndex,
  });

  factory ProjectSummary.fromJson(Map<String, dynamic> json) {
    return ProjectSummary(
      projectId: (json['project_id'] ?? '').toString(),
      name: (json['name'] ?? json['project_id'] ?? '未命名项目').toString(),
      hasVideo: json['has_video'] == true,
      hasCalibration: json['has_calibration'] == true,
      hasTelemetry: json['has_telemetry'] == true,
      hasScanCheckpoint: json['has_scan_checkpoint'] == true,
      hasRoster: json['has_roster'] == true,
      cameraAngle: (json['camera_angle'] ?? 'center').toString(),
      createdAt: (json['created_at'] ?? '').toString(),
      parentProjectId: json['parent_project_id']?.toString(),
      segmentIndex:
          json['segment_index'] == null ? null : _toInt(json['segment_index']),
    );
  }
}

/// Classify a hex jersey/marker color into one of the 6 jersey color groups
/// matching `roster_checkpoint.py` when server color metadata is absent.
({String group, double sortKey}) classifyJerseyColorHex(String hex) {
  final cleaned = hex.trim().replaceFirst('#', '');
  int r = 180, g = 180, b = 180;
  try {
    if (cleaned.length == 6) {
      r = int.parse(cleaned.substring(0, 2), radix: 16);
      g = int.parse(cleaned.substring(2, 4), radix: 16);
      b = int.parse(cleaned.substring(4, 6), radix: 16);
    }
  } catch (_) {}

  final rf = r / 255.0;
  final gf = g / 255.0;
  final bf = b / 255.0;
  final maxC = math.max(rf, math.max(gf, bf));
  final minC = math.min(rf, math.min(gf, bf));
  final delta = maxC - minC;
  final sat = maxC > 1e-6 ? delta / maxC : 0.0;
  final val = maxC;

  double hue = 0.0;
  if (delta > 1e-6) {
    if (maxC == rf) {
      hue = 60.0 * (((gf - bf) / delta) % 6.0);
    } else if (maxC == gf) {
      hue = 60.0 * (((bf - rf) / delta) + 2.0);
    } else {
      hue = 60.0 * (((rf - gf) / delta) + 4.0);
    }
    if (hue < 0) hue += 360.0;
  }

  if (sat < 0.22) {
    if (val >= 0.58) {
      return (group: '浅色/白衣', sortKey: 1000.0 + (1.0 - val) * 100.0);
    }
    return (group: '深色/黑灰', sortKey: 2000.0 + val * 100.0);
  }
  if (hue < 36.0 || hue >= 335.0) {
    final hNorm = hue >= 335.0 ? hue - 360.0 : hue;
    return (group: '红橙系', sortKey: 3000.0 + hNorm + 30.0);
  }
  if (hue >= 175.0 && hue < 260.0) {
    return (group: '蓝色系', sortKey: 4000.0 + hue);
  }
  if (hue >= 36.0 && hue < 175.0) {
    return (group: '绿黄系', sortKey: 5000.0 + hue);
  }
  return (group: '紫粉系', sortKey: 6000.0 + hue);
}

/// Candidate player returned by `GET /api/projects/{id}/roster` for post-scan confirmation.
class CandidatePlayer {
  final String id;
  final String name;
  final String color;
  final String? avatarPath;
  final String? avatarUrl;
  final List<int> trackIds;
  final int frameCount;
  final double durationSec;
  final bool included;
  final String? mergeInto;
  final int order;
  final String jerseyHex;
  final String colorGroup;
  final double colorSortKey;
  final Map<String, double> overlaps;

  const CandidatePlayer({
    required this.id,
    required this.name,
    required this.color,
    this.avatarPath,
    this.avatarUrl,
    this.trackIds = const [],
    this.frameCount = 0,
    this.durationSec = 0.0,
    this.included = true,
    this.mergeInto,
    this.order = 0,
    this.jerseyHex = '',
    this.colorGroup = '',
    this.colorSortKey = 0.0,
    this.overlaps = const {},
  });

  double overlapWith(CandidatePlayer other) {
    final a = overlaps[other.id] ?? 0.0;
    final b = other.overlaps[id] ?? 0.0;
    return math.max(a, b);
  }

  String get effectiveColorGroup {
    if (colorGroup.isNotEmpty) return colorGroup;
    return classifyJerseyColorHex(jerseyHex.isNotEmpty ? jerseyHex : color).group;
  }

  double get effectiveColorSortKey {
    if (colorGroup.isNotEmpty) return colorSortKey;
    return classifyJerseyColorHex(jerseyHex.isNotEmpty ? jerseyHex : color).sortKey;
  }

  String get effectiveJerseyHex => jerseyHex.isNotEmpty ? jerseyHex : color;

  CandidatePlayer copyWith({
    String? id,
    String? name,
    String? color,
    String? avatarPath,
    String? avatarUrl,
    List<int>? trackIds,
    int? frameCount,
    double? durationSec,
    bool? included,
    String? mergeInto,
    bool clearMergeInto = false,
    int? order,
    String? jerseyHex,
    String? colorGroup,
    double? colorSortKey,
    Map<String, double>? overlaps,
  }) {
    return CandidatePlayer(
      id: id ?? this.id,
      name: name ?? this.name,
      color: color ?? this.color,
      avatarPath: avatarPath ?? this.avatarPath,
      avatarUrl: avatarUrl ?? this.avatarUrl,
      trackIds: trackIds ?? this.trackIds,
      frameCount: frameCount ?? this.frameCount,
      durationSec: durationSec ?? this.durationSec,
      included: included ?? this.included,
      mergeInto: clearMergeInto ? null : (mergeInto ?? this.mergeInto),
      order: order ?? this.order,
      jerseyHex: jerseyHex ?? this.jerseyHex,
      colorGroup: colorGroup ?? this.colorGroup,
      colorSortKey: colorSortKey ?? this.colorSortKey,
      overlaps: overlaps ?? this.overlaps,
    );
  }

  factory CandidatePlayer.fromJson(Map<String, dynamic> json) {
    final rawTracks = json['track_ids'];
    final rawMerge = json['merge_into'];
    final rawOverlaps = json['overlaps'];
    final parsedOverlaps = <String, double>{};
    if (rawOverlaps is Map) {
      rawOverlaps.forEach((k, v) {
        parsedOverlaps[k.toString()] = _toDouble(v, 0.0);
      });
    }
    return CandidatePlayer(
      id: (json['id'] ?? '').toString(),
      name: (json['name'] ?? json['id'] ?? '').toString(),
      color: (json['color'] ?? '#FB923C').toString(),
      avatarPath: json['avatar_path']?.toString(),
      avatarUrl: json['avatar_url']?.toString(),
      trackIds:
          rawTracks is List ? rawTracks.map((e) => _toInt(e)).toList() : const [],
      frameCount: _toInt(json['frame_count'], 0),
      durationSec: _toDouble(json['duration_sec'], 0.0),
      included: json['included'] != false,
      mergeInto: (rawMerge == null || rawMerge.toString().isEmpty)
          ? null
          : rawMerge.toString(),
      order: _toInt(json['order'], 0),
      jerseyHex: (json['jersey_hex'] ?? '').toString(),
      colorGroup: (json['color_group'] ?? '').toString(),
      colorSortKey: _toDouble(json['color_sort_key'], 0.0),
      overlaps: parsedOverlaps,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'color': color,
        'avatar_path': avatarPath,
        'avatar_url': avatarUrl,
        'track_ids': trackIds,
        'frame_count': frameCount,
        'duration_sec': durationSec,
        'included': included,
        'merge_into': mergeInto,
        'order': order,
        'jersey_hex': jerseyHex,
        'color_group': colorGroup,
        'color_sort_key': colorSortKey,
        'overlaps': overlaps,
      };
}

/// Response from `GET /api/projects/{id}/roster`.
class RosterResponse {
  final String projectId;
  final bool hasScanCheckpoint;
  final String? rosterSheetUrl;
  final List<CandidatePlayer> candidates;

  const RosterResponse({
    required this.projectId,
    required this.hasScanCheckpoint,
    this.rosterSheetUrl,
    required this.candidates,
  });

  factory RosterResponse.fromJson(Map<String, dynamic> json) {
    final raw = json['candidates'];
    return RosterResponse(
      projectId: (json['project_id'] ?? '').toString(),
      hasScanCheckpoint: json['has_scan_checkpoint'] == true,
      rosterSheetUrl: json['roster_sheet_url']?.toString(),
      candidates: raw is List
          ? raw
              .map((e) => CandidatePlayer.fromJson(Map<String, dynamic>.from(e as Map)))
              .toList()
          : const [],
    );
  }
}

/// Background job progress from `GET /api/jobs/{job_id}`.
class JobStatus {
  final String jobId;
  final String type;
  final String status;
  final double progress;
  final String message;
  final String? resultUrl;
  final String? error;

  const JobStatus({
    required this.jobId,
    required this.type,
    required this.status,
    required this.progress,
    required this.message,
    this.resultUrl,
    this.error,
  });

  bool get isFinished =>
      status == 'completed' || status == 'done' || status == 'failed';
  bool get isCompleted => status == 'completed' || status == 'done';
  bool get isFailed => status == 'failed';

  factory JobStatus.fromJson(Map<String, dynamic> json) {
    return JobStatus(
      jobId: (json['job_id'] ?? '').toString(),
      type: (json['type'] ?? '').toString(),
      status: (json['status'] ?? 'pending').toString(),
      progress: _toDouble(json['progress'], 0.0).clamp(0.0, 1.0),
      message: (json['message'] ?? '').toString(),
      resultUrl: json['result_url']?.toString(),
      error: json['error']?.toString(),
    );
  }
}

/// Result returned by `POST /api/projects/{project_id}/calibrate`.
class CalibrationResponse {
  final CourtCalibration calibration;
  final double reprojectionErrorM;
  final String cameraAngle;

  const CalibrationResponse({
    required this.calibration,
    required this.reprojectionErrorM,
    required this.cameraAngle,
  });

  factory CalibrationResponse.fromJson(Map<String, dynamic> json) {
    final calib = CourtCalibration.fromJson(
      Map<String, dynamic>.from(json['calibration'] as Map),
    );
    return CalibrationResponse(
      calibration: calib,
      reprojectionErrorM: _toDouble(json['reprojection_error_m']),
      cameraAngle: (json['camera_angle'] ?? calib.cameraAngle).toString(),
    );
  }
}
