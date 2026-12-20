import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import 'package:basketball_video_maker/models/telemetry.dart';

void main() {
  group('Telemetry JSON parsing & interpolation', () {
    test('parses demo_telemetry.json and defaults cameraAngle to center', () {
      final file = File('assets/demo_telemetry.json');
      expect(file.existsSync(), isTrue);

      final result = AnalysisResult.fromJsonString(file.readAsStringSync());
      expect(result.version, '1.0');
      expect(result.meta.fps, 30.0);
      expect(result.meta.durationSec, greaterThan(20.0));
      expect(result.calibration.cameraAngle, 'center');
      expect(result.players.length, 5);
      expect(result.games.length, 2);
      expect(result.events.length, greaterThanOrEqualTo(6));
      expect(result.frames.length, greaterThan(100));
    });

    test('parses oblique camera_angle when explicitly present', () {
      final calib = CourtCalibration.fromJson({
        'image_width': 1280,
        'image_height': 720,
        'court_points_px': [
          [100, 300],
          [900, 320],
          [850, 620],
          [180, 600],
        ],
        'court_points_m': [
          [0.0, 0.0],
          [9.95, 0.0],
          [9.95, 5.8],
          [5.05, 5.8],
        ],
        'homography': [
          [1, 0, 0],
          [0, 1, 0],
          [0, 0, 1],
        ],
        'rim_bbox': [600, 200, 640, 220],
        'backboard_bbox': [560, 160, 680, 220],
        'rim_court_xy': [0.5, 0.1125],
        'court_polygon_px': [],
        'camera_angle': 'left',
      });
      expect(calib.cameraAngle, 'left');
      expect(calib.toJson()['camera_angle'], 'left');
    });

    test('interpolateFrame linearly blends player positions, bboxes, and ball height', () {
      final sample = AnalysisResult(
        meta: const ProjectMeta(
          videoPath: 'demo.mp4',
          fps: 30,
          telemetryHz: 15,
          durationSec: 2.0,
        ),
        calibration: const CourtCalibration(
          imageWidth: 1280,
          imageHeight: 720,
          courtPointsPx: [],
          courtPointsM: [],
          homography: [],
          rimBbox: [620, 200, 660, 220],
          backboardBbox: [600, 170, 680, 220],
          rimCourtXy: [0.5, 0.1125],
          courtPolygonPx: [],
          cameraAngle: 'right',
        ),
        players: const [
          PlayerInfo(id: 'p1', name: '小王', color: '#FF5A36'),
        ],
        games: const [
          GameSegment(
            gameId: 'game_1',
            index: 1,
            startSec: 0.0,
            endSec: 2.0,
            roster: ['p1'],
          ),
        ],
        events: const [
          GameEvent(
            id: 'e1',
            gameId: 'game_1',
            t: 0.5,
            type: 'SCORE',
            playerId: 'p1',
            points: 2,
          ),
          GameEvent(
            id: 'e2',
            gameId: 'game_1',
            t: 1.5,
            type: 'REBOUND',
            playerId: 'p1',
          ),
        ],
        frames: const [
          TelemetryFrame(
            t: 0.0,
            gameId: 'game_1',
            ball: FrameBallState(
              x: 0.2,
              y: 0.4,
              h: 0.0,
              state: 'SHOT',
              owner: 'p1',
              bbox: [0.2, 0.4, 0.22, 0.42],
            ),
            players: [
              FramePlayerState(
                id: 'p1',
                x: 0.2,
                y: 0.4,
                bbox: [0.1, 0.2, 0.2, 0.4],
              ),
            ],
          ),
          TelemetryFrame(
            t: 1.0,
            gameId: 'game_1',
            ball: FrameBallState(
              x: 0.6,
              y: 0.2,
              h: 1.0,
              state: 'SHOT',
              owner: null,
              bbox: [0.6, 0.2, 0.62, 0.22],
            ),
            players: [
              FramePlayerState(
                id: 'p1',
                x: 0.4,
                y: 0.6,
                bbox: [0.3, 0.4, 0.4, 0.6],
              ),
            ],
          ),
        ],
        gameStats: const {},
        totalStats: const {},
      );

      final mid = sample.interpolateFrame(0.5);
      expect(mid, isNotNull);
      expect(mid!.players.single.x, closeTo(0.3, 1e-6));
      expect(mid.players.single.y, closeTo(0.5, 1e-6));
      expect(mid.players.single.bbox[0], closeTo(0.2, 1e-6));
      expect(mid.ball!.x, closeTo(0.4, 1e-6));
      expect(mid.ball!.y, closeTo(0.3, 1e-6));
      expect(mid.ball!.h, closeTo(0.5, 1e-6));

      final statsAt1 = sample.computeLiveStatsAt(1.0, 'game_1');
      expect(statsAt1['p1']!.points, 2);
      expect(statsAt1['p1']!.rebounds, 0);

      final statsAt2 = sample.computeLiveStatsAt(2.0, 'all');
      expect(statsAt2['p1']!.points, 2);
      expect(statsAt2['p1']!.rebounds, 1);
    });

    test('default FIBA landmark catalog contains >= 13 points for oblique calibration', () {
      expect(LandmarkPreset.defaultFibaLandmarks.length, greaterThanOrEqualTo(13));
      final ids = LandmarkPreset.defaultFibaLandmarks.map((e) => e.id).toSet();
      expect(ids, containsAll(['baseline_left', 'ft_elbow_left', 'three_pt_top', 'halfcourt_center']));
    });
  });
}
