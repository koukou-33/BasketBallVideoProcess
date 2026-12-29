import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:http/http.dart' as http;

import '../models/telemetry.dart';

/// LAN FastAPI client + offline asset fallback for BasketballVideoMaker.
class ApiClient extends ChangeNotifier {
  ApiClient({
    String initialBaseUrl = 'http://192.168.1.100:8000',
    http.Client? httpClient,
  })  : _baseUrl = _normalizeBaseUrl(initialBaseUrl),
        _http = httpClient ?? http.Client();

  final http.Client _http;

  String _baseUrl;
  bool _isConnected = false;
  bool _isLoading = false;
  String? _lastError;
  ServerHealth? _health;
  List<LandmarkPreset> _landmarks = LandmarkPreset.defaultFibaLandmarks;
  List<ProjectSummary> _projects = const [];
  AnalysisResult? _offlineDemoCache;

  String get baseUrl => _baseUrl;
  bool get isConnected => _isConnected;
  bool get isLoading => _isLoading;
  String? get lastError => _lastError;
  ServerHealth? get health => _health;
  List<LandmarkPreset> get landmarks => _landmarks;
  List<ProjectSummary> get projects => _projects;

  static const ProjectSummary offlineDemoSummary = ProjectSummary(
    projectId: 'offline_demo',
    name: '内置离线演示 (2场野球 · 5人轮换)',
    hasVideo: false,
    hasCalibration: true,
    hasTelemetry: true,
    cameraAngle: 'center',
    createdAt: 'Offline Bundled Asset',
    isOfflineDemo: true,
  );

  static String _normalizeBaseUrl(String raw) {
    var url = raw.trim();
    if (url.isEmpty) return 'http://127.0.0.1:8000';
    if (!url.startsWith('http://') && !url.startsWith('https://')) {
      url = 'http://$url';
    }
    while (url.endsWith('/')) {
      url = url.substring(0, url.length - 1);
    }
    return url;
  }

  void setBaseUrl(String newUrl) {
    _baseUrl = _normalizeBaseUrl(newUrl);
    _isConnected = false;
    _health = null;
    notifyListeners();
  }

  Uri _uri(String path) => Uri.parse('$_baseUrl$path');

  String frame0Url(String projectId) => '$_baseUrl/api/projects/$projectId/frame0';

  String rosterSheetUrl(String projectId) =>
      '$_baseUrl/api/projects/$projectId/roster/sheet';

  String resolveMediaUrl(String? pathOrUrl) {
    if (pathOrUrl == null || pathOrUrl.isEmpty) return '';
    if (pathOrUrl.startsWith('http://') || pathOrUrl.startsWith('https://')) {
      return pathOrUrl;
    }
    return '$_baseUrl${pathOrUrl.startsWith('/') ? '' : '/'}$pathOrUrl';
  }

  String sourceVideoUrl(String projectId) =>
      '$_baseUrl/api/projects/$projectId/video/source';

  String exportVideoUrl(String projectId) =>
      '$_baseUrl/api/projects/$projectId/video/export';

  /// Check `GET /api/health`, then refresh landmarks & project list.
  Future<bool> checkHealthAndRefresh() async {
    _isLoading = true;
    _lastError = null;
    notifyListeners();

    try {
      final resp = await _http
          .get(_uri('/api/health'))
          .timeout(const Duration(seconds: 4));
      if (resp.statusCode == 200) {
        final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
        _health = ServerHealth.fromJson(data);
        _isConnected = true;
        await Future.wait([
          fetchLandmarks(),
          fetchProjects(),
        ]);
        _isLoading = false;
        notifyListeners();
        return true;
      } else {
        _isConnected = false;
        _lastError = '服务器返回 HTTP ${resp.statusCode}';
      }
    } catch (e) {
      _isConnected = false;
      _health = null;
      _lastError = '未连接到局域网电脑 ($e)，已启用离线演示模式';
      _projects = const [offlineDemoSummary];
    }

    _isLoading = false;
    notifyListeners();
    return false;
  }

  /// Fetch FIBA half-court landmark catalog from `GET /api/landmarks`.
  Future<List<LandmarkPreset>> fetchLandmarks() async {
    try {
      final resp = await _http
          .get(_uri('/api/landmarks'))
          .timeout(const Duration(seconds: 4));
      if (resp.statusCode == 200) {
        final decoded = jsonDecode(utf8.decode(resp.bodyBytes));
        final List<dynamic> list = decoded is List
            ? decoded
            : (decoded is Map && decoded['landmarks'] is List
                ? decoded['landmarks'] as List
                : const []);
        if (list.isNotEmpty) {
          _landmarks = list
              .map((e) => LandmarkPreset.fromJson(Map<String, dynamic>.from(e as Map)))
              .toList();
          notifyListeners();
        }
      }
    } catch (_) {
      // Keep defaultFibaLandmarks fallback.
    }
    return _landmarks;
  }

  /// Fetch projects list from `GET /api/projects` and append offline demo fallback.
  Future<List<ProjectSummary>> fetchProjects() async {
    try {
      final resp = await _http
          .get(_uri('/api/projects'))
          .timeout(const Duration(seconds: 5));
      if (resp.statusCode == 200) {
        final decoded = jsonDecode(utf8.decode(resp.bodyBytes));
        final List<dynamic> list = decoded is List
            ? decoded
            : (decoded is Map && decoded['projects'] is List
                ? decoded['projects'] as List
                : const []);
        final remote = list
            .map((e) => ProjectSummary.fromJson(Map<String, dynamic>.from(e as Map)))
            .toList();
        _projects = [...remote, offlineDemoSummary];
        notifyListeners();
        return _projects;
      }
    } catch (_) {
      // Fallback to offline demo only
    }
    _projects = const [offlineDemoSummary];
    notifyListeners();
    return _projects;
  }

  /// Upload a local mobile video to `POST /api/projects/upload`.
  Future<ProjectSummary> uploadVideo(File videoFile, {String? name}) async {
    final request = http.MultipartRequest('POST', _uri('/api/projects/upload'));
    if (name != null && name.trim().isNotEmpty) {
      request.fields['name'] = name.trim();
    }
    request.files.add(await http.MultipartFile.fromPath('file', videoFile.path));
    final streamed = await request.send().timeout(const Duration(minutes: 5));
    final resp = await http.Response.fromStream(streamed);
    if (resp.statusCode != 200 && resp.statusCode != 201) {
      throw HttpException('上传视频失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    final summary = ProjectSummary.fromJson(data);
    await fetchProjects();
    return summary;
  }

  /// Submit >= 4 free-selected visible landmarks + rim/backboard bboxes to `/calibrate`.
  Future<CalibrationResponse> submitCalibration({
    required String projectId,
    required List<({String landmarkId, double xPx, double yPx})> points,
    required List<double> rimBbox,
    required List<double> backboardBbox,
    required int imageWidth,
    required int imageHeight,
  }) async {
    final payload = {
      'points': points
          .map((p) => {
                'landmark_id': p.landmarkId,
                'x_px': p.xPx,
                'y_px': p.yPx,
              })
          .toList(),
      'rim_bbox': rimBbox,
      'backboard_bbox': backboardBbox,
      'image_width': imageWidth,
      'image_height': imageHeight,
    };

    final resp = await _http
        .post(
          _uri('/api/projects/$projectId/calibrate'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(const Duration(seconds: 15));

    if (resp.statusCode != 200) {
      throw HttpException('标定提交失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    return CalibrationResponse.fromJson(data);
  }

  /// Launch Stage-1 full-video GPU scan via `POST /api/projects/{id}/scan`.
  Future<String> startScan(
    String projectId, {
    String scoringRule = '1_2_pickup',
  }) async {
    final resp = await _http
        .post(
          _uri('/api/projects/$projectId/scan'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode({'scoring_rule': scoringRule}),
        )
        .timeout(const Duration(seconds: 15));
    if (resp.statusCode != 200 && resp.statusCode != 202) {
      throw HttpException('启动全帧扫描失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    return (data['job_id'] ?? '').toString();
  }

  /// Fetch post-scan candidate roster via `GET /api/projects/{id}/roster`.
  Future<RosterResponse> fetchRoster(String projectId) async {
    final resp = await _http
        .get(_uri('/api/projects/$projectId/roster'))
        .timeout(const Duration(seconds: 10));
    if (resp.statusCode != 200) {
      throw HttpException('获取球员候选列表失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    return RosterResponse.fromJson(data);
  }

  /// Submit confirmed & arranged roster for Stage-2 processing via `POST /api/projects/{id}/process`.
  Future<({String jobId, String status})> processRoster(
    String projectId, {
    required List<CandidatePlayer> candidates,
    String scoringRule = '1_2_pickup',
    String? focusPlayerId,
    bool autoRender = false,
  }) async {
    final payload = {
      'candidates': candidates.map((c) => c.toJson()).toList(),
      'scoring_rule': scoringRule,
      'focus_player_id': focusPlayerId,
      'auto_render': autoRender,
    };
    final resp = await _http
        .post(
          _uri('/api/projects/$projectId/process'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(const Duration(seconds: 20));
    if (resp.statusCode != 200 && resp.statusCode != 202) {
      throw HttpException('提交球员确认并处理失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    return (
      jobId: (data['job_id'] ?? '').toString(),
      status: (data['status'] ?? 'queued').toString(),
    );
  }

  /// Detect scene/camera-cut segments via `POST /api/projects/{id}/detect-segments`.
  Future<Map<String, dynamic>> detectSegments(String projectId) async {
    final resp = await _http
        .post(_uri('/api/projects/$projectId/detect-segments'))
        .timeout(const Duration(minutes: 2));
    if (resp.statusCode != 200) {
      throw HttpException('自动检测分段失败 (${resp.statusCode}): ${resp.body}');
    }
    return jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
  }

  /// Split a multi-camera video into independent child projects via `POST /api/projects/{id}/split`.
  Future<Map<String, dynamic>> splitProject(
    String projectId, {
    List<Map<String, dynamic>>? segments,
  }) async {
    final resp = await _http
        .post(
          _uri('/api/projects/$projectId/split'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(segments == null ? const {} : {'segments': segments}),
        )
        .timeout(const Duration(minutes: 3));
    if (resp.statusCode != 200) {
      throw HttpException('视频拆分失败 (${resp.statusCode}): ${resp.body}');
    }
    await fetchProjects();
    return jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
  }

  /// Merge box-score telemetry across multiple clips via `POST /api/sessions/merge`.
  Future<Map<String, dynamic>> mergeSessions({
    required List<String> projectIds,
    String title = '合并多段比赛统计',
    Map<String, String>? nameAliases,
  }) async {
    final payload = <String, dynamic>{
      'project_ids': projectIds,
      'title': title,
      if (nameAliases != null && nameAliases.isNotEmpty)
        'name_aliases': nameAliases,
    };
    final resp = await _http
        .post(
          _uri('/api/sessions/merge'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(const Duration(seconds: 20));
    if (resp.statusCode != 200) {
      throw HttpException('合并统计失败 (${resp.statusCode}): ${resp.body}');
    }
    return jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
  }

  /// List saved merged sessions via `GET /api/sessions`.
  Future<List<Map<String, dynamic>>> fetchSessions() async {
    final resp = await _http
        .get(_uri('/api/sessions'))
        .timeout(const Duration(seconds: 10));
    if (resp.statusCode != 200) return const [];
    final decoded = jsonDecode(utf8.decode(resp.bodyBytes));
    final list = decoded is List
        ? decoded
        : (decoded is Map && decoded['sessions'] is List
            ? decoded['sessions'] as List
            : const []);
    return list.map((e) => Map<String, dynamic>.from(e as Map)).toList();
  }

  /// Launch background RTX 3060 AI analysis via `POST /api/projects/{id}/analyze`.
  Future<String> startAnalysis(
    String projectId, {
    String scoringRule = '1_2_pickup',
  }) async {
    final resp = await _http
        .post(
          _uri('/api/projects/$projectId/analyze'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode({'scoring_rule': scoringRule}),
        )
        .timeout(const Duration(seconds: 15));
    if (resp.statusCode != 200 && resp.statusCode != 202) {
      throw HttpException('启动AI分析失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    return (data['job_id'] ?? '').toString();
  }

  /// Launch background 9:16 MP4 export via `POST /api/projects/{id}/export`.
  Future<String> startExport(
    String projectId, {
    String? focusPlayerId,
    String scoringRule = '1_2_pickup',
    double outroSec = 7.0,
  }) async {
    final resp = await _http
        .post(
          _uri('/api/projects/$projectId/export'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode({
            'focus_player_id': focusPlayerId,
            'scoring_rule': scoringRule,
            'outro_sec': outroSec,
          }),
        )
        .timeout(const Duration(seconds: 15));
    if (resp.statusCode != 200 && resp.statusCode != 202) {
      throw HttpException('启动导出失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    return (data['job_id'] ?? '').toString();
  }

  /// Launch background 3D court shot close-up highlight via `POST /api/projects/{id}/shot3d`.
  Future<String> startShot3D(
    String projectId, {
    String? eventId,
    String? focusPlayerId,
    String layout = 'split_9x16',
    String bodyModel = 'smpl',
  }) async {
    final resp = await _http
        .post(
          _uri('/api/projects/$projectId/shot3d'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode({
            'event_id': eventId,
            'focus_player_id': focusPlayerId,
            'layout': layout,
            'body_model': bodyModel,
          }),
        )
        .timeout(const Duration(seconds: 15));
    if (resp.statusCode != 200 && resp.statusCode != 202) {
      throw HttpException('启动 3D 进球特写失败 (${resp.statusCode}): ${resp.body}');
    }
    final data = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    return (data['job_id'] ?? '').toString();
  }

  /// Poll `GET /api/jobs/{job_id}` until completion or failure.
  Stream<JobStatus> pollJob(
    String jobId, {
    Duration interval = const Duration(milliseconds: 900),
  }) async* {
    while (true) {
      final resp = await _http
          .get(_uri('/api/jobs/$jobId'))
          .timeout(const Duration(seconds: 10));
      if (resp.statusCode != 200) {
        throw HttpException('轮询任务失败 (${resp.statusCode}): ${resp.body}');
      }
      final status = JobStatus.fromJson(
        jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>,
      );
      yield status;
      if (status.isFinished) break;
      await Future<void>.delayed(interval);
    }
  }

  /// Load telemetry for `projectId` (from LAN server or bundled offline asset).
  Future<AnalysisResult> fetchTelemetry(String projectId) async {
    if (projectId == 'offline_demo') {
      return loadOfflineDemo();
    }
    try {
      final resp = await _http
          .get(_uri('/api/projects/$projectId/telemetry'))
          .timeout(const Duration(seconds: 12));
      if (resp.statusCode == 200) {
        return AnalysisResult.fromJsonString(utf8.decode(resp.bodyBytes));
      }
      throw HttpException('获取遥测失败 (${resp.statusCode})');
    } catch (e) {
      if (projectId == 'demo') {
        return loadOfflineDemo();
      }
      rethrow;
    }
  }

  /// Load bundled `assets/demo_telemetry.json` so the app runs offline immediately.
  Future<AnalysisResult> loadOfflineDemo() async {
    if (_offlineDemoCache != null) return _offlineDemoCache!;
    final raw = await rootBundle.loadString('assets/demo_telemetry.json');
    _offlineDemoCache = AnalysisResult.fromJsonString(raw);
    return _offlineDemoCache!;
  }

  /// Rename or merge players via `PATCH /api/projects/{project_id}/players`.
  Future<AnalysisResult?> patchPlayers(
    String projectId, {
    Map<String, String>? rename,
    List<({String sourceId, String targetId})>? merge,
  }) async {
    if (projectId == 'offline_demo') return null;
    final body = <String, dynamic>{};
    if (rename != null && rename.isNotEmpty) {
      body['rename'] = rename;
    }
    if (merge != null && merge.isNotEmpty) {
      body['merge'] = merge
          .map((m) => {'source_id': m.sourceId, 'target_id': m.targetId})
          .toList();
    }
    final resp = await _http
        .patch(
          _uri('/api/projects/$projectId/players'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(body),
        )
        .timeout(const Duration(seconds: 12));
    if (resp.statusCode != 200) {
      throw HttpException('更新球员信息失败 (${resp.statusCode}): ${resp.body}');
    }
    return fetchTelemetry(projectId);
  }

  /// Edit or delete a detected event via `PATCH /api/projects/{project_id}/events/{event_id}`.
  Future<AnalysisResult?> patchEvent(
    String projectId,
    String eventId, {
    String? playerId,
    String? type,
    int? points,
    bool? deleted,
  }) async {
    if (projectId == 'offline_demo') return null;
    final body = <String, dynamic>{};
    if (playerId != null) body['player_id'] = playerId;
    if (type != null) body['type'] = type;
    if (points != null) body['points'] = points;
    if (deleted != null) body['deleted'] = deleted;

    final resp = await _http
        .patch(
          _uri('/api/projects/$projectId/events/$eventId'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(body),
        )
        .timeout(const Duration(seconds: 12));
    if (resp.statusCode != 200) {
      throw HttpException('修改事件失败 (${resp.statusCode}): ${resp.body}');
    }
    return fetchTelemetry(projectId);
  }

  @override
  void dispose() {
    _http.close();
    super.dispose();
  }
}
