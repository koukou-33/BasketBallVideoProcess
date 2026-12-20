import 'dart:async';

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../models/telemetry.dart';
import '../services/api_client.dart';
import '../theme/broadcast_theme.dart';

/// Two-stage post-scan player confirmation & arrangement screen + event review:
/// Step 1: Full-frame GPU scan (`POST /scan`)
/// Step 2: Confirm on-court players vs spectators, rename, color, merge duplicates, arrange order (`GET /roster`)
/// Step 3: Process confirmed roster (`POST /process`) -> update telemetry & return to 9:16 preview
class PlayerReviewScreen extends StatefulWidget {
  const PlayerReviewScreen({
    super.key,
    required this.project,
    required this.analysis,
  });

  final ProjectSummary project;
  final AnalysisResult analysis;

  @override
  State<PlayerReviewScreen> createState() => _PlayerReviewScreenState();
}

enum _RosterSortMode { colorGroup, duration, customOrder }

class _PlayerReviewScreenState extends State<PlayerReviewScreen>
    with SingleTickerProviderStateMixin {
  static const List<String> _paletteHex = [
    '#EA580C',
    '#FB923C',
    '#38BDF8',
    '#34D399',
    '#FBBF24',
    '#A78BFA',
    '#F43F5E',
    '#2DD4BF',
  ];

  late TabController _tabController;
  late AnalysisResult _analysis;
  List<CandidatePlayer> _candidates = [];
  bool _hasScanCheckpoint = false;
  _RosterSortMode _sortMode = _RosterSortMode.colorGroup;

  bool _onlyLowConfidence = false;
  bool _isBusy = false;
  JobStatus? _activeJob;
  String? _statusMessage;
  bool _statusIsError = false;
  StreamSubscription<JobStatus>? _jobSub;

  @override
  void initState() {
    super.initState();
    _tabController = TabController(length: 2, vsync: this);
    _analysis = widget.analysis;
    _candidates = _synthesizeCandidatesFromAnalysis(_analysis);
    WidgetsBinding.instance.addPostFrameCallback((_) => _loadRosterFromServer());
  }

  @override
  void dispose() {
    _jobSub?.cancel();
    _tabController.dispose();
    super.dispose();
  }

  List<CandidatePlayer> _synthesizeCandidatesFromAnalysis(AnalysisResult res) {
    final counts = <String, int>{};
    for (final f in res.frames) {
      for (final p in f.players) {
        counts[p.id] = (counts[p.id] ?? 0) + 1;
      }
    }
    final hz = res.meta.telemetryHz > 0 ? res.meta.telemetryHz : 15.0;
    return [
      for (int i = 0; i < res.players.length; i++)
        CandidatePlayer(
          id: res.players[i].id,
          name: res.players[i].name,
          color: res.players[i].color,
          avatarPath: res.players[i].avatarPath,
          frameCount: counts[res.players[i].id] ?? 0,
          durationSec: (counts[res.players[i].id] ?? 0) / hz,
          included: true,
          mergeInto: null,
          order: i,
        ),
    ];
  }

  Future<void> _loadRosterFromServer() async {
    final api = context.read<ApiClient>();
    if (!api.isConnected || widget.project.isOfflineDemo) return;
    setState(() => _isBusy = true);
    try {
      final resp = await api.fetchRoster(widget.project.projectId);
      if (!mounted) return;
      if (resp.candidates.isNotEmpty) {
        final sorted = [...resp.candidates]
          ..sort((a, b) => a.order.compareTo(b.order));
        setState(() {
          _candidates = sorted;
          _hasScanCheckpoint = resp.hasScanCheckpoint;
        });
      }
    } catch (_) {
      // Keep synthesized candidates fallback cleanly
    } finally {
      if (mounted) setState(() => _isBusy = false);
    }
  }

  void _normalizeOrder() {
    for (int i = 0; i < _candidates.length; i++) {
      _candidates[i] = _candidates[i].copyWith(order: i);
    }
  }

  void _moveCandidate(int index, int delta) {
    final target = index + delta;
    if (target < 0 || target >= _candidates.length) return;
    setState(() {
      final item = _candidates.removeAt(index);
      _candidates.insert(target, item);
      _normalizeOrder();
    });
  }

  Future<void> _openAvatarLightbox(int initialIndex) async {
    if (_candidates.isEmpty) return;
    final api = context.read<ApiClient>();
    int curIdx = initialIndex.clamp(0, _candidates.length - 1);

    await showDialog<void>(
      context: context,
      barrierColor: Colors.black.withOpacity(0.82),
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setDialogState) {
          final cand = _candidates[curIdx];
          final color = BroadcastColors.parseHex(cand.color);
          final url = api.resolveMediaUrl(cand.avatarUrl);
          final trackInfo = cand.trackIds.isNotEmpty
              ? ' · 轨迹 #${cand.trackIds.join(', #')}'
              : '';

          return Dialog(
            backgroundColor: BroadcastColors.surfacePanel,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(10),
              side: const BorderSide(color: BroadcastColors.borderBright),
            ),
            insetPadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 24),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 460),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 12, 8, 10),
                    child: Row(
                      children: [
                        Container(
                          width: 10,
                          height: 10,
                          decoration: BoxDecoration(
                            color: color,
                            shape: BoxShape.circle,
                          ),
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            '${cand.name} (${cand.id})',
                            style: const TextStyle(
                              fontSize: 15,
                              fontWeight: FontWeight.w800,
                              color: BroadcastColors.textPrimary,
                            ),
                            overflow: TextOverflow.ellipsis,
                          ),
                        ),
                        TextButton(
                          onPressed: () => Navigator.pop(ctx),
                          child: const Text(
                            '关闭',
                            style: TextStyle(color: BroadcastColors.textSecondary),
                          ),
                        ),
                      ],
                    ),
                  ),
                  const Divider(height: 1),
                  Container(
                    color: BroadcastColors.bgBase,
                    height: 320,
                    padding: const EdgeInsets.all(10),
                    child: InteractiveViewer(
                      minScale: 1.0,
                      maxScale: 4.0,
                      child: SizedBox.expand(
                        child: url.isNotEmpty && api.isConnected
                            ? Image.network(
                                url,
                                width: double.infinity,
                                height: double.infinity,
                                fit: BoxFit.contain,
                                errorBuilder: (_, __, ___) =>
                                    _avatarFallback(cand, color),
                              )
                            : _avatarFallback(cand, color),
                      ),
                    ),
                  ),
                  const Divider(height: 1),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 10, 16, 4),
                    child: Text(
                      '${cand.frameCount} 帧 · ${cand.durationSec.toStringAsFixed(1)}s$trackInfo · ${cand.included ? '上场球员' : '已剔除路人'}',
                      style: const TextStyle(
                        fontSize: 13,
                        color: BroadcastColors.textSecondary,
                        fontFeatures: [FontFeature.tabularFigures()],
                      ),
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(12, 6, 12, 12),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        OutlinedButton(
                          onPressed: curIdx > 0
                              ? () => setDialogState(() => curIdx -= 1)
                              : null,
                          child: const Text('← 上一位'),
                        ),
                        Text(
                          '${curIdx + 1} / ${_candidates.length}',
                          style: const TextStyle(
                            fontSize: 13,
                            color: BroadcastColors.textSecondary,
                            fontFeatures: [FontFeature.tabularFigures()],
                          ),
                        ),
                        OutlinedButton(
                          onPressed: curIdx < _candidates.length - 1
                              ? () => setDialogState(() => curIdx += 1)
                              : null,
                          child: const Text('下一位 →'),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Future<void> _editNameDialog(int index) async {
    final cand = _candidates[index];
    final controller = TextEditingController(text: cand.name);
    final newName = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: BroadcastColors.surfacePanel,
        title: Text('修改球员名称 (${cand.id})'),
        content: TextField(
          controller: controller,
          autofocus: true,
          decoration: const InputDecoration(labelText: '昵称或球衣号'),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('取消'),
          ),
          ElevatedButton(
            onPressed: () => Navigator.pop(ctx, controller.text.trim()),
            child: const Text('确定'),
          ),
        ],
      ),
    );
    if (newName == null || newName.isEmpty) return;
    setState(() {
      _candidates[index] = cand.copyWith(name: newName);
    });
  }

  Future<void> _pickColorDialog(int index) async {
    final cand = _candidates[index];
    final chosen = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: BroadcastColors.surfacePanel,
        title: Text('选择标注颜色 (${cand.name})'),
        content: Wrap(
          spacing: 12,
          runSpacing: 12,
          children: _paletteHex.map((hex) {
            final c = BroadcastColors.parseHex(hex);
            final selected = hex.toUpperCase() == cand.color.toUpperCase();
            return InkWell(
              onTap: () => Navigator.pop(ctx, hex),
              borderRadius: BorderRadius.circular(18),
              child: Container(
                width: 34,
                height: 34,
                decoration: BoxDecoration(
                  color: c,
                  shape: BoxShape.circle,
                  border: Border.all(
                    color: selected ? Colors.white : Colors.transparent,
                    width: 2.5,
                  ),
                ),
              ),
            );
          }).toList(),
        ),
      ),
    );
    if (chosen == null) return;
    setState(() {
      _candidates[index] = cand.copyWith(color: chosen);
    });
  }

  Future<void> _runFullFrameScan() async {
    final api = context.read<ApiClient>();
    if (!api.isConnected || widget.project.isOfflineDemo) {
      setState(() {
        _statusIsError = false;
        _statusMessage = '离线演示模式已载入全部候选球员，可直接调整名单并点击确认处理。';
      });
      return;
    }

    setState(() {
      _isBusy = true;
      _statusMessage = '正在提交全帧 GPU 扫描任务...';
      _statusIsError = false;
    });

    try {
      final jobId = await api.startScan(
        widget.project.projectId,
        scoringRule: _analysis.meta.scoringRule,
      );
      _jobSub?.cancel();
      _jobSub = api.pollJob(jobId).listen(
        (status) async {
          if (!mounted) return;
          setState(() => _activeJob = status);
          if (status.isCompleted) {
            await _loadRosterFromServer();
            if (!mounted) return;
            setState(() {
              _isBusy = false;
              _activeJob = null;
              _hasScanCheckpoint = true;
              _statusIsError = false;
              _statusMessage = '全帧扫描完成，请确认上场球员与排序后点击「确认球员并开始处理」。';
            });
          } else if (status.isFailed) {
            setState(() {
              _isBusy = false;
              _activeJob = null;
              _statusIsError = true;
              _statusMessage = status.error ?? '全帧扫描失败';
            });
          }
        },
        onError: (Object err) {
          if (!mounted) return;
          setState(() {
            _isBusy = false;
            _activeJob = null;
            _statusIsError = true;
            _statusMessage = '扫描轮询失败: $err';
          });
        },
      );
    } catch (e) {
      setState(() {
        _isBusy = false;
        _statusIsError = true;
        _statusMessage = '启动全帧扫描失败: $e';
      });
    }
  }

  /// Apply confirmation locally for offline demo mode so user gets full E2E feedback.
  AnalysisResult _applyCandidatesLocally(
    AnalysisResult base,
    List<CandidatePlayer> cands,
  ) {
    final byId = {for (final c in cands) c.id: c};
    String? resolveTarget(String id) {
      var cur = id;
      final visited = <String>{};
      while (true) {
        if (!visited.add(cur)) return null;
        final c = byId[cur];
        if (c == null || !c.included) return null;
        final next = c.mergeInto;
        if (next == null || next.isEmpty || next == cur) return cur;
        cur = next;
      }
    }

    final mapping = <String, String>{};
    for (final c in cands) {
      final tgt = resolveTarget(c.id);
      if (tgt != null) mapping[c.id] = tgt;
    }

    final kept = cands
        .where((c) => c.included && (c.mergeInto == null || c.mergeInto!.isEmpty))
        .toList()
      ..sort((a, b) => a.order.compareTo(b.order));

    final newPlayers = kept
        .map((c) => PlayerInfo(
              id: c.id,
              name: c.name,
              color: c.color,
              avatarPath: c.avatarPath,
            ))
        .toList();
    final keptIds = {for (final p in newPlayers) p.id};

    final newGames = base.games.map((g) {
      final seen = <String>{};
      final roster = <String>[];
      for (final pid in g.roster) {
        final tgt = mapping[pid];
        if (tgt != null && keptIds.contains(tgt) && seen.add(tgt)) {
          roster.add(tgt);
        }
      }
      return GameSegment(
        gameId: g.gameId,
        index: g.index,
        startSec: g.startSec,
        endSec: g.endSec,
        roster: roster,
      );
    }).toList();

    final newEvents = <GameEvent>[];
    for (final ev in base.events) {
      final tgt = mapping[ev.playerId];
      if (tgt != null && keptIds.contains(tgt)) {
        newEvents.add(ev.copyWith(playerId: tgt));
      }
    }

    final newFrames = base.frames.map((f) {
      final seen = <String>{};
      final fPlayers = <FramePlayerState>[];
      for (final fp in f.players) {
        final tgt = mapping[fp.id];
        if (tgt != null && keptIds.contains(tgt) && seen.add(tgt)) {
          fPlayers.add(FramePlayerState(
            id: tgt,
            x: fp.x,
            y: fp.y,
            bbox: fp.bbox,
          ));
        }
      }
      final b = f.ball;
      final newBall = b == null
          ? null
          : FrameBallState(
              x: b.x,
              y: b.y,
              h: b.h,
              state: b.state,
              owner: b.owner == null ? null : mapping[b.owner!],
              bbox: b.bbox,
            );
      return TelemetryFrame(
        t: f.t,
        gameId: f.gameId,
        ball: newBall,
        players: fPlayers,
      );
    }).toList();

    return AnalysisResult(
      version: base.version,
      meta: base.meta,
      calibration: base.calibration,
      players: newPlayers,
      games: newGames,
      events: newEvents,
      frames: newFrames,
      gameStats: base.gameStats,
      totalStats: base.totalStats,
    );
  }

  Future<void> _confirmAndProcessRoster() async {
    _normalizeOrder();
    final keptCount = _candidates
        .where((c) => c.included && (c.mergeInto == null || c.mergeInto!.isEmpty))
        .length;
    if (keptCount == 0) {
      setState(() {
        _statusIsError = true;
        _statusMessage = '请至少保留 1 名上场球员后再开始处理。';
      });
      return;
    }

    final api = context.read<ApiClient>();
    if (!api.isConnected || widget.project.isOfflineDemo) {
      final updated = _applyCandidatesLocally(_analysis, _candidates);
      if (!mounted) return;
      Navigator.pop(context, updated);
      return;
    }

    setState(() {
      _isBusy = true;
      _statusIsError = false;
      _statusMessage = '正在提交球员排布并生成场次与统计...';
    });

    try {
      final res = await api.processRoster(
        widget.project.projectId,
        candidates: _candidates,
        scoringRule: _analysis.meta.scoringRule,
      );
      if (res.status == 'done' || res.status == 'completed' || res.jobId.isEmpty) {
        final updated = await api.fetchTelemetry(widget.project.projectId);
        if (!mounted) return;
        Navigator.pop(context, updated);
        return;
      }

      _jobSub?.cancel();
      _jobSub = api.pollJob(res.jobId).listen(
        (status) async {
          if (!mounted) return;
          setState(() => _activeJob = status);
          if (status.isCompleted) {
            final updated = await api.fetchTelemetry(widget.project.projectId);
            if (!mounted) return;
            Navigator.pop(context, updated);
          } else if (status.isFailed) {
            setState(() {
              _isBusy = false;
              _activeJob = null;
              _statusIsError = true;
              _statusMessage = status.error ?? '二阶段处理失败';
            });
          }
        },
        onError: (Object err) {
          if (!mounted) return;
          setState(() {
            _isBusy = false;
            _activeJob = null;
            _statusIsError = true;
            _statusMessage = '处理任务轮询异常: $err';
          });
        },
      );
    } catch (e) {
      setState(() {
        _isBusy = false;
        _statusIsError = true;
        _statusMessage = '提交失败: $e';
      });
    }
  }

  Future<void> _updateEvent(
    GameEvent ev, {
    String? playerId,
    int? points,
    bool? deleted,
  }) async {
    final api = context.read<ApiClient>();
    setState(() => _isBusy = true);
    try {
      if (api.isConnected && !widget.project.isOfflineDemo) {
        final updated = await api.patchEvent(
          widget.project.projectId,
          ev.id,
          playerId: playerId,
          points: points,
          deleted: deleted,
        );
        if (updated != null) {
          setState(() => _analysis = updated);
        }
      } else {
        final nextEvents = deleted == true
            ? _analysis.events.where((e) => e.id != ev.id).toList()
            : _analysis.events
                .map((e) => e.id == ev.id
                    ? e.copyWith(
                        playerId: playerId ?? e.playerId,
                        points: points ?? e.points,
                      )
                    : e)
                .toList();
        setState(() {
          _analysis = AnalysisResult(
            version: _analysis.version,
            meta: _analysis.meta,
            calibration: _analysis.calibration,
            players: _analysis.players,
            games: _analysis.games,
            events: nextEvents,
            frames: _analysis.frames,
            gameStats: _analysis.gameStats,
            totalStats: _analysis.totalStats,
          );
        });
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('更新事件失败: $e')));
      }
    } finally {
      if (mounted) setState(() => _isBusy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop) {
          Navigator.pop(context, _analysis);
        }
      },
      child: Scaffold(
        appBar: AppBar(
          leading: IconButton(
            icon: const Icon(Icons.arrow_back_rounded),
            onPressed: () => Navigator.pop(context, _analysis),
          ),
          title: const Text('球员确认与排布'),
          bottom: TabBar(
            controller: _tabController,
            indicatorColor: BroadcastColors.accentOrange,
            labelColor: BroadcastColors.textPrimary,
            unselectedLabelColor: BroadcastColors.textSecondary,
            dividerColor: BroadcastColors.borderSubtle,
            tabs: [
              Tab(text: '球员确认 (${_candidates.length})'),
              Tab(text: '事件复核 (${_analysis.events.length})'),
            ],
          ),
        ),
        body: Stack(
          children: [
            TabBarView(
              controller: _tabController,
              children: [
                _buildRosterConfirmTab(),
                _buildEventsTab(),
              ],
            ),
            if (_isBusy && _activeJob == null)
              const Positioned(
                top: 0,
                left: 0,
                right: 0,
                child: LinearProgressIndicator(
                  minHeight: 2,
                  color: BroadcastColors.accentOrange,
                ),
              ),
          ],
        ),
      ),
    );
  }

  /// Build ordered display items (with optional color-group headers) while preserving real `_candidates` indices.
  List<({String? headerGroup, String? headerHex, int? headerCount, int? candIndex})>
      _buildDisplayEntries() {
    final indices = List<int>.generate(_candidates.length, (i) => i);
    if (_sortMode == _RosterSortMode.duration) {
      indices.sort((a, b) =>
          _candidates[b].frameCount.compareTo(_candidates[a].frameCount));
      return [
        for (final i in indices)
          (headerGroup: null, headerHex: null, headerCount: null, candIndex: i),
      ];
    }
    if (_sortMode == _RosterSortMode.customOrder) {
      return [
        for (final i in indices)
          (headerGroup: null, headerHex: null, headerCount: null, candIndex: i),
      ];
    }

    // Group by jersey color_group sorted by color_sort_key
    indices.sort((a, b) {
      final byColor = _candidates[a]
          .effectiveColorSortKey
          .compareTo(_candidates[b].effectiveColorSortKey);
      if (byColor != 0) return byColor;
      return _candidates[b].frameCount.compareTo(_candidates[a].frameCount);
    });

    final groupCounts = <String, int>{};
    for (final i in indices) {
      final grp = _candidates[i].effectiveColorGroup;
      groupCounts[grp] = (groupCounts[grp] ?? 0) + 1;
    }

    final entries = <({
      String? headerGroup,
      String? headerHex,
      int? headerCount,
      int? candIndex,
    })>[];
    String? lastGroup;
    for (final i in indices) {
      final grp = _candidates[i].effectiveColorGroup;
      if (grp != lastGroup) {
        lastGroup = grp;
        entries.add((
          headerGroup: grp,
          headerHex: _candidates[i].effectiveJerseyHex,
          headerCount: groupCounts[grp] ?? 1,
          candIndex: null,
        ));
      }
      entries.add(
        (headerGroup: null, headerHex: null, headerCount: null, candIndex: i),
      );
    }
    return entries;
  }

  Widget _buildRosterConfirmTab() {
    final api = context.watch<ApiClient>();
    final mergeTargets = _candidates
        .where((c) => c.included && (c.mergeInto == null || c.mergeInto!.isEmpty))
        .toList();
    final entries = _buildDisplayEntries();

    return Column(
      children: [
        // Two-stage sequential workflow header + color-similarity sort toggle
        Container(
          width: double.infinity,
          decoration: const BoxDecoration(
            color: BroadcastColors.surfacePanel,
            border: Border(
              bottom: BorderSide(color: BroadcastColors.borderSubtle),
            ),
          ),
          padding: const EdgeInsets.fromLTRB(16, 12, 16, 12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const Text(
                '1. 扫描全部视频帧  →  2. 确认与排布球员  →  3. 生成统计与成片',
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w700,
                  color: BroadcastColors.textPrimary,
                ),
              ),
              const SizedBox(height: 8),
              SegmentedButton<_RosterSortMode>(
                segments: const [
                  ButtonSegment(
                    value: _RosterSortMode.colorGroup,
                    label: Text('按衣色归类', style: TextStyle(fontSize: 12)),
                  ),
                  ButtonSegment(
                    value: _RosterSortMode.duration,
                    label: Text('按出场时长', style: TextStyle(fontSize: 12)),
                  ),
                  ButtonSegment(
                    value: _RosterSortMode.customOrder,
                    label: Text('自定义排布', style: TextStyle(fontSize: 12)),
                  ),
                ],
                selected: {_sortMode},
                onSelectionChanged: (s) => setState(() => _sortMode = s.first),
              ),
              const SizedBox(height: 8),
              Row(
                children: [
                  OutlinedButton(
                    onPressed: _isBusy ? null : _runFullFrameScan,
                    child: Text(_hasScanCheckpoint ? '重新全帧扫描' : '全帧扫描'),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      _hasScanCheckpoint
                          ? '已缓存全帧检测结果，确认后将直接处理无需重扫'
                          : '同色系球衣已自动归类相邻，点击头像可放大查看',
                      style: const TextStyle(
                        fontSize: 13,
                        color: BroadcastColors.textSecondary,
                      ),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                ],
              ),
              if (_activeJob != null) ...[
                const SizedBox(height: 10),
                LinearProgressIndicator(
                  value: _activeJob!.progress,
                  color: BroadcastColors.accentOrange,
                  backgroundColor: BroadcastColors.surfaceCard,
                ),
                const SizedBox(height: 4),
                Text(
                  '${_activeJob!.message} (${(_activeJob!.progress * 100).round()}%)',
                  style: const TextStyle(
                    fontSize: 13,
                    color: BroadcastColors.textSecondary,
                    fontFeatures: [FontFeature.tabularFigures()],
                  ),
                ),
              ],
              if (_statusMessage != null) ...[
                const SizedBox(height: 8),
                Container(
                  width: double.infinity,
                  decoration: BoxDecoration(
                    color: BroadcastColors.bgBase,
                    border: Border(
                      left: BorderSide(
                        color: _statusIsError
                            ? BroadcastColors.accentCoral
                            : BroadcastColors.accentEmerald,
                        width: 3,
                      ),
                    ),
                  ),
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
                  child: Text(
                    _statusMessage!,
                    style: const TextStyle(
                      fontSize: 13,
                      color: BroadcastColors.textPrimary,
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),

        // Candidate roster list (supports color-group headers)
        Expanded(
          child: ListView.separated(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            itemCount: entries.length,
            separatorBuilder: (_, __) => const Divider(height: 1),
            itemBuilder: (context, eIdx) {
              final entry = entries[eIdx];
              if (entry.headerGroup != null) {
                final swatch = BroadcastColors.parseHex(
                  entry.headerHex ?? '#9AA1AE',
                );
                return Container(
                  color: BroadcastColors.surfacePanel,
                  padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 8),
                  child: Row(
                    children: [
                      Container(
                        width: 10,
                        height: 10,
                        decoration: BoxDecoration(
                          color: swatch,
                          shape: BoxShape.circle,
                          border: Border.all(
                            color: BroadcastColors.borderBright,
                            width: 1,
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        '${entry.headerGroup} · ${entry.headerCount} 人',
                        style: const TextStyle(
                          fontSize: 13,
                          fontWeight: FontWeight.w700,
                          color: BroadcastColors.textPrimary,
                        ),
                      ),
                    ],
                  ),
                );
              }

              final idx = entry.candIndex!;
              final cand = _candidates[idx];
              final color = BroadcastColors.parseHex(cand.color);
              final avatarUrl = api.resolveMediaUrl(cand.avatarUrl);
              final candGroup = cand.effectiveColorGroup;

              // 3-tier overlap-aware merge target sorting:
              // 0: [推荐合并 · 同色系] (same colorGroup & overlap < 1.5s)
              // 1: [可合并] (different colorGroup & overlap < 1.5s)
              // 2: [慎合 · 同时在场 Xs] (overlap >= 1.5s)
              int tierOf(CandidatePlayer t) {
                final ov = cand.overlapWith(t);
                if (ov >= 1.5) return 2;
                return t.effectiveColorGroup == candGroup ? 0 : 1;
              }

              final validTargets = mergeTargets
                  .where((t) => t.id != cand.id)
                  .toList()
                ..sort((a, b) {
                  final ta = tierOf(a);
                  final tb = tierOf(b);
                  if (ta != tb) return ta.compareTo(tb);
                  if (ta == 2) {
                    final byOv =
                        cand.overlapWith(a).compareTo(cand.overlapWith(b));
                    if (byOv != 0) return byOv;
                  }
                  return a.order.compareTo(b.order);
                });
              final currentMerge = validTargets.any((t) => t.id == cand.mergeInto)
                  ? cand.mergeInto
                  : null;
              final chosenTarget = currentMerge == null
                  ? null
                  : _candidates.where((t) => t.id == currentMerge).firstOrNull;
              final chosenOverlap =
                  chosenTarget == null ? 0.0 : cand.overlapWith(chosenTarget);

              return Opacity(
                opacity: cand.included ? 1.0 : 0.5,
                child: Padding(
                  padding: const EdgeInsets.symmetric(vertical: 12),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          // Tappable avatar thumbnail -> pinch-to-zoom lightbox dialog
                          GestureDetector(
                            onTap: () => _openAvatarLightbox(idx),
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(6),
                              child: SizedBox(
                                width: 48,
                                height: 48,
                                child: avatarUrl.isNotEmpty && api.isConnected
                                    ? Image.network(
                                        avatarUrl,
                                        fit: BoxFit.cover,
                                        errorBuilder: (_, __, ___) =>
                                            _avatarFallback(cand, color),
                                      )
                                    : _avatarFallback(cand, color),
                              ),
                            ),
                          ),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(
                                  children: [
                                    InkWell(
                                      onTap: () => _pickColorDialog(idx),
                                      child: Container(
                                        width: 12,
                                        height: 12,
                                        decoration: BoxDecoration(
                                          color: color,
                                          shape: BoxShape.circle,
                                        ),
                                      ),
                                    ),
                                    const SizedBox(width: 7),
                                    Flexible(
                                      child: InkWell(
                                        onTap: () => _editNameDialog(idx),
                                        child: Text(
                                          '${cand.name} (${cand.id})',
                                          style: const TextStyle(
                                            fontSize: 14,
                                            fontWeight: FontWeight.w700,
                                            color: BroadcastColors.textPrimary,
                                          ),
                                          overflow: TextOverflow.ellipsis,
                                        ),
                                      ),
                                    ),
                                    const SizedBox(width: 4),
                                    InkWell(
                                      onTap: () => _editNameDialog(idx),
                                      child: const Icon(
                                        Icons.edit_outlined,
                                        size: 15,
                                        color: BroadcastColors.textSecondary,
                                      ),
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 3),
                                Text(
                                  '${cand.frameCount} 帧 · ${cand.durationSec.toStringAsFixed(1)}s · $candGroup · ${cand.included ? '上场球员' : '剔除路人'}',
                                  style: const TextStyle(
                                    fontSize: 13,
                                    color: BroadcastColors.textSecondary,
                                    fontFeatures: [FontFeature.tabularFigures()],
                                  ),
                                ),
                              ],
                            ),
                          ),
                          Switch(
                            value: cand.included,
                            activeColor: BroadcastColors.accentOrange,
                            onChanged: (v) {
                              setState(() {
                                _candidates[idx] = cand.copyWith(
                                  included: v,
                                  clearMergeInto: !v,
                                );
                              });
                            },
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      Row(
                        children: [
                          const Text(
                            '合并到: ',
                            style: TextStyle(
                              fontSize: 13,
                              color: BroadcastColors.textSecondary,
                            ),
                          ),
                          Expanded(
                            child: DropdownButton<String?>(
                              value: currentMerge,
                              isExpanded: true,
                              dropdownColor: BroadcastColors.surfacePanel,
                              underline: const SizedBox.shrink(),
                              items: [
                                const DropdownMenuItem<String?>(
                                  value: null,
                                  child: Text(
                                    '独立保留',
                                    style: TextStyle(fontSize: 13),
                                  ),
                                ),
                                ...validTargets.map(
                                  (t) {
                                    final tier = tierOf(t);
                                    final ov = cand.overlapWith(t);
                                    final label = tier == 0
                                        ? '[推荐合并 · 同色系] 合并到 ${t.name} (${t.id})'
                                        : (tier == 1
                                            ? '[可合并] 合并到 ${t.name} (${t.id})'
                                            : '[慎合 · 同时在场 ${ov.toStringAsFixed(1)}s] 合并到 ${t.name} (${t.id})');
                                    final txtColor = tier == 0
                                        ? BroadcastColors.accentGold
                                        : (tier == 2
                                            ? BroadcastColors.accentCoral
                                            : BroadcastColors.textPrimary);
                                    return DropdownMenuItem<String?>(
                                      value: t.id,
                                      child: Text(
                                        label,
                                        style: TextStyle(
                                          fontSize: 13,
                                          color: txtColor,
                                        ),
                                        overflow: TextOverflow.ellipsis,
                                      ),
                                    );
                                  },
                                ),
                              ],
                              onChanged: cand.included
                                  ? (val) {
                                      setState(() {
                                        _candidates[idx] = val == null
                                            ? cand.copyWith(clearMergeInto: true)
                                            : cand.copyWith(mergeInto: val);
                                      });
                                    }
                                  : null,
                            ),
                          ),
                          IconButton(
                            tooltip: '上移',
                            onPressed: idx > 0 ? () => _moveCandidate(idx, -1) : null,
                            icon: const Icon(Icons.arrow_upward_rounded, size: 18),
                          ),
                          IconButton(
                            tooltip: '下移',
                            onPressed: idx < _candidates.length - 1
                                ? () => _moveCandidate(idx, 1)
                                : null,
                            icon: const Icon(Icons.arrow_downward_rounded, size: 18),
                          ),
                        ],
                      ),
                      if (cand.included && chosenOverlap >= 1.5)
                        Container(
                          margin: const EdgeInsets.only(top: 6),
                          width: double.infinity,
                          decoration: BoxDecoration(
                            color: BroadcastColors.accentCoral.withOpacity(0.12),
                            border: const Border(
                              left: BorderSide(
                                color: BroadcastColors.accentCoral,
                                width: 3,
                              ),
                            ),
                          ),
                          padding: const EdgeInsets.symmetric(
                            horizontal: 10,
                            vertical: 6,
                          ),
                          child: Text(
                            '⚠️ 该两人同时在场 ${chosenOverlap.toStringAsFixed(1)}s，合并可能导致 2D 追踪漂移',
                            style: const TextStyle(
                              fontSize: 12.5,
                              color: BroadcastColors.textPrimary,
                              fontFeatures: [FontFeature.tabularFigures()],
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
              );
            },
          ),
        ),

        // Bottom primary CTA
        Container(
          width: double.infinity,
          decoration: const BoxDecoration(
            color: BroadcastColors.surfacePanel,
            border: Border(
              top: BorderSide(color: BroadcastColors.borderSubtle),
            ),
          ),
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 14),
          child: ElevatedButton(
            onPressed: _isBusy ? null : _confirmAndProcessRoster,
            style: ElevatedButton.styleFrom(
              padding: const EdgeInsets.symmetric(vertical: 13),
            ),
            child: const Text('确认球员并开始处理'),
          ),
        ),
      ],
    );
  }

  Widget _avatarFallback(CandidatePlayer cand, Color color) {
    return Container(
      color: color.withOpacity(0.22),
      alignment: Alignment.center,
      child: Text(
        cand.id.toUpperCase(),
        style: TextStyle(
          fontSize: 12,
          fontWeight: FontWeight.w800,
          color: color,
        ),
      ),
    );
  }

  Widget _buildEventsTab() {
    final filtered = _analysis.events.where((e) {
      if (_onlyLowConfidence) {
        return e.confidence < 0.92 ||
            e.type.toUpperCase() == 'ASSIST' ||
            e.type.toUpperCase() == 'REBOUND';
      }
      return true;
    }).toList();

    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 8),
          child: Row(
            children: [
              Switch(
                value: _onlyLowConfidence,
                activeColor: BroadcastColors.accentOrange,
                onChanged: (v) => setState(() => _onlyLowConfidence = v),
              ),
              const SizedBox(width: 6),
              const Expanded(
                child: Text(
                  '仅显示助攻、篮板及低置信度事件',
                  style: TextStyle(
                    fontSize: 13,
                    color: BroadcastColors.textPrimary,
                  ),
                ),
              ),
              Text(
                '${filtered.length} 条',
                style: const TextStyle(
                  fontSize: 13,
                  color: BroadcastColors.textSecondary,
                  fontFeatures: [FontFeature.tabularFigures()],
                ),
              ),
            ],
          ),
        ),
        const Divider(height: 1),
        Expanded(
          child: ListView.separated(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            itemCount: filtered.length,
            separatorBuilder: (_, __) => const Divider(height: 1),
            itemBuilder: (context, idx) {
              final ev = filtered[idx];
              final isScore = ev.type.toUpperCase() == 'SCORE';
              final confPct = (ev.confidence * 100).round();
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Text(
                          '${ev.type}  ${BroadcastColors.formatMmSs(ev.t)}',
                          style: const TextStyle(
                            fontSize: 13,
                            fontWeight: FontWeight.w800,
                            color: BroadcastColors.accentGold,
                            fontFeatures: [FontFeature.tabularFigures()],
                          ),
                        ),
                        const SizedBox(width: 10),
                        Text(
                          '置信度 $confPct%',
                          style: const TextStyle(
                            fontSize: 13,
                            color: BroadcastColors.textSecondary,
                            fontFeatures: [FontFeature.tabularFigures()],
                          ),
                        ),
                        const Spacer(),
                        TextButton(
                          onPressed: () => _updateEvent(ev, deleted: true),
                          child: const Text(
                            '删除',
                            style: TextStyle(
                              fontSize: 13,
                              color: BroadcastColors.accentCoral,
                            ),
                          ),
                        ),
                      ],
                    ),
                    if (ev.description.isNotEmpty)
                      Padding(
                        padding: const EdgeInsets.only(bottom: 6),
                        child: Text(
                          ev.description,
                          style: const TextStyle(
                            fontSize: 13,
                            color: BroadcastColors.textSecondary,
                          ),
                        ),
                      ),
                    Row(
                      children: [
                        const Text(
                          '归属球员: ',
                          style: TextStyle(
                            fontSize: 13,
                            color: BroadcastColors.textSecondary,
                          ),
                        ),
                        DropdownButton<String>(
                          value: _analysis.players
                                  .any((p) => p.id == ev.playerId)
                              ? ev.playerId
                              : null,
                          dropdownColor: BroadcastColors.surfacePanel,
                          underline: const SizedBox.shrink(),
                          items: _analysis.players
                              .map((p) => DropdownMenuItem(
                                    value: p.id,
                                    child: Text(
                                      '${p.name} (${p.id})',
                                      style: const TextStyle(fontSize: 13),
                                    ),
                                  ))
                              .toList(),
                          onChanged: (pid) {
                            if (pid != null && pid != ev.playerId) {
                              _updateEvent(ev, playerId: pid);
                            }
                          },
                        ),
                        if (isScore) ...[
                          const Spacer(),
                          SegmentedButton<int>(
                            segments: const [
                              ButtonSegment(value: 1, label: Text('+1')),
                              ButtonSegment(value: 2, label: Text('+2')),
                              ButtonSegment(value: 3, label: Text('+3')),
                            ],
                            selected: {ev.points.clamp(1, 3)},
                            onSelectionChanged: (s) =>
                                _updateEvent(ev, points: s.first),
                          ),
                        ],
                      ],
                    ),
                  ],
                ),
              );
            },
          ),
        ),
      ],
    );
  }
}
