import 'package:flutter/material.dart';

import '../models/telemetry.dart';
import '../theme/broadcast_theme.dart';

/// Calm Bottom-Right Live Telemetry Panel aligned with `renderer_9x16.py`:
/// - Connected segmented toggle (`本场 | 累计`)
/// - Global mode: opens directly into ONE clean scannable live stats table (no duplicate Leader Card!)
/// - Focus mode: compact 1-row focus summary strip right above the table
/// - Preserves user's confirmed player order (`analysis.players` order) as tie-breaker
/// - Quiet 2-line `最新记录` footer at the very bottom
class StatsPanel extends StatelessWidget {
  const StatsPanel({
    super.key,
    required this.analysis,
    required this.currentTime,
    required this.selectedGameScope,
    required this.selectedPlayerId,
    required this.onGameScopeChanged,
    required this.onSelectPlayer,
    required this.onEventTap,
  });

  final AnalysisResult analysis;
  final double currentTime;
  final String selectedGameScope; // 'game_1', 'game_2', ..., or 'all'
  final String? selectedPlayerId;
  final ValueChanged<String> onGameScopeChanged;
  final ValueChanged<String?> onSelectPlayer;
  final ValueChanged<GameEvent> onEventTap;

  @override
  Widget build(BuildContext context) {
    final activeGame = analysis.gameAt(currentTime);
    final activeGameId = activeGame?.gameId ?? 'game_1';
    final isAllScope = selectedGameScope == 'all';
    final effectiveScope =
        selectedGameScope.isEmpty ? activeGameId : selectedGameScope;

    final scopeStats = analysis.computeLiveStatsAt(currentTime, effectiveScope);
    final currentGameStats = analysis.computeLiveStatsAt(currentTime, activeGameId);
    final totalStats = analysis.computeLiveStatsAt(currentTime, 'all');

    final currentFrame = analysis.interpolateFrame(currentTime);
    final onCourtIds = {
      for (final p in currentFrame?.players ?? const <FramePlayerState>[]) p.id,
    };

    // Preserve user's confirmed player order as tie-breaker!
    final orderIndex = <String, int>{
      for (int i = 0; i < analysis.players.length; i++) analysis.players[i].id: i,
    };

    final sortedStats = scopeStats.values.toList()
      ..sort((a, b) {
        final byPts = b.points.compareTo(a.points);
        if (byPts != 0) return byPts;
        final byReb = b.rebounds.compareTo(a.rebounds);
        if (byReb != 0) return byReb;
        final byAst = b.assists.compareTo(a.assists);
        if (byAst != 0) return byAst;
        return (orderIndex[a.playerId] ?? 999)
            .compareTo(orderIndex[b.playerId] ?? 999);
      });

    final recentEvents = analysis.events
        .where((e) =>
            e.t <= currentTime + 0.05 &&
            (effectiveScope == 'all' || e.gameId == effectiveScope))
        .toList()
      ..sort((a, b) => b.t.compareTo(a.t));
    final latestTwo = recentEvents.take(2).toList();

    return Container(
      decoration: const BoxDecoration(
        color: BroadcastColors.surfacePanel,
        border: Border(
          left: BorderSide(color: BroadcastColors.borderSubtle, width: 1),
        ),
      ),
      padding: const EdgeInsets.fromLTRB(10, 8, 10, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              const Expanded(
                child: Text(
                  '实时技术统计',
                  style: TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                    color: BroadcastColors.textPrimary,
                  ),
                ),
              ),
              _buildConnectedScopeToggle(activeGameId, isAllScope),
            ],
          ),

          // Compact 1-row focus summary strip ONLY in Focus mode (no duplicate Leader Card in Global mode!)
          if (selectedPlayerId != null) ...[
            const SizedBox(height: 6),
            _buildCompactFocusStrip(
              playerId: selectedPlayerId!,
              currentGameStats: currentGameStats,
              totalStats: totalStats,
            ),
          ],

          const SizedBox(height: 6),
          const Divider(height: 1),

          // Clean table column headers
          const Padding(
            padding: EdgeInsets.symmetric(vertical: 5, horizontal: 4),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    '球员',
                    style: TextStyle(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: BroadcastColors.textSecondary,
                    ),
                  ),
                ),
                SizedBox(
                  width: 26,
                  child: Text(
                    '分',
                    textAlign: TextAlign.right,
                    style: TextStyle(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: BroadcastColors.textSecondary,
                    ),
                  ),
                ),
                SizedBox(
                  width: 26,
                  child: Text(
                    '板',
                    textAlign: TextAlign.right,
                    style: TextStyle(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: BroadcastColors.textSecondary,
                    ),
                  ),
                ),
                SizedBox(
                  width: 26,
                  child: Text(
                    '助',
                    textAlign: TextAlign.right,
                    style: TextStyle(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: BroadcastColors.textSecondary,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const Divider(height: 1),

          // ONE spacious borderless live stats table
          Expanded(
            child: ListView.separated(
              padding: EdgeInsets.zero,
              itemCount: sortedStats.length,
              separatorBuilder: (_, __) => const Divider(height: 1),
              itemBuilder: (context, idx) {
                final st = sortedStats[idx];
                final player = analysis.playerById(st.playerId);
                final isSelected = st.playerId == selectedPlayerId;
                final isOnCourt = onCourtIds.contains(st.playerId);
                return _buildLeaderboardRow(
                  player: player,
                  stats: st,
                  isSelected: isSelected,
                  isOnCourt: isOnCourt,
                );
              },
            ),
          ),

          // Quiet 1px-divided 2-line latest record footer
          const Divider(height: 10),
          const Text(
            '最新记录',
            style: TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.w700,
              color: BroadcastColors.textSecondary,
            ),
          ),
          const SizedBox(height: 4),
          if (latestTwo.isEmpty)
            const Text(
              '暂无得分或篮板记录',
              style: TextStyle(
                fontSize: 12,
                color: BroadcastColors.textMuted,
              ),
            )
          else
            for (final ev in latestTwo) _buildEventRow(ev),
        ],
      ),
    );
  }

  Widget _buildConnectedScopeToggle(String activeGameId, bool isAllScope) {
    return Container(
      decoration: BoxDecoration(
        color: BroadcastColors.bgBase,
        borderRadius: BorderRadius.circular(6),
        border: Border.all(color: BroadcastColors.borderSubtle, width: 1),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          _segmentCell(
            label: '本场',
            selected: !isAllScope,
            onTap: () => onGameScopeChanged(activeGameId),
          ),
          Container(width: 1, height: 22, color: BroadcastColors.borderSubtle),
          _segmentCell(
            label: '累计',
            selected: isAllScope,
            onTap: () => onGameScopeChanged('all'),
          ),
        ],
      ),
    );
  }

  Widget _segmentCell({
    required String label,
    required bool selected,
    required VoidCallback onTap,
  }) {
    return InkWell(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
        color: selected ? BroadcastColors.surfaceCard : Colors.transparent,
        child: Text(
          label,
          style: TextStyle(
            fontSize: 12,
            fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
            color: selected
                ? BroadcastColors.textPrimary
                : BroadcastColors.textSecondary,
          ),
        ),
      ),
    );
  }

  /// Compact 1-row focus summary strip displayed ONLY when a player is explicitly focused.
  Widget _buildCompactFocusStrip({
    required String playerId,
    required Map<String, PlayerStats> currentGameStats,
    required Map<String, PlayerStats> totalStats,
  }) {
    final player = analysis.playerById(playerId);
    final color = BroadcastColors.parseHex(player?.color ?? '#EA580C');
    final gs = currentGameStats[playerId] ?? PlayerStats(playerId: playerId);
    final ts = totalStats[playerId] ?? PlayerStats(playerId: playerId);

    return Container(
      decoration: BoxDecoration(
        color: BroadcastColors.surfaceCard,
        border: Border(left: BorderSide(color: color, width: 3)),
      ),
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
      child: Row(
        children: [
          Expanded(
            child: Text(
              '${player?.name ?? playerId}  本场 ${gs.points}/${gs.rebounds}/${gs.assists}  累计 ${ts.points}/${ts.rebounds}/${ts.assists}',
              style: const TextStyle(
                fontSize: 12,
                fontWeight: FontWeight.w700,
                color: BroadcastColors.textPrimary,
                fontFeatures: [FontFeature.tabularFigures()],
              ),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
          InkWell(
            onTap: () => onSelectPlayer(null),
            child: const Icon(
              Icons.close_rounded,
              size: 15,
              color: BroadcastColors.textSecondary,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLeaderboardRow({
    required PlayerInfo? player,
    required PlayerStats stats,
    required bool isSelected,
    required bool isOnCourt,
  }) {
    final color = BroadcastColors.parseHex(player?.color ?? '#FB923C');
    return InkWell(
      onTap: () => onSelectPlayer(isSelected ? null : stats.playerId),
      child: Container(
        decoration: BoxDecoration(
          color: isSelected ? BroadcastColors.surfaceCard : Colors.transparent,
          border: Border(
            left: BorderSide(
              color:
                  isSelected ? BroadcastColors.accentOrange : Colors.transparent,
              width: 3,
            ),
          ),
        ),
        padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 7),
        child: Row(
          children: [
            Container(
              width: 7,
              height: 7,
              decoration: BoxDecoration(
                color: isOnCourt ? color : color.withOpacity(0.38),
                shape: BoxShape.circle,
              ),
            ),
            const SizedBox(width: 6),
            Expanded(
              child: Text(
                player?.name ?? stats.playerId,
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: isSelected ? FontWeight.w700 : FontWeight.w500,
                  color: isOnCourt
                      ? BroadcastColors.textPrimary
                      : BroadcastColors.textSecondary,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
            SizedBox(
              width: 26,
              child: Text(
                '${stats.points}',
                textAlign: TextAlign.right,
                style: const TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w800,
                  color: BroadcastColors.accentGold,
                  fontFeatures: [FontFeature.tabularFigures()],
                ),
              ),
            ),
            SizedBox(
              width: 26,
              child: Text(
                '${stats.rebounds}',
                textAlign: TextAlign.right,
                style: const TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: BroadcastColors.textPrimary,
                  fontFeatures: [FontFeature.tabularFigures()],
                ),
              ),
            ),
            SizedBox(
              width: 26,
              child: Text(
                '${stats.assists}',
                textAlign: TextAlign.right,
                style: const TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: BroadcastColors.textPrimary,
                  fontFeatures: [FontFeature.tabularFigures()],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildEventRow(GameEvent ev) {
    final player = analysis.playerById(ev.playerId);
    final ({String label, Color color}) style = switch (ev.type.toUpperCase()) {
      'SCORE' => (
          label: '+${ev.points > 0 ? ev.points : 1}',
          color: BroadcastColors.accentGold,
        ),
      'REBOUND' => (label: '板', color: BroadcastColors.accentCyan),
      'ASSIST' => (label: '助', color: BroadcastColors.accentEmerald),
      'MISS' => (label: '铁', color: BroadcastColors.accentCoral),
      _ => (label: ev.type, color: BroadcastColors.textSecondary),
    };

    final text = ev.description.trim().isNotEmpty
        ? ev.description
        : '${player?.name ?? ev.playerId} ${style.label}';

    return InkWell(
      onTap: () => onEventTap(ev),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 3),
        child: Row(
          children: [
            SizedBox(
              width: 24,
              child: Text(
                style.label,
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w800,
                  color: style.color,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
            ),
            Expanded(
              child: Text(
                text,
                style: const TextStyle(
                  fontSize: 12,
                  color: BroadcastColors.textPrimary,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            const SizedBox(width: 4),
            Text(
              BroadcastColors.formatMmSs(ev.t),
              style: const TextStyle(
                fontSize: 12,
                color: BroadcastColors.textMuted,
                fontFeatures: [FontFeature.tabularFigures()],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
