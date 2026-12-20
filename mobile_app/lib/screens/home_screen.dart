import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:provider/provider.dart';

import '../models/telemetry.dart';
import '../services/api_client.dart';
import '../theme/broadcast_theme.dart';
import 'calibration_screen.dart';
import 'split_preview_screen.dart';

/// Workspace-first Home Screen in Arena Graphite & Hardwood Orange:
/// - Plain typographic server status strip (no fake pulse dots or decorative pill walls)
/// - Single primary CTA to import half-court video
/// - Hairline-divided project list opening directly into 9:16 split preview or oblique calibration
class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  bool _isUploading = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      context.read<ApiClient>().checkHealthAndRefresh();
    });
  }

  Future<void> _showServerConfigDialog(ApiClient api) async {
    final controller = TextEditingController(text: api.baseUrl);
    final result = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: BroadcastColors.surfacePanel,
        title: const Text('局域网算力节点'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              '输入运行 RTX 3060 FastAPI 服务的电脑局域网地址（手机与电脑需在同一 Wi-Fi）：',
              style: TextStyle(fontSize: 13, color: BroadcastColors.textSecondary),
            ),
            const SizedBox(height: 12),
            TextField(
              controller: controller,
              decoration: const InputDecoration(
                labelText: '服务器地址',
                hintText: 'http://192.168.1.100:8000',
              ),
              keyboardType: TextInputType.url,
            ),
            const SizedBox(height: 8),
            const Text(
              '提示：运行 scripts/start_server.ps1 会自动打印电脑 Wi-Fi IP。',
              style: TextStyle(fontSize: 12, color: BroadcastColors.textMuted),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('取消'),
          ),
          ElevatedButton(
            onPressed: () => Navigator.pop(ctx, controller.text.trim()),
            child: const Text('保存并连接'),
          ),
        ],
      ),
    );

    if (result != null && result.isNotEmpty) {
      api.setBaseUrl(result);
      await api.checkHealthAndRefresh();
    }
  }

  Future<void> _importAndUploadVideo(ApiClient api) async {
    if (!api.isConnected) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('请先配置局域网 RTX 3060 服务器后再上传原视频，或直接打开下方离线演示。'),
        ),
      );
      return;
    }

    final picker = ImagePicker();
    final picked = await picker.pickVideo(source: ImageSource.gallery);
    if (picked == null) return;

    setState(() => _isUploading = true);
    try {
      final file = File(picked.path);
      final name = picked.name.isNotEmpty ? picked.name : '半场野球录像';
      final project = await api.uploadVideo(file, name: name);
      if (!mounted) return;
      Navigator.push(
        context,
        MaterialPageRoute<void>(
          builder: (_) => CalibrationScreen(project: project),
        ),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('上传失败: $e')),
      );
    } finally {
      if (mounted) setState(() => _isUploading = false);
    }
  }

  Future<void> _openSplitPreview(ProjectSummary project) async {
    final api = context.read<ApiClient>();
    try {
      final analysis = await api.fetchTelemetry(project.projectId);
      if (!mounted) return;
      Navigator.push(
        context,
        MaterialPageRoute<void>(
          builder: (_) => SplitPreviewScreen(
            project: project,
            initialAnalysis: analysis,
          ),
        ),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('加载遥测失败: $e')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final api = context.watch<ApiClient>();

    return Scaffold(
      appBar: AppBar(
        title: const Text('野球 AI 战术剪辑'),
        bottom: const PreferredSize(
          preferredSize: Size.fromHeight(1),
          child: Divider(height: 1),
        ),
        actions: [
          TextButton(
            onPressed: () => _showServerConfigDialog(api),
            child: const Text(
              '节点设置',
              style: TextStyle(
                fontSize: 13,
                color: BroadcastColors.textSecondary,
              ),
            ),
          ),
          IconButton(
            tooltip: '刷新列表',
            onPressed: api.isLoading ? null : () => api.checkHealthAndRefresh(),
            icon: api.isLoading
                ? const SizedBox(
                    width: 16,
                    height: 16,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.refresh_rounded, size: 20),
          ),
        ],
      ),
      body: RefreshIndicator(
        onRefresh: () => api.checkHealthAndRefresh(),
        child: ListView(
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
          children: [
            _buildServerStatusRow(api),
            const Divider(height: 24),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                const Text(
                  '比赛工作台',
                  style: TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w800,
                    color: BroadcastColors.textPrimary,
                  ),
                ),
                ElevatedButton(
                  onPressed:
                      _isUploading ? null : () => _importAndUploadVideo(api),
                  child: Text(_isUploading ? '上传中...' : '导入半场录像'),
                ),
              ],
            ),
            const SizedBox(height: 12),
            const Divider(height: 1),
            for (final project in api.projects) ...[
              _buildProjectRow(project),
              const Divider(height: 1),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildServerStatusRow(ApiClient api) {
    final connected = api.isConnected;
    final health = api.health;
    final statusTitle = connected
        ? '已连接局域网节点 · ${health?.gpuName ?? 'GPU 就绪'}'
        : '离线演示模式（点击配置局域网 RTX 3060 地址）';
    final statusSub = connected
        ? '${api.baseUrl} · ${health?.cudaAvailable == true ? 'CUDA FP16' : 'CPU'}${health?.ffmpegNvenc == true ? ' · NVENC 硬件编码' : ''}'
        : '${api.baseUrl} · 内置 2 场演示数据可直接预览';

    return InkWell(
      onTap: () => _showServerConfigDialog(api),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 4),
        child: Row(
          children: [
            Container(
              width: 3,
              height: 36,
              color: connected
                  ? BroadcastColors.accentEmerald
                  : BroadcastColors.accentOrange,
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    statusTitle,
                    style: const TextStyle(
                      fontSize: 14,
                      fontWeight: FontWeight.w700,
                      color: BroadcastColors.textPrimary,
                    ),
                  ),
                  const SizedBox(height: 3),
                  Text(
                    statusSub,
                    style: const TextStyle(
                      fontSize: 13,
                      color: BroadcastColors.textSecondary,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
              ),
            ),
            const Icon(
              Icons.chevron_right_rounded,
              color: BroadcastColors.textSecondary,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildProjectRow(ProjectSummary project) {
    final metaParts = <String>[
      BroadcastColors.cameraAngleLabel(project.cameraAngle),
      if (project.hasVideo) '含原视频',
      if (project.hasCalibration) '已标定',
      if (project.hasTelemetry) '已生成数据',
    ];

    return InkWell(
      onTap: project.hasTelemetry ? () => _openSplitPreview(project) : null,
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 14),
        child: Row(
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    project.name,
                    style: const TextStyle(
                      fontSize: 14,
                      fontWeight: FontWeight.w700,
                      color: BroadcastColors.textPrimary,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    metaParts.join(' · '),
                    style: const TextStyle(
                      fontSize: 13,
                      color: BroadcastColors.textSecondary,
                    ),
                  ),
                ],
              ),
            ),
            TextButton(
              onPressed: () {
                Navigator.push(
                  context,
                  MaterialPageRoute<void>(
                    builder: (_) => CalibrationScreen(project: project),
                  ),
                );
              },
              child: const Text(
                '斜角标定',
                style: TextStyle(
                  fontSize: 13,
                  color: BroadcastColors.textSecondary,
                ),
              ),
            ),
            if (project.hasTelemetry)
              TextButton(
                onPressed: () => _openSplitPreview(project),
                child: const Text(
                  '打开预览',
                  style: TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w700,
                    color: BroadcastColors.accentGold,
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
