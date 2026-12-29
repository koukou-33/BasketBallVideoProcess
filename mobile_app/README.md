# BasketballVideoMaker Mobile App (Flutter 3.x + Zero-Install Web Preview)

跨平台移动端交互配套应用，连接本地局域网 RTX 3060 FastAPI AI 服务器，支持：
- **斜拍自由标定**：支持左侧 / 正面 / 右侧半场机位，允许远端底角被裁切，在 16 个 FIBA 关键点中任选 **≥ 4 个画面可见点**完成单应性标定并自动检测机位角度与重投影误差。
- **9:16 竖屏分屏实时交互**：顶部原视频（含 AR 焦点光环与得分弹窗）+ 左下 60fps 2D 战术半场（支持点击球员聚焦、2.5s 轨迹尾迹、腾空高度缩放/阴影/投篮虚线弧/篮筐波纹）+ 右下实时数据榜（第1场 / 第2场 / 全场总计切换 + 焦点双数据卡 + 点击事件跳转）。
- **球员合并与事件复核**：支持重命名球员、合并重复 ReID 轨迹、修改或删除低置信度助攻/篮板事件并实时重算全场数据。
- **离线即用**：内置 `assets/demo_telemetry.json`，无需连接电脑即可体验完整 9:16 交互回放。

---

## 方式一：零安装 9:16 手机浏览器预览（推荐立即体验）

1. 在本地 RTX 3060 电脑启动局域网 FastAPI 服务：
   ```powershell
   cd D:\Project\BasketballVideoMaker
   .\scripts\start_server.ps1
   ```
2. 手机与电脑连接同一 Wi-Fi，打开终端打印的预览地址：
   ```
   http://<你的电脑局域网IP>:8000/preview
   ```
   也可在电脑浏览器直接访问 `http://127.0.0.1:8000/preview`（内置 9:16 手机模拟器外框，支持完整实时交互、斜拍标定弹窗、球员改名/合并、9:16 MP4 导出）。

---

## 方式二：直接下载 GitHub Actions 云端自动构建的 Android APK（推荐，免本机装 SDK）

仓库已内置 [.github/workflows/build_apk.yml](../.github/workflows/build_apk.yml) 与 [scripts/patch_android_manifest.py](../scripts/patch_android_manifest.py)（自动补齐局域网 HTTP 明文权限 `usesCleartextTraffic="true"` 与视频读取权限）：

1. 在 GitHub 打开仓库 **Actions -> Build Android APK**（每次修改 `mobile_app/` 推送到 `main` 自动触发，也可点击 **Run workflow** 手动触发）。
2. 等待约 3–5 分钟构建完成后，在页面底部的 **Artifacts** 下载 **`BasketballVideoMaker-android-release`**，解压即得可安装的 `app-release.apk`。
3. 电脑运行 `.\scripts\start_server.ps1`，手机安装 APK 并连同一 Wi-Fi，在首页顶部填入电脑局域网 IP（如 `http://192.168.x.x:8000`）即可使用（含斜拍标定、球员合并、9:16 分屏导出与 **3D 球场进球特写**）。

---

## 方式三：本机构建运行原生 Flutter 3.x App（Android / iOS / Windows）

> 本机检查结果：当前 Windows 电脑尚未安装 Flutter SDK。按以下步骤安装后即可一键构建运行。

### 1. 安装 Flutter 3.x SDK（Windows）
1. 下载最新 Flutter Stable SDK（3.24+）：https://docs.flutter.dev/get-started/install/windows/mobile
2. 解压到 `C:\src\flutter`（路径勿含中文或空格）。
3. 将 `C:\src\flutter\bin` 添加到系统环境变量 `PATH`。
4. 打开新 PowerShell 验证环境：
   ```powershell
   flutter doctor
   ```

### 2. 初始化平台工程目录并运行
```powershell
cd D:\Project\BasketballVideoMaker\mobile_app

# 生成 android / ios / windows 平台外壳（保留已有 lib/、assets/、test/、pubspec.yaml）
flutter create . --platforms=android,ios,windows

# 安装依赖
flutter pub get

# 静态代码检查与单元测试
flutter analyze
flutter test

# 在已连接手机或 Windows 桌面端运行
flutter run
```

### 3. 连接局域网 RTX 3060 服务器
- 打开 App 首页，点击顶部状态栏填入电脑 Wi-Fi IP（如 `http://192.168.1.100:8000`）。
- 若暂未连接服务器，App 会自动加载 `assets/demo_telemetry.json` 进入离线交互演示模式。

---

## 目录结构

```text
mobile_app/
├── pubspec.yaml                       # Flutter 3.x 依赖与资源配置
├── analysis_options.yaml              # Dart/Flutter 静态检查规则
├── assets/
│   └── demo_telemetry.json            # 离线演示遥测数据（复制自 demo_focus_p1）
├── lib/
│   ├── main.dart                      # 暗色赛事直播主题入口（中文 UI）
│   ├── theme/broadcast_theme.dart     # 与 renderer_9x16.py 一致的配色与样式
│   ├── models/telemetry.dart          # 与 schema.py 对齐的数据模型 + 插值/实时统计引擎
│   ├── services/api_client.dart       # 局域网 FastAPI 客户端 + 任务轮询 + 离线加载
│   ├── widgets/
│   │   ├── court_2d_painter.dart      # 60fps FIBA 半场 CustomPainter（可点击聚焦）
│   │   └── stats_panel.dart           # 场次切换、双维度焦点卡、可点击排行榜与事件流
│   └── screens/
│       ├── home_screen.dart           # RTX 3060 节点状态、项目列表、导入视频
│       ├── calibration_screen.dart    # 斜拍自由选点（≥4点）+ 篮筐/篮板框标定
│       ├── player_review_screen.dart  # 球员重命名/轨迹合并 + 事件复核
│       └── split_preview_screen.dart  # 9:16 竖屏交互播放器 + 导出 MP4 面板
├── test/
│   └── telemetry_test.dart            # JSON 解析、斜拍字段兼容性与插值单元测试
└── web_preview/
    └── index.html                     # 零依赖 9:16 移动端交互 Web 预览（FastAPI /preview 挂载）
```
