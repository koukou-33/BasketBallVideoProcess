# BasketballVideoMaker · 固定机位半场篮球 AI 分析与 9:16 分屏视频生成

面向固定机位半场篮球实战视频（如三对三、四对四野球）的本地 GPU 智能分析与竖屏 9:16 战术复盘视频制作工具：

- **GPU 自动追踪与两阶段人工确认**：YOLO11 + BoT-SORT 多目标追踪、球场外围观众过滤与静止观众自动剔除、三区外观深度 Re-ID（`--deep-reid`，含跨切镜抗断链与深浅衣色防误合并）；支持 **读取全部视频帧后暂停一次**，导出球员头像总览图（`roster_sheet.png`）与草稿名单（`roster_draft.json`），先确认上场人员、剔除路人、合并重复 ID、改名并排布顺位，再进行分场统计与成片渲染（免重复扫描视频帧）。
- **状态感知 2D 半场映射与精准 2/3 分统计**：One-Euro 平滑轨迹、防幽灵切镜保护遮挡补帧、空中传球/投篮防漂移 2D 抛物线插值、篮网光流辅助判分，支持左/中/右斜角机位。默认启用 `2_3_fiba` 标准 2/3 分制（结合起跳前站位按 FIBA 6.75m 弧线 / 6.60m 底角三分线精准判定，并支持切换 `1_2_pickup` 野球 1/2 分制），自动统计每场与全片 **得分 / 篮板 / 助攻**。
- **9:16 广播级竖屏分屏合成（1080×1920 @ 30fps）**：
  - **上部主画面（1080×880，约占 46% 高度）**：按球场与篮筐中心智能保比例裁切，无黑边无拉伸；聚焦模式下带脚底光环与姓名标签，得分/篮板/助攻触发右上角精简播报条（区分 `+3 三分` 金色与 `+2 两分` 橙色徽章）。
  - **分界线进球分段进度条**：位于视频与数据面板分界线（`y = 880`），按进球时刻自动切分回合段，配备随时间物理弹跳旋转的篮球指示器、3 分金钻节点与聚焦球员高光段。
  - **中部状态条（1080×52）**：当前场次、时间轴、视角模式（全局视角 / 聚焦球员）、计分规则。
  - **左下（540×988）**：聚焦活跃半场深度（0～11.2m）的 2D FIBA 战术半场（持球高亮、聚焦球员橙色光环与 2.5 秒拖尾、带高度缩放与阴影的篮球、传球/投篮虚线轨迹、进筐/打铁篮筐波纹与 2 分/3 分出手落点标记）与底部单行球权说明。
  - **右下（540×988）**：简洁单表实时技术统计（按用户确认的排布顺位展示，得分/篮板/助攻实时跳动）与底部 2 行最新事件记录。
  - **片尾 7 秒赛后汇总卡片**：`全场总数据汇总`（含 MVP / 得分王 / 篮板王 / 助攻王）+ 各场 `单场数据明细`。
- **分析与渲染解耦**：一次 GPU 推理生成 `telemetry.json`，后续切换任意聚焦球员仅需重新渲染视频，无需重复推理。
- **3D 建模进球特写（`shot3d`，GPU ModernGL + 单目 SMPL）**：支持对任意单次进球构建 3D FIBA 球场（还原球场配色、磨砂玻璃篮板、物理形变 3D 篮网）、自动识别**打板反弹轨迹与玻璃撞击波纹**、支持 **单目真实 6,890 顶点 SMPL 连续人体重建（`--body-model smpl`）** 与 **67 骨骼雕塑素模（`xbot`）**（聚焦球员高亮球衣/背号 + 其余球员无脸化哑光素模），一键输出 **9:16 上下同屏时间同步特写**（`split_9x16`）或 **16:9 四幕电影转场**（`cut_16x9`）。

---

## 1. 环境准备与快速安装

推荐 **Python 3.11 + NVIDIA GPU (CUDA 12.4) + FFmpeg**（无 GPU 也可回退 CPU 运行，速度较慢）。

### 方式 A：Windows 一键脚本安装（推荐）

```powershell
git clone https://github.com/koukou-33/BasketBallVideoProcess.git
cd BasketBallVideoProcess
.\scripts\setup_env.ps1
```

> 若使用无 NVIDIA 显卡的环境，可运行 `.\scripts\setup_env.ps1 -CpuOnly`。

### 方式 B：Conda 环境文件安装

```powershell
conda env create -f environment.yml
conda activate basketball
```

### 方式 C：已有 Python 3.10+ / PyTorch 环境直接 pip 安装

```powershell
# 如需 CUDA 12.4 版 PyTorch，先执行：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装项目及全部依赖（含开发测试依赖）
pip install -e ".[dev]"
```

### 验证 GPU 与环境

```powershell
python -c "import torch, cv2, ultralytics, PIL, basketball_maker; print(torch.__version__, torch.cuda.is_available())"
basketball-maker --help
```

> 首次运行检测器时，Ultralytics 会自动下载 `yolo11s.pt` 权重文件（约 19 MB），也可以手动放到项目根目录。

---

## 2. 零素材快速体验（合成半场 Demo）

无需准备真实视频，一条命令即可生成 24 秒合成半场篮球示例（含两场比赛、换人、传球助攻、打铁篮板、补篮得分）并渲染 9:16 成品视频：

```powershell
# 全局视角 Demo（默认 2_3_fiba 标准 2/3 分制）
python -m basketball_maker.cli demo --output-dir output\demo_global

# 聚焦指定球员（例如 p1 / 小王），展示脚底光环与 2.5 秒战术拖尾
python -m basketball_maker.cli demo --output-dir output\demo_focus_p1 --focus-player p1 --scoring-rule 2_3_fiba
```

生成文件：
- `output\demo_focus_p1\demo_halfcourt.mp4`（合成原始半场视频）
- `output\demo_focus_p1\demo_telemetry.json`（完整轨迹与技术统计数据）
- `output\demo_focus_p1\demo_9x16.mp4`（最终 1080×1920 分屏视频）

---

## 3. 使用真实半场视频（推荐：两阶段扫描确认工作流）

将固定机位拍摄的半场篮球视频放入 `data\` 目录，例如：`data\game_2026.mp4`。

### 步骤 1：首帧球场与篮筐标定

```powershell
python -m basketball_maker.cli calibrate `
  --video data\game_2026.mp4 `
  --output output\game_2026\calibration.json
```

窗口操作说明（支持正面及左/右斜角机位）：
1. 参照侧边 2D 半场示意图，依次左键点击 **任意 ≥4 个可见 FIBA 关键点**（`u` 撤销，`r` 重置，完成后按 `Enter`）。
2. 鼠标拖拽框选 **橙色篮筐**，按 `Enter` 确认。
3. 鼠标拖拽框选 **篮板区域**，按 `Enter` 保存退出。

### 步骤 2（阶段 1）：全帧扫描并生成球员确认单（`scan`）

读取全部视频帧执行一次 GPU 检测、追踪与 Re-ID，生成断点缓存与人工确认文件（推荐附加 `--deep-reid` 开启三区深度外观聚簇）：

```powershell
python -m basketball_maker.cli scan `
  --video data\game_2026.mp4 `
  --calibration output\game_2026\calibration.json `
  --output-dir output\game_2026 `
  --scoring-rule 2_3_fiba `
  --deep-reid
```

扫描完成后会在 `output\game_2026\` 生成：
- `roster_sheet.png`：所有候选人员的裁剪头像、ID、出现帧数/时长与默认保留状态总览图（按衣色聚类排列）；
- `roster_draft.json`：可编辑候选名单；
- `scan_tracks.pkl`：全帧追踪结果缓存（后续处理免重扫）。

### 步骤 3：人工确认与排布球员

打开 `output\game_2026\roster_sheet.png` 对照人物，编辑 `output\game_2026\roster_draft.json`（也可另存为 `roster_confirmed.json`，或直接启动局域网 Web UI 在浏览器/手机上点选操作）：
- **改名**：修改 `"name": "29号"`；
- **剔除场边路人/误检**：设置 `"included": false`（剔除后不参与分场、统计与 2D 球场渲染）；
- **合并重复 ID**：将重复片段设置 `"merge_into": "p1"`；
- **排布顺位**：修改 `"order": 0, 1, 2, ...`，9:16 实时数据榜将严格按该顺序展示。

### 步骤 4（阶段 2）：应用确认名单并生成统计与成片（`process`，免重扫视频帧）

```powershell
python -m basketball_maker.cli process `
  --scan-dir output\game_2026 `
  --output output\game_2026\final_global.mp4
```

如需在单条命令中完成“扫描 -> 终端暂停确认 -> 继续分析渲染”，可使用 `--confirm-players`：

```powershell
python -m basketball_maker.cli run `
  --video data\game_2026.mp4 `
  --output-dir output\game_2026 `
  --confirm-players
```

---

## 4. 其它常用 CLI 命令

### 多机位长视频拆分与多段统计合并（`split` & `merge-stats`）

若同一段录像中途更换了拍摄机位或包含多段剪辑，可先无损拆分再分别标定/扫描，最后合并全场总榜：

```powershell
# 1. 自动检测镜头切换并无损拆分（也可用 --cuts 63.5,140.0 手动指定切分点）
python -m basketball_maker.cli split `
  --video data\session_full.mp4 `
  --output-dir output\session_clips

# 2. 对各片段分别完成 calibrate -> scan -> 确认改名 -> process 后，合并多段总榜
python -m basketball_maker.cli merge-stats `
  --telemetries output\clip1\telemetry.json output\clip2\telemetry.json `
  --output output\session_merged.json `
  --title "周六野球全场总榜"
```

### 一键全自动运行（不暂停，适合批处理）

```powershell
python -m basketball_maker.cli run `
  --video data\game_2026.mp4 `
  --output-dir output\game_2026 `
  --scoring-rule 2_3_fiba
```

### 仅重新渲染或切换聚焦球员（无需重新推理）

```powershell
# 全局视角
python -m basketball_maker.cli render `
  --video data\game_2026.mp4 `
  --telemetry output\game_2026\telemetry.json `
  --output output\game_2026\final_global.mp4

# 仅切换聚焦球员为 p2（免重算）
python -m basketball_maker.cli render `
  --video data\game_2026.mp4 `
  --telemetry output\game_2026\telemetry.json `
  --output output\game_2026\final_p2.mp4 `
  --focus-player p2
```

> 渲染器自动检测并优先启用 NVIDIA 硬件编码 `h264_nvenc`；若环境不支持则自动回退 `libx264`（也可通过 `--no-nvenc` 手动指定），同时自动保留原视频音轨。

### 生成单个进球的 3D 建模子弹时间特写（`shot3d`）

支持基于任意 `telemetry.json` 中的单次进球，输出 **9:16 上下同屏时间同步版**（上屏连续实拍慢放 + 中栏弹道里程碑进度条 + 下屏 3D 环绕/打板/篮筐特写）或 **16:9 四幕切镜版**：

```powershell
# 默认：SMPL 真实单目人体重建 + 9:16 上下同屏 + 自动识别上篮/三分与打板
python -m basketball_maker.cli shot3d `
  --video data\game_2026.mp4 `
  --telemetry output\game_2026\telemetry.json `
  --event-id ev_0005 `
  --focus-player p4 `
  --layout split_9x16 `
  --body-model smpl `
  --output output\game_2026\shot3d_layup.mp4

# 轻量模式：使用内置开源 67 骨骼雕塑模型 Xbot.glb（无需下载 493MB SMPL 权重）
python -m basketball_maker.cli shot3d `
  --video data\game_2026.mp4 `
  --telemetry output\game_2026\telemetry.json `
  --event-id ev_0001 `
  --body-model xbot `
  --output output\game_2026\shot3d_3pt_xbot.mp4
```

> 首次使用 `--body-model smpl` 时，需将 `nlf_l_multi_0.3.2.torchscript`（约 493 MB，已加入 `.gitignore`）放入 `assets\models\` 目录（也可通过 `ensure_nlf_model()` 自动下载）；若本地无该权重，可随时切换 `--body-model xbot` 使用随仓附带的轻量 67 骨骼雕塑素模。

### 启动局域网 Web / 手机协同界面（可视化确认与排布球员）

```powershell
.\scripts\start_server.ps1
```

启动后在电脑或同局域网手机浏览器打开 `http://<本机IP>:8000/preview`，即可可视化执行 **全帧扫描 -> 点击放大头像确认/合并/排布球员 -> 生成统计与导出 9:16 成片**。

---

## 5. 运行自动化测试

```powershell
pytest
```

---

## 6. 目录结构

```text
BasketBallVideoProcess
├── .gitignore                      # 忽略大型视频素材、渲染产物与模型权重
├── pyproject.toml                  # Python 包配置、依赖与 CLI 入口 (basketball-maker)
├── environment.yml                 # Conda 一键复现环境配置 (Python 3.11 + CUDA 12.4 + FFmpeg)
├── requirements.txt                # pip 依赖清单
├── scripts\
│   ├── setup_env.ps1               # Windows 一键创建 Conda 环境与依赖安装脚本
│   ├── start_server.ps1            # 启动局域网 FastAPI AI 服务与交互预览
│   ├── build_ball_dataset.py       # 篮球微调数据集构建辅助脚本
│   └── train_ball_model.py         # 篮球专用 YOLO 权重微调脚本
├── assets\models\                  # 内置开源 3D 运动素模 (Xbot.glb) 与 SMPL 拓扑面片 (smpl_faces.npy)
├── mobile_app\                     # Flutter 3.x 跨平台端与零安装 Web 预览 (web_preview/)
├── src\basketball_maker\
│   ├── schema.py                   # 统一数据契约 (AnalysisResult 等)
│   ├── calibration.py              # FIBA 半场单应性标定（支持斜角自由选点）
│   ├── detector_tracker.py         # GPU YOLO11 + BoT-SORT 追踪、小球恢复与篮网光流
│   ├── reid_segmentation.py        # 三区深度 Re-ID 聚类、跨切镜保护与换人自动分场
│   ├── roster_checkpoint.py        # 扫描断点持久化、球员确认总览图（含衣色归类）与名单应用引擎
│   ├── video_splitter.py           # 多镜头切换自动分段、无损切分与多片段统计合并
│   ├── analytics.py                # One-Euro 滤波、防幽灵遮挡补帧、2/3 分精准判分与助攻/篮板状态机
│   ├── synthetic_demo.py           # 24 秒双场次合成半场篮球示例生成器（含斜角视角）
│   ├── renderer_9x16.py            # 1080×1920 9:16 广播级分屏合成器（含分界线弹跳篮球进度条）
│   ├── shot_3d_closeup.py          # GPU ModernGL 3D 球场建模、自动打板反弹与 9:16 上下同屏特写
│   ├── smpl_reconstructor.py       # 单目 6,890 顶点 SMPL 连续人体网格重建与片元服装着色器
│   ├── rigged_athlete.py           # Mixamo 67 骨骼 GLB 载入、GPU 四骨骼蒙皮与 YOLO11-Pose 驱动
│   ├── server.py                   # FastAPI 局域网 AI 服务
│   └── cli.py                      # 统一命令行入口 (demo / calibrate / scan / process / split / merge-stats / analyze / render / run / shot3d)
└── tests\                          # 单元与端到端自动化测试
```
