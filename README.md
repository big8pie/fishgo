# FishTrack — 观赏鱼识别、编号与游动距离持续跟踪

基于 **YOLO 目标检测 + ByteTrack 多目标跟踪 + 透视标定** 的鱼缸观赏鱼跟踪系统。
Python 后端（FastAPI），浏览器前端，视频源来自摄像头 / RTSP / 视频文件，鱼缸尺寸由用户人工输入。

---

## 1. 功能

- 🐟 **识别**：加载开源鱼类检测权重（默认 YOLOv8n，含 `fish` / `small_fish` 类别），可替换为自训模型。
- 🔢 **编号**：ByteTrack 给出短时轨迹 ID，本系统叠加颜色直方图重识别，遮挡后恢复仍尽量保持同一编号（F01、F02…）。
- 📏 **真实距离**：用户在画面上点选鱼缸平面四角并输入实际尺寸（cm），透视变换把像素位移换算成厘米，持续累计每条鱼的总里程与瞬时速度。
- 🛤️ **轨迹可视化**：实时画面叠加检测框、编号、里程标签与游动轨迹。
- ⚠️ **鱼数上限保护**：默认单个鱼缸最多 20 条鱼。连续 3 帧检测到超过上限时判定跟踪失败，自动重启编号与里程（F01 重新开始），并在画面与统计栏提示；重启后有 3 秒冷却期避免反复重启。上限可通过 `FISH_MAX_FISH` 环境变量调整。
- 📊 **统计面板**：在线数量、累计里程、平均速度、每尾鱼明细表，支持导出 CSV。
- 🎥 **多视频源**：本地摄像头、RTSP/HTTP 流、视频文件，另内置「演示模式」无需硬件即可体验全流程。

---

## 2. 安装与启动

```bash
# Python 3.10+（推荐 3.11/3.12）
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 下载默认模型（约 6 MB；仓库已附带则可跳过）
python tools/download_model.py

# 启动
python run.py
```

浏览器打开 **http://localhost:8000** 。

> 首次加载模型需要几秒。若使用 GPU，Ultralytics 会自动检测；也可通过环境变量 `FISH_DEVICE=0` 指定。

---

## 3. 使用步骤

1. **启动视频源**
   - 点击「🔄」扫描摄像头并选择，或在输入框填写 `0`（第一个摄像头）、`rtsp://…`、`D:/video.mp4`；
   - 没有摄像头时点击「演示模式」，使用内置模拟鱼缸验证全流程。
2. **标定鱼缸（关键）**
   - 输入标定平面的实际宽度和高度（厘米）。例如正面观察时，量取画面中鱼缸可见矩形的宽和高；俯视时量取水面长宽。
   - 点击「开始标定」，按 **左上 → 右上 → 右下 → 左下** 顺序在画面上点选四个角点，点击「应用标定」。
   - 标定成功后画面出现黄色边框，里程开始按真实厘米累计；修改尺寸可直接改数字后再次应用。
3. **观察结果**
   - 画面上每条鱼显示 `F01 123cm` 之类的标签，彩色线条为其近期轨迹；
   - 右侧表格列出编号、类别、在线状态、累计里程、瞬时速度、像素坐标和真实坐标；
   - 可随时「重置编号与里程」「导出 CSV」。
4. **调参**
   - 置信度阈值过低会误检（折射/倒影），过高会漏检，建议 0.25–0.45；
   - 更换模型：填入 `.pt` 路径后点「重新加载模型」，模型类别名含 `fish` 的分支会被自动识别。

---

## 4. 距离测量原理

```
像素坐标 (x,y)  --[单应性矩阵 H]-->  平面坐标 (u,v) 单位 cm
累计里程 += |P(t) - P(t-1)|          （仅连续帧，丢失/ID切换不计）
瞬时速度 = 单步位移 / 时间间隔        （EMA 平滑）
```

- 使用 `cv2.getPerspectiveTransform` 由四个角点求解 H，覆盖透视形变；
- 相机必须固定，标定后不要移动，否则需重新标定；
- 测量的是标定平面上的 **二维投影距离**。鱼在三维空间游动，正面相机测得的是"水平×垂直"平面投影，俯视相机测得的是"长×宽"平面投影。要得到完整三维轨迹需双目标定，本系统定位为实用的二维近似。
- 步长超过 `FISH_MAX_STEP_CM`（默认 60cm/帧）的跳变被视为误匹配丢弃。

---

## 5. 关于编号稳定性

- ByteTrack 在遮挡较短时保持 ID；长时间遮挡或鱼只交叉重叠时可能切换 ID。
- 本系统在轨迹丢失后保留其颜色直方图，短期内若相似外观的鱼在附近重新出现，会复用原编号与里程。
- 对花色相近的鱼（如一群同色金鱼）仍可能发生身份互换，这是单目视觉的固有难点。如需科研级精度，建议：俯视拍摄、避免密集交叉、使用带明显个体差异的鱼、或接入 ReID 模型。

---

## 6. 目录结构

```
fishgo/
├── run.py                     # 启动入口
├── requirements.txt
├── models/fish_yolov8n.pt     # 默认鱼类检测权重
├── tools/download_model.py    # 权重下载脚本
├── app/
│   ├── main.py                # FastAPI 路由 + MJPEG 推流
│   ├── config.py              # 环境变量配置
│   ├── schemas.py             # 数据结构
│   ├── geometry.py            # 四角标定 / 透视变换
│   ├── detector.py            # YOLO + ByteTrack 封装
│   ├── tracker.py             # 编号保持 + 里程累计
│   ├── camera.py              # 摄像头/RTSP/文件/模拟器
│   ├── session.py             # 处理管线与画面渲染
│   ├── bytetrack_custom.yaml  # 跟踪器参数
│   └── static/                # 浏览器前端
└── tests/test_pipeline.py     # 核心逻辑自测
```

## 7. API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面 |
| GET | `/video/feed` | MJPEG 实时视频流 |
| GET | `/api/state` | 当前状态、标定、模型、鱼只统计 |
| GET | `/api/cameras` | 扫描摄像头 |
| POST | `/api/start` | 启动视频源 `{source, loop, sim_count}` |
| POST | `/api/stop` | 停止 |
| POST | `/api/reset` | 重置编号与里程 |
| POST | `/api/params` | 调整 `{conf, iou, imgsz}` |
| POST | `/api/calibration` | 标定 `{width_cm, height_cm, corners}` |
| PUT | `/api/calibration/dimensions` | 仅改尺寸 |
| DELETE | `/api/calibration` | 清除标定 |
| POST | `/api/model/reload` | 换模型 `{path}` |
| GET | `/api/export` | 导出里程 CSV |

## 8. GitHub 自动同步

本地仓库已使用 `1444745563@qq.com` 作为提交邮箱初始化，并安装了 `post-commit` 钩子：**每次本地提交后自动推送到 origin**。

首次需要配置远程仓库（只需一次）：

```bash
# 方式一：使用同步脚本
python tools/git_sync.py "init" --remote https://github.com/<用户名>/fishgo.git

# 方式二：直接 git
git remote add origin https://github.com/<用户名>/fishgo.git
```

之后每次修改代码，直接提交即可自动推送：

```bash
python tools/git_sync.py " descriptive message"
# 或
git add -A && git commit -m "update"
```

推送失败不会阻断提交，原因记录在 `.git/fishtrack-sync.log`。

> 认证由 WorkBuddy 的 GitHub 连接器 / Git 凭证管理器提供。

## 9. 模型来源与许可

默认权重来自 Hugging Face `dronefreak/brackish-yolov8n`（Brackish Underwater 数据集，含 `fish`、`small_fish` 等类别，**AGPL-3.0**）。商业使用前请核对上游许可。可自由替换为自有或第三方 YOLO 权重（`.pt`），只需类别名中包含 `fish` 即可自动识别；否则可在 `config.py` 中修改 `FISH_CLASSES`，或设置 `FISH_FALLBACK_ALL=1` 检测全部类别。
