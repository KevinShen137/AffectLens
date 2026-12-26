<div align="center">

# AffectLens Studio 2.0

**多模态微表情取证 · 41-AU 神经 FACS · 声纹对齐 · 实时读心流行为分析工作台**

*Multimodal Micro-Expression Forensics, Pixel-Level 41-AU Neural FACS, Voiceprint-Aligned Diarization & Cross-Modal Behavioral Analysis Workbench*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)
[![CI](https://github.com/KevinShen137/AffectLens/actions/workflows/ci.yml/badge.svg)](https://github.com/KevinShen137/AffectLens/actions/workflows/ci.yml)

<br />

<img src="docs/assets/cockpit_hero.jpg" alt="AffectLens Studio 2.0 Avionics Cockpit" width="100%" />

<p>
  <a href="#-成果展示case-study-showcase">🎬 成果展示</a> ·
  <a href="#-核心架构与技术亮点">🧠 核心架构</a> ·
  <a href="#-功能矩阵">✨ 功能矩阵</a> ·
  <a href="#-快速开始quick-start">🚀 快速开始</a> ·
  <a href="docs/DEVELOPMENT.md">📖 完整开发历程</a> ·
  <a href="#-科学边界与伦理声明">⚖️ 伦理声明</a>
</p>

</div>

---

## 什么是 AffectLens Studio 2.0？

**AffectLens Studio** 是一套面向深度人物访谈、商业谈判复盘、演讲表现力评估与行为科学研究的**本地优先 + 多云协同多模态行为分析系统**。

不同于传统「抽几张图让大模型看图说话」的浅层方案，AffectLens 2.0 采用 **「A/B 双路异常触发 + 个人基线 Z-score 偏离 + 像素级 41-AU 神经 FACS + 2×3 高清时序网格并发法医精核 + 0.1s 统一时间轴跨模态推理」** 架构：先在毫秒级捕捉面部肌肉突变与异常僵直，再结合副语言声学异常与肢体微动作交叉取证，最终在航电级同步驾驶舱里呈现**随视频逐句滚动高亮的「实时读心流」与四层行为剖析报告**。

---

## 🎬 成果展示（Case Study Showcase）

> **实测案例：《AI 给 Anthropic CEO（Dario Amodei）做行为测谎——他会向 Claude 请教什么？》**  
> 本案例由 AffectLens Studio 2.0 全自动分析完成（含 478 点人脸网格、个人基线 Z-score 追踪、微表情起止帧取证、CAM++ 双人声纹分离与实时读心流生成）。

### 1. 抖音竖屏演示版（实时读心流 + 驾驶舱联动 + 毫秒级言行拆解）

<table>
  <tr>
    <td width="32%" align="center">
      <a href="https://github.com/KevinShen137/AffectLens/releases/download/v1.0.0/AffectLens_Dario_Showcase_Vertical_1080p.mp4">
        <img src="docs/assets/vertical_showcase_cover.jpg" alt="Dario 竖屏成果展示封面" width="260" />
      </a>
      <br />
      <sub><strong>📌 关键量化发现</strong><br />50 次礼貌假笑 · 0 次杜氏真笑 · 僵直 1.03s<br />言行一致 47 · 抿嘴压抑 Z=12.34</sub>
    </td>
    <td width="36%" align="center">
      <a href="https://github.com/KevinShen137/AffectLens/releases/download/v1.0.0/AffectLens_Dario_Showcase_Vertical_1080p.mp4">
        <img src="docs/assets/vertical_showcase_preview.gif" alt="Dario 竖屏动态预览" width="280" />
      </a>
      <br />
      <sub><strong>🎞️ 高光动态片段预览（自动播放）</strong><br />点击画面观看 1080p 完整带声版</sub>
    </td>
    <td width="32%" valign="top">
      <strong>完整高清演示视频（GitHub Release v1.0.0）</strong>
      <br /><br />
      📱 <a href="https://github.com/KevinShen137/AffectLens/releases/download/v1.0.0/AffectLens_Dario_Showcase_Vertical_1080p.mp4"><strong>抖音竖屏成果版（1080×1920 · 22.7 MB）</strong></a><br />
      <sub>含顶部实时读心流 + 中部航电驾驶舱 + 底部逐句言行拆解</sub>
      <br /><br />
      🖥️ <a href="https://github.com/KevinShen137/AffectLens/releases/download/v1.0.0/AffectLens_Dario_Showcase_Cockpit_1080p.mp4"><strong>16:9 完整工作台录屏版（1920×1080 · 44.6 MB）</strong></a><br />
      <sub>全景呈现四轨联动曲线、3 帧微表情起止卡片与双人逐字滚动</sub>
      <br /><br />
      📦 <a href="https://github.com/KevinShen137/AffectLens/releases/tag/v1.0.0">查看 Release v1.0.0 全部附件 →</a>
    </td>
  </tr>
</table>

#### 关键帧故事板（从「认知检索试探」→「1.03s 情绪冻结」→「抿嘴压抑 Z=12.34」）

<p align="center">
  <img src="docs/assets/vertical_storyboard.jpg" alt="Dario 分析三联关键帧故事板" width="100%" />
</p>

### 2. 16:9 航电级分析驾驶舱实时联动

<p align="center">
  <a href="https://github.com/KevinShen137/AffectLens/releases/download/v1.0.0/AffectLens_Dario_Showcase_Cockpit_1080p.mp4">
    <img src="docs/assets/cockpit_demo.gif" alt="AffectLens 16:9 驾驶舱实时联动演示" width="92%" />
  </a>
  <br />
  <sub>左侧双列「逐句言行拆解」+「实时读心流」如歌词般随播放自动高亮；中下四轨曲线同步扫描；右侧实时输出 3 帧 Onset→Apex→Offset 微表情取证卡。</sub>
</p>

---

## 🏗️ 核心架构与技术亮点

```mermaid
flowchart LR
    V["🎥 视频流<br/>(流式逐帧 / 不整段载入内存)"] --> A
    V --> B

    subgraph TrackA["A 路 · 高频视觉与个人基线引擎 (15–30 FPS)"]
        A["MediaPipe 478点网格 + 52 Blendshapes<br/>YuNet + SFace 多人脸追踪"]
        A --> A1["OpenGraphAU 41-AU 像素级 FACS<br/>(Swin-Tiny 本地 / Swin-Base A100)"]
        A --> A2["SMIRK 3D 表情系数 (CVPR 2024)<br/>+ EmotiEffLib B2 / MobileViT"]
        A1 & A2 --> A3["个人基线统计 (track_a_baseline)<br/>构音降权 Spike 突变 + P10 异常僵直 Freeze"]
    end

    subgraph TrackB["B 路 · 声纹对齐与音视频副语言引擎"]
        B["音频提取 + 低帧率语境帧 (0.5–1 FPS)"]
        B --> B1["Qwen3.8-Omni / Faster-Whisper large-v3-turbo<br/>逐字稿 + 副语言/肢体异常锚点 (track_b_events)"]
        B --> B2["FunASR CAM++ 声纹嵌入<br/>Ward 聚类 + 球面 K-Means + 匈牙利跨片对齐"]
    end

    A3 --> F["🔀 双路融合 & 高精度视觉切片器<br/>(1.5s 合并 / 双路优先限流 / 2×3 毫秒水印网格 + 全景帧)"]
    B1 & B2 --> F

    F --> S3["🔬 Step 3 · 异步并发 VLM 法医精核<br/>(asyncio Semaphore · 杜氏真笑 vs 礼貌假笑 / 起止演变)"]
    S3 --> S4["🧠 Step 4 · 0.1s 统一时间轴深层剖析<br/>(四层心理报告 + 歌词式实时读心流 + Prompt 准星方案)"]
    S4 --> UI["🖥️ 航电级自由窗口驾驶舱 / 单文件离线交互 HTML 导出"]
```

### 为什么这套架构效果远超传统「抽帧喂 VLM」？

1. **个人基线 Z-score + 构音肌肉抗干扰（告别正常说话误报）**  
   先计算每位主讲人全局的个人情绪基线（自然嘴角不对称度、眨眼频率、视线偏离占比、头部微动幅度），对 `jawOpen / mouthFunnel / mouthPucker` 等纯构音肌肉降权，重点加权上半脸与中下半脸压抑/不对称通道，同时单独检测持续 ≥1.0s 的**异常僵直（Freeze，P10 分位以下）**，让「强装镇定、瞬间定住」无所遁形。
2. **像素级 41-AU 神经 FACS + SMIRK 3D + 478 点全脸网格**  
   在 MediaPipe 几何 Blendshapes 之上叠加 **OpenGraphAU**（41 维像素级神经网络动作单元，Colab A100 自动满配 `Swin-Base`）与 **SMIRK (CVPR 2024)** 3D 表情/下颌参数，以及 **EmotiEffLib B2 + MobileViT** 效价/唤醒度融合，实现远超纯几何关键点的精细表情感知。
3. **2×3 高清人脸时序网格 + 半身语境帧并发精核**  
   针对 A/B 双路锁定的高价值异常瞬间，流式回溯 `[t-1.0s, t+1.0s]` 截取 6 帧或 8 帧外扩 25% 的 `320×320` 高清人脸特写，拼成带 `#1 00:54.40` 高对比度毫秒水印的时序网格，搭配 1 张全景语境帧异步并发喂给多模态法医模型，清晰还原「瞬时微压抑 → 礼貌假笑覆盖」的毫秒演变轨迹。
4. **FunASR CAM++ 声纹跨分段全局对齐**  
   彻底解决云端长视频分片识别时 `V1 / V2` 说话人编号在分片边界随机互换的顽疾：提取全片每句话的 CAM++ 声纹向量，经 Ward 层次聚类 + 3 轮时长加权球面 K-Means 与每片匈牙利算法最优匹配，并在界面提供一键 **`声纹重校`**，同时自动联动同步更新实时读心流的说话人归属。
5. **零浪费 Colab Pro A100 独立抢卡猎手与暖机复用池**  
   实测 T4 慢于本地 Apple Silicon，因此系统**永久屏蔽 T4 降级**，只在抢到 A100/H100 时启用云端满血模型，抢不到自动无感切回本地；首页内置独立于任务的 **A100 持续猎手**，支持任务前提前抢卡预热、多任务暖机排队复用，并配主页常驻显眼提醒条 + 网页闲置 30 分钟/关页双保险自动释放，彻底杜绝空耗算力额度。
6. **单文件离线交互式 HTML 录屏级导出**  
   分析完成后一键导出单个自包含 `.html` 文件（支持紧致 / 均衡 / 高清多档位视频内嵌与 478 点网格打包），发给任何人用浏览器双击即可完整回放视频、时间轴曲线、微表情起止卡与实时读心流，**零服务端依赖**。

---

## ✨ 功能矩阵

| 模块 | 核心能力 | 引擎 / 方案 |
| :--- | :--- | :--- |
| **A 路高频视觉** | 478 点全脸网格 HUD、52 Blendshapes、41-AU 像素级 FACS、3D 表情、个人基线 Z-score、微表情 Spike & 异常僵直 Freeze | MediaPipe Face Landmarker + OpenGraphAU (`Swin-Tiny` / `Swin-Base`) + SMIRK 3D + EmotiEffLib (`enet_b2` + `mobilevit`) + YuNet + SFace |
| **B 路语音与声纹** | 带毫秒时间戳逐字稿、副语言/肢体异常锚点、跨分段声纹全局对齐、人工前置主讲人确认 & 一键声纹重校 | `Qwen3.8-Omni-Flash`（音视频联合）/ 本地 `Faster-Whisper large-v3-turbo` + `FunASR CAM++` + `SenseVoiceSmall` + `librosa` |
| **Step 3 法医精核** | 2×3 / 2×4 时序网格 + 全景语境帧异步并发取证（杜氏真笑 vs 礼貌假笑、构音抗干扰） | 豆包 `Doubao-Seed 2.1 Pro` / 通义千问 / Google Gemini / 智谱 GLM / OpenAI 兼容 / 本地兜底 |
| **Step 4 深层推理** | 0.1s 统一时间轴四层心理剖析、歌词式同步「实时读心流」、游戏准星式 Prompt 预设方案库 | `DeepSeek-V4` / `Qwen4-Max` / `Gemini 3.6` / `GLM-5.4` / 支持阿里云百炼统一代理或官方直连 |
| **云端算力加速** | 首页独立 A100 持续猎手、暖机多任务排队、自动 Google 云盘归档、30 分钟闲置/退页自动释放 | Google Colab Pro CLI (`A100` / `H100` / `L4`，拒绝低速 T4) |
| **交互工作台与分享** | 航电级暗黑 UI、可拖拽缩放自由窗口、竖屏自适应去黑边、独立低延迟实时摄像头录制台、单文件离线交互 HTML 导出 | React 19 + TypeScript + Tailwind v4 + Recharts + FastAPI + WebSocket + SSE |

---

## 🚀 快速开始（Quick Start）

### 环境要求

- **操作系统**：macOS (Apple Silicon 原生优化，实测 M3 Pro 18 GB 流畅运行) / Linux / Windows (WSL2 推荐)
- **Python**：`3.12`（项目已锁定 `>=3.12,<3.13`）
- **Node.js**：`20+`
- **系统依赖**：`ffmpeg`（视频流式切帧、音轨提取与 HTML 离线打包必需）

### 方式一：macOS Apple Silicon 一键安装与启动（推荐）

```bash
# 1. 克隆仓库
git clone https://github.com/KevinShen137/AffectLens.git
cd AffectLens

# 2. 安装系统 ffmpeg（如尚未安装）
brew install ffmpeg

# 3. 一键创建原生 arm64 Python 3.12 虚拟环境、安装前后端依赖并预下载核心视觉模型
./scripts/setup.sh

# 4. 可选：安装 41-AU 像素级神经 FACS + FunASR CAM++ 声纹/语音情绪增强包
uv pip install --python .venv/bin/python -e ".[dev,neural-au,ser]"

# 5. 启动前后端（后端 http://127.0.0.1:8000 · 前端 http://127.0.0.1:5173）
./scripts/dev.sh
```

### 方式二：Linux / 通用环境手动启动

```bash
git clone https://github.com/KevinShen137/AffectLens.git
cd AffectLens

python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# 可选高阶能力（41-AU 神经 FACS & CAM++ 声纹对齐）：
# pip install -e ".[neural-au,ser]"

# 安装前端依赖
(cd frontend && npm install)

# 终端 1：启动 FastAPI 后端
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# 终端 2：启动 Vite 前端
(cd frontend && npm run dev -- --host 127.0.0.1 --port 5173)
```

### 配置 API 密钥（可选，零配置也能纯本地启发式运行）

1. **推荐直接在 Web 界面右上角「引擎设置」中配置**：支持按阶段（语音识别 / 视觉法医精核 / 深层读心推理）自由组合本地或云端模型，支持**阿里云百炼（DashScope）一把 Key 统一路由千问、DeepSeek、豆包、GLM**，也可分别直连各厂商官方或 Google Gemini。密钥仅保存于本机 `data/runtime_settings.json`（已被 `.gitignore` 严格排除）。
2. 或者复制环境变量模板：
   ```bash
   cp .env.example .env
   # 编辑 .env 填入你需要的 API Key
   ```

### （可选）启用 Google Colab Pro A100 云端加速

如果你有 Google Colab Pro 会员，可安装官方 CLI 并在首页打开「**A100 独立猎手**」：
```bash
pip install google-colab-cli
colab login
```
开启后即可在上传视频前后台自动抢占 A100 并预热 OpenGraphAU `Swin-Base` + SMIRK 3D 满血模型，支持多视频连续排队复用与闲置自动释放。

---

## 📁 项目结构

```text
AffectLens/
├── backend/
│   ├── main.py                      # FastAPI 入口、生命周期管理与路由挂载
│   ├── config.py                    # 运行时多云配置、密钥脱敏与安全报错过滤
│   ├── schemas.py                   # 前后端统一 Pydantic 数据契约
│   ├── api/
│   │   ├── routes_analysis.py       # 视频上传、SSE 进度流、人脸网格、一键声纹重校、HTML 导出
│   │   ├── routes_colab.py          # Colab GPU 暖机池与独立 A100 猎手控制 API
│   │   ├── routes_settings.py       # 多云引擎热配置、模型连通性检测与 Prompt 预设方案 API
│   │   └── ws_live.py               # 独立实时摄像头低延迟 WebSocket 分析管线
│   ├── core/
│   │   ├── pipeline.py              # A/B 双路编排、后台持久化作业与阶段断点控制
│   │   ├── track_a_engine.py        # 30 FPS 个人基线统计、构音降权 Spike & Freeze 冻结引擎
│   │   ├── visual_analyzer.py       # MediaPipe 478 点网格、Blendshapes 与 EmotiEffLib 融合
│   │   ├── neural_au.py             # OpenGraphAU 41-AU 像素级 FACS & SMIRK CVPR 2024 3D
│   │   ├── audio_analyzer.py        # Qwen-Omni / Whisper ASR、FunASR CAM++ 声纹跨片对齐
│   │   ├── forensic_fusion.py       # A/B 异常合并、限流优先级与 2×3 高清网格切片器
│   │   ├── llm_reasoner.py          # 异步并发法医精核 & 0.1s 时间轴四层推理 / 实时读心流
│   │   ├── behavioral_engine.py     # 多模态压力、认知负荷、唇动绑定与言行一致性计算
│   │   ├── prompt_profiles.py       # 游戏准星式 Prompt 预设方案管理与持久化
│   │   ├── colab_runner.py          # Colab A100 猎手、暖机排队池与闲置自动释放守护
│   │   ├── colab_worker.py          # 云端 GPU 远端推理脚本（Swin-Base + SMIRK 3D + VLM）
│   │   └── html_exporter.py         # 零依赖单文件离线交互式 HTML 录屏级打包引擎
│   └── tests/                       # 96 项后端自动化单元测试（零外部密钥依赖）
├── frontend/
│   └── src/
│       ├── App.tsx                  # 航电级主驾驶舱、自由窗口布局与同步时间轴状态中枢
│       └── components/              # 播放器 478 网格 HUD、实时读心流、Prompt 准星库、A100 猎手、HTML 分享等
├── docs/
│   ├── DEVELOPMENT.md               # 📖 从 v0.1 到 v2.0 完整架构演进与踩坑复盘
│   └── assets/                      # 成果展示动图、封面与关键帧故事板
├── scripts/                         # Apple Silicon 一键安装与热重载启动脚本
├── .github/workflows/ci.yml         # 自动化 CI（96 项 Pytest + TypeScript/Vite 构建校验）
├── .env.example                     # 零密钥多云配置模板
└── pyproject.toml                   # Python 3.12 依赖与可选算法包定义
```

---

## 📖 开发历程精要

AffectLens Studio 2.0 并非一蹴而就，而是从真实使用痛点驱动、历经 **6 轮核心架构迭代** 打磨出的工程实践：

1. **v0.1 原型落地与大文件鲁棒性**：从本地 `Whisper + MediaPipe` 起步，攻克 1 GB+ 长视频上传断连、冷启动模型卡在 8% 等工程坑，建立流式逐帧读取、全模型预缓存与后台持久化作业队列。
2. **v0.5 多人对话交互与自由窗口工作台**：解决多人视频身份溢出、竖屏大片黑边与静态报告割裂问题，首创「人工前置确认主讲人」流程、歌词式同步高亮双栏布局以及可自由缩放拖拽的工作台窗口。
3. **v1.0 航电级 UI 重构与多云百炼路由**：彻底升级为高对比度暗黑军工/航电分析驾驶舱，实现 ASR / 视觉取证 / 深层推理三阶段独立切换，并打通阿里云百炼统一代理路由（一把 Key 自由混搭千问、豆包、DeepSeek、GLM）。
4. **v1.5 核心架构跃迁（A/B 双路 + 2×3 网格法医 + 实时读心流）**：果断弃用吃满 18 GB 内存且帧率卡死的本地 `Qwen2.5-VL-7B` 逐帧推理，重构为「A 路个人基线 Z-score + 僵直冻结」与「B 路音视频副语言/肢体锚点」融合触发 + 2×3 毫秒水印网格异步精核，并打造逐秒同步的「实时读心流」与可保存/分享的 Prompt 准星方案库。
5. **v1.8 像素级视觉天花板与零空耗 Colab A100 猎手**：引入 OpenGraphAU 41-AU 像素级神经网络、SMIRK (CVPR 2024) 3D 表情与 478 点全脸网格 HUD；针对 Colab T4 慢于本机、A100 难抢的痛点，打造独立持续抢卡猎手、多任务暖机复用与闲置 30 分钟/关页双保险自动释放。
6. **v2.0 声纹跨片全局对齐与单文件离线 HTML 分享**：根治云端 ASR 分片导致的 `V1/V2` 说话人跨片互换顽疾（CAM++ + Ward + 球面 K-Means + 匈牙利重映射 + 一键声纹重校），并构建零依赖单文件离线交互式 HTML 录屏级导出。

👉 **阅读完整的深度技术复盘与踩坑记录：[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)**

---

## 🧪 测试与验证

```bash
# 后端 96 项单元测试（无需配置外部 API Key）
.venv/bin/pytest -q

# 前端 TypeScript 类型检查 + 生产构建 + 单元测试
cd frontend && npm run build && node --test tests/*.test.mjs
```

---

## ⚖️ 科学边界与伦理声明（Disclaimer）

- **辅助研究，非绝对测谎**：FACS 动作单元、微表情突变、声学副语言与跨模态一致度均属于**概率性行为线索（probabilistic behavioral cues）**，反映的是情绪唤醒、认知负荷或表达克制等生理/行为特征，**绝不能等同于司法测谎、心理学临床诊断或事实真伪定论**。
- **尊重隐私与授权**：请仅在合法合规、获得当事人知情同意或公开访谈素材的前提下使用本工具，严禁用于未经授权的隐私侵犯或歧视性评估。

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。如果这个项目对你有启发，欢迎点个 ⭐ Star 或提交 PR！
