# YukoShionji v4.0–v6.0｜整集时间轴 EDL 日语角色声学工坊与高保真 TTS 全栈套件

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB.svg)](https://www.python.org/)
[![React 19](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Canvas-61DAFB.svg)](frontend/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](app/)

**YukoShionji** 是一套面向本地工作站的 **整集时间轴非破坏性剪辑（EDL）日语动漫角色声学数据集工坊** 与 **V6.0 Astral Symphony 高保真 TTS 训练/推理套件**（以《神的记事本》紫苑寺有子 / CV: 小仓唯 为工程标杆验证）。

> **[English Summary]** YukoShionji is an end-to-end Windows/Python workstation for building clean single-speaker Japanese anime voice datasets using **Timeline-First EDL** (48 kHz 3-layer master stack + adaptive lossless OST physical cancellation), paired with a complete **GPT-SoVITS / Style-Bert-VITS2** training, evaluation, **Model Soup**, **local 178-clip RAG Director**, and **48 kHz Bandwidth Extension (`YukoHiFiBWE`)** inference stack.

---

## ✨ 核心特性与进化成果

| 指标 / 维度 | 初版基线 (43 句) | V4.0 SBV2 (`e26_s1500`) | V5.0 Crown (课程微调) | **V6.0 Astral Symphony (Model Soup + RAG-178 + BWE)** |
| :--- | :---: | :---: | :---: | :---: |
| **VoxBlink2 平均声纹相似度** | 0.8483 | 0.9042 | 0.9237 (Bo3: 0.9295) | **0.9266** (48k BWE: **0.9261**, Bo3 最低下限 **0.9174**) |
| **OpenJTalk 读音 `Kana CER`** | — | 0.0209 | 0.0161 | **0.0069**（全榜历史最低） |
| **输出采样率与高频空气感** | 44.1 kHz | 44.1 kHz (-34.2 dB) | 32 kHz (16k 以上截断) | **48 kHz 原生母带 (-39.1 dB, `HF-LSD` 降 53.9%)** |
| **削波失真数 (Clipping)** | 5 | 8 (可降幅消除) | **0** | **0** |

### 核心工程模块
1. **Timeline-First EDL 声学工坊（V4.0）**：
   - 告别数千个碎 WAV/MP4 缓存，全部片段由指向 48 kHz 整集母版栈的绝对采样点区间（`[[start_sample, end_sample], ...]`）管理；
   - **三层 1:1 采样点对齐母版栈**：`raw` 原声 / `vocal` RoFormer 干声 / `ost_clean` 无损 OST/OP/ED 两级自适应物理抵消净声，播放中按 `1 / 2 / 3` 毫秒无卡顿切换；
   - **自研 60fps Canvas 波形舞台 + 540p 短 GOP 代理视频**：支持拖拽扩缩、框选 `Del` 挖除、5 ms 淡化无缝跳播、OST 曲名金色高亮。
2. **角色专属 32 kHz → 48 kHz 零漂移超分器 `YukoHiFiBWE`**（[app/dsp/hifi_bwe.py](app/dsp/hifi_bwe.py)）：
   - 仅 **88,081 参数** 的轻量 1D ConvNeXt 残差结构 + **385 抽头 Kaiser 窗线性相位高通 FIR（`<=14.5 kHz` 阻带衰减 `-99.8 dB`）** + 静音包络门控；
   - 从物理上硬锁死低频声纹与咬字零漂移，仅在 `15.6 ~ 24.0 kHz` 补齐真实齿音与空气感。
3. **178 条全景真声 `<1ms` 本地 RAG 导演**（[app/engines/rag_director.py](app/engines/rag_director.py)）：
   - 融合 10 大情绪先验、日文 2-gram 耦合、句末标点呼应与最佳时长区间，零外部 API 依赖毫秒级切换最贴合参考音；同时支持配置标准 `OPENAI_API_KEY` 兼容接口启用呼吸标点微调。
4. **40 组全世代试听擂台与客观评测体系**（[scripts/serve_tts_arena.py](scripts/serve_tts_arena.py) & [scripts/eval_tts_candidates.py](scripts/eval_tts_candidates.py)）：
   - 集成 VoxBlink2 声纹评分、Faster-Whisper large-v3 日语识别、OpenJTalk 读音级 CER 与实时 `Best-of-3` 优选。

---

## 🔗 关联资源（全平台正式入口）

- **💻 GitHub 开源工坊与训练套件**：https://github.com/DivinationHW/YukoShionji-Studio
- **🚀 免费 GPU 在线实时合成 (Google Colab T4)**：[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb)
- **🤗 在线声学试听馆 & 第一人称有声小说剧场（0 等待秒播）**：https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio
- **📦 模型权重仓库（V6.0 Soup + 48kHz BWE + RAG-178 + SBV2）**：https://huggingface.co/DivinationHW/YukoShionji-TTS-v6
- **🎙️ 非商业研究数据集（446 条 48kHz 三层标注语料）**：https://huggingface.co/datasets/DivinationHW/YukoShionji-Dataset-48k
- **📖 硬核技术复盘专栏**：[docs/technical-report.md](docs/technical-report.md) · [系统架构说明](docs/architecture.md) · [云端训练与评估备忘](docs/tts-training-memory.md)

---

## 🏗️ 仓库目录结构

```text
YukoShionji/
├── app/
│   ├── core/            # SQLite WAL Schema v4、领域异常、V3->V4 无损迁移器
│   ├── store/           # Episodes / Clips (EDL) / References / Jobs 领域仓储
│   ├── media/           # FFmpeg 探测、540p 短 GOP 代理视频、波形金字塔、零落盘 PCM 流
│   ├── dsp/             # 无损 OST 两级自适应物理抵消 & YukoHiFiBWE 48kHz 超分器
│   ├── engines/         # Silero VAD / VoxBlink2 / Whisper / RoFormer / GSV & SBV2 沙箱 / RAG 导演
│   ├── services/        # 任务调度、EDL 快照导出、外挂字幕匹配
│   └── routers/         # FastAPI REST 路由与 Range 流媒体服务
├── frontend/            # React 19 + TS + Tailwind v4 + 自研 60fps Canvas/WebAudio 工作台
├── launcher/            # .NET 8 无黑框系统托盘启动器工程
├── docs/                # 架构规范、技术报告 (technical-report.md)、训练备忘
├── scripts/
│   ├── infer_standalone.py         # 独立轻量 CLI 推理工具 (支持 GSV V6.0 + BWE & SBV2)
│   ├── serve_tts_arena.py          # 全版本 TTS 试听擂台服务
│   ├── eval_tts_candidates.py      # VoxBlink2 + Whisper + Kana CER 统一客观评测
│   ├── build_v6_model_soup.py      # 同流形权重融合 (含 v2ProPlus 魔数头保留)
│   ├── build_v6_rag_bank.py        # 178 条全景 RAG 参考库构建
│   ├── build_gsv_crown_dataset.py  # 静音谷 + 词级间隙气口标点对齐数据集构建
│   ├── colab_train_*.py            # 云端训练与实例安全回收自动化脚本
│   └── verify_sanitized.py         # 开源前敏感信息零泄露扫描门禁
└── tests/               # 全隔离 V4 回归测试套件
```

---

## 🚀 快速开始

### 方式一：仅使用独立脚本快速推理（无需启动完整数据集工坊）

从 HuggingFace 模型库下载权重后，可通过 [scripts/infer_standalone.py](scripts/infer_standalone.py) 一键合成 48 kHz 高保真语音：

```bash
# 1) 使用 V6.0 Astral Symphony（48kHz BWE + 本地 RAG-178 情绪自动选参考）
python scripts/infer_standalone.py \
  --engine gsv \
  --model-dir ./hf_model/v6_astral_symphony \
  --gsv-repo ./GPT-SoVITS \
  --text "私はアリス。ニート探偵だよ。よろしくね、ナルミ。" \
  --style Astral_RAG_Local \
  --out output_v6_48k.wav

# 2) 使用 Style-Bert-VITS2 JP-Extra（CPU 极速友好，内置 -1.5 dB 防削波）
python scripts/infer_standalone.py \
  --engine sbv2 \
  --model-dir ./hf_model/v4_sbv2_jp_extra \
  --text "ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！" \
  --out output_sbv2.wav
```

### 方式二：运行完整 EDL 声学数据集工坊（Windows）

```powershell
# 1. 体检本机 Python、FFmpeg、CUDA 与本地离线模型
.\studio.bat diag

# 2. 运行全隔离回归测试
$tmp = "$env:TEMP\yuko-v4-pytest"
.\.venv\Scripts\python.exe -m pytest tests -v --basetemp=$tmp
Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue

# 3. 启动完整工坊 (http://127.0.0.1:8770) 或试听擂台 (http://127.0.0.1:8778)
.\studio.bat
.\audition_web.bat
```

> **可选云端环境变量**：如需启用“AI 气口标点导演”或重新标注 RAG 库，可配置标准环境变量 `OPENAI_API_KEY`、`OPENAI_BASE_URL`（默认 `https://api.openai.com/v1`）、`OPENAI_DIRECTOR_MODEL`；未配置时自动使用纯本地 `<1 ms` 的 `Astral_RAG_Local` 引擎，无任何外部依赖。

---

## ⚖️ 开源协议与非商业合规声明

- **代码许可**：本仓库中的工具源码、前端 UI、DSP 模块与训练/评测脚本均基于 **[MIT License](LICENSE)** 开源，可用于任何角色的声学数据集制作与音频研究。
- **版权与使用红线**：
  1. 本仓库**不包含**任何受版权保护的动画原片、商业 OST 或角色原始音频；
  2. 配套发布的模型权重与音频数据集（紫苑寺有子 / CV: 小仓唯）**严格限定于非商业学术研究、语音合成技术验证与同人技术交流**；
  3. **严禁**用于任何商业用途、盈利分发、声优本人冒充、欺诈或任何违反法律法规及公序良俗的内容生成。
  4. 如相关版权方或声优事务所对配套公开的模型/数据集资产有任何异议，请通过 GitHub Issue 或 HuggingFace 仓库联系，收到通知后将立即配合下架处理。
