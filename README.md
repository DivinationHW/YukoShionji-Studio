<div align="center">

<a href="https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio">
  <img src="docs/assets/hero_banner_studio.png" width="100%" alt="YukoShionji Studio" />
</a>

<br />

<h1>YukoShionji Studio</h1>

<p>
  <strong>简体中文</strong> · <a href="README.en.md">English</a> · <a href="README.ja.md">日本語</a>
</p>

<p>
  <strong>整集时间轴 EDL 日语角色声学数据集工坊 · V6.0 Astral Symphony 高保真 TTS 全栈套件</strong><br />
  <em>"It's the only NEET thing to do." — 紫苑寺有子（アリス / CV: 小倉唯）工程标杆验证</em>
</p>

<p>
  <a href="https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio"><img src="https://img.shields.io/badge/Space-Voice%20Studio-0284c7?style=flat-square&labelColor=0d1117" alt="Voice Studio" /></a>
  <a href="https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb"><img src="https://img.shields.io/badge/Colab-T4%20GPU%20Inference-1e293b?style=flat-square&labelColor=0d1117" alt="Open In Colab" /></a>
  <a href="https://huggingface.co/DivinationHW/YukoShionji-TTS-v6"><img src="https://img.shields.io/badge/Model-V6.0%20Weights-1e293b?style=flat-square&labelColor=0d1117" alt="HF Model" /></a>
  <a href="https://huggingface.co/datasets/DivinationHW/YukoShionji-Dataset-48k"><img src="https://img.shields.io/badge/Dataset-48kHz%20446%20Clips-1e293b?style=flat-square&labelColor=0d1117" alt="HF Dataset" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20(Code)-334155?style=flat-square&labelColor=0d1117" alt="MIT License" /></a>
</p>

<p>
  <a href="#生态入口">生态入口</a> ·
  <a href="#四代声学进化与实测表现">进化数据</a> ·
  <a href="#核心工程模块">工程架构</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#仓库目录结构">目录结构</a> ·
  <a href="#许可协议与非商业合规声明">合规声明</a>
</p>

</div>

---

> **English Summary** — **YukoShionji Studio** is an end-to-end Windows/Python workstation for building clean single-speaker Japanese anime voice datasets using **Timeline-First EDL** (48 kHz 3-layer sample-aligned master stack + two-stage adaptive lossless OST physical cancellation), paired with a complete **GPT-SoVITS v2ProPlus / Style-Bert-VITS2 JP-Extra** training, **Model Soup**, **local 178-clip RAG Director (`<1 ms`)**, **40-candidate blind audition arena**, and **48 kHz Bandwidth Extension (`YukoHiFiBWE`)** inference stack.

---

## 生态入口

| 节点 | 访问地址 | 定位与核心内容 | 授权协议 |
| :--- | :--- | :--- | :---: |
| **在线声学试听馆** | [DivinationHW/YukoShionji-Voice-Studio](https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio) | 零等待秒播：13 分钟+第一人称小说朗读剧、10 情绪对比、7 世代盲听擂台 | `CC-BY-NC-4.0` |
| **免费 GPU 合成台** | [Google Colab T4 Notebook](https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb) | V6.0 48kHz BWE + SBV2 双引擎在线 Gradio 控制台，单句生成约 1~2 秒 | `MIT / NC` |
| **模型权重仓库** | [DivinationHW/YukoShionji-TTS-v6](https://huggingface.co/DivinationHW/YukoShionji-TTS-v6) | S1/S2 Model Soup、0.36 MB 48kHz BWE、RAG-178 参考库与 SBV2 JP-Extra | `CC-BY-NC-4.0` |
| **48kHz 数据集** | [DivinationHW/YukoShionji-Dataset-48k](https://huggingface.co/datasets/DivinationHW/YukoShionji-Dataset-48k) | Full (446) / Elite (320) / Ultra-Pure (256) 三层精校无损 FLAC 语料 | `CC-BY-NC-4.0` |
| **官方专题合集** | [HF Voice Studio Collection](https://huggingface.co/collections/DivinationHW/yukoshionji-voice-studio-6b082870fb2a92e3d0e4a0c5) | 模型、数据集与静态试听馆统一归档合集 | `—` |
| **技术复盘文档** | [技术报告](docs/technical-report.md) · [系统架构](docs/architecture.md) · [训练备忘](docs/tts-training-memory.md) | EDL、OST 物理抵消、DPO 课程微调、Model Soup 与 BWE 工程细节 | `MIT` |

---

## 四代声学进化与实测表现

历经 **初版基线 (43 句) → V4.0 SBV2 (`e26_s1500`) → V5.0 Crown (课程微调 + DPO) → V6.0 Astral Symphony** 四代演进与 **40 组同题盲测横评**：

| 评估维度 | 初版基线 (43 句) | V4.0 SBV2 (`e26_s1500`) | V5.0 Crown | V6.0 Astral Symphony (旗舰) |
| :--- | :---: | :---: | :---: | :---: |
| **VoxBlink2 平均声纹** | 0.8483 | 0.9042 | 0.9237 / Bo3 0.9295 | **0.9266** / 48k BWE **0.9261** (RAG Bo3: **0.9292**) |
| **极端句最低声纹** | 0.8448 | 0.8359 | 0.9029 / Bo3 0.9121 | **0.9174** |
| **OpenJTalk `Kana CER`** | — | 0.0209 | 0.0161 | **0.0069** *(40 组全榜最低)* |
| **输出采样率与空气感** | 44.1 kHz | 44.1 kHz (-34.2 dB) | 32 kHz (16kHz 截断) | **48 kHz 原生母带** (-39.1 dB, HF-LSD 降 53.9%) |
| **削波失真数 (Clipping)** | 5 | 8 *(降幅 1.5 dB 消除)* | 0 | **0** |

<div align="center">
  <img src="docs/assets/evolution_chart.png" width="96%" alt="V4.0 到 V6.0 客观进化曲线" />
  <p><sub>图 1：40 组同题盲测下的 VoxBlink2 声纹相似度与 OpenJTalk Kana CER 四代演进曲线</sub></p>
  <br />
  <img src="docs/assets/bwe_spectrogram_compare.png" width="96%" alt="32kHz 截断 vs 48kHz YukoHiFiBWE 频谱对比" />
  <p><sub>图 2：原生 32 kHz 砖墙截断（左）与 88K 参数 YukoHiFiBWE 48 kHz 高频空气感再生（右）</sub></p>
</div>

---

## 核心工程模块

| 模块 | 核心实现机制 | 源码入口 |
| :--- | :--- | :--- |
| **Timeline-First EDL 声学工坊** | 所有切片由指向 48 kHz 整集母版栈的绝对采样点区间 `[start_sample, end_sample]` 管理；集成 `raw` 原声 / `vocal` RoFormer 干声 / `ost_clean` **两级自适应无损 OST 物理抵消**三层 1:1 对齐母版，配合 60fps Canvas 波形舞台与 540p 短 GOP 代理视频实现毫秒无感切换监听。 | [app/dsp/](app/dsp/) · [frontend/](frontend/) |
| **`YukoHiFiBWE` 48kHz 零漂移超分** | 仅 **88,081 参数**（0.36 MB）轻量 1D ConvNeXt 残差结构，耦合 **385 抽头 Kaiser 窗线性相位高通 FIR**（`<=14.5 kHz` 阻带衰减 `-99.8 dB`）与静音包络门控；物理级硬锁死基频与咬字零漂移，只在 `15.6~24.0 kHz` 再生高频空气感。 | [app/dsp/hifi_bwe.py](app/dsp/hifi_bwe.py) |
| **`<1 ms` 本地 RAG-178 情绪导演** | 内建 178 条全景真声索引与 10 大情绪先验，联合日文 2-gram 耦合、句末标点呼应与最佳时长窗口在纯本地 `<1 ms` 匹配最契合参考音频；可选配置标准 `OPENAI_API_KEY` 兼容接口启用气口标点导演。 | [app/engines/rag_director.py](app/engines/rag_director.py) |
| **40 组全世代试听擂台与评测** | 集成 VoxBlink2 声纹嵌入、Faster-Whisper large-v3 日语识别、OpenJTalk 假名读音级 CER 与实时 `Best-of-3` 重排序优选。 | [scripts/serve_tts_arena.py](scripts/serve_tts_arena.py) · [scripts/eval_tts_candidates.py](scripts/eval_tts_candidates.py) |

---

## 快速开始

### 方式一：Google Colab 免费 T4 GPU 网页控制台

打开 [YukoShionji_V6_Inference_Colab.ipynb](https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb)，依次运行前两个单元格即可拉取模型权重并启动 **V6.0 48kHz BWE + SBV2 双引擎 Gradio 界面**。

### 方式二：使用独立脚本 3 行命令推理

从 HuggingFace 模型库下载权重后，可通过 [scripts/infer_standalone.py](scripts/infer_standalone.py) 直接合成语音：

```bash
# 下载模型权重
hf download DivinationHW/YukoShionji-TTS-v6 --local-dir ./hf_model

# 1) 使用 V6.0 Astral Symphony（48kHz YukoHiFiBWE + 本地 RAG-178 自动匹配参考）
python scripts/infer_standalone.py \
  --engine gsv \
  --model-dir ./hf_model/v6_astral_symphony \
  --gsv-repo ./GPT-SoVITS \
  --text "私はアリス。ニート探偵だよ。よろしくね、ナルミ。" \
  --style Astral_RAG_Local \
  --out output_v6_48k.wav

# 2) 使用 Style-Bert-VITS2 JP-Extra（CPU 友好，内置 -1.5 dB 防削波余量）
python scripts/infer_standalone.py \
  --engine sbv2 \
  --model-dir ./hf_model/v4_sbv2_jp_extra \
  --text "ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！" \
  --out output_sbv2.wav
```

### 方式三：运行完整 Windows EDL 声学数据集工坊

```powershell
# 1. 体检本机 Python、FFmpeg、CUDA 与本地离线模型
.\studio.bat diag

# 2. 运行全隔离回归测试 (不触碰正式 data/workspace/studio.db)
$tmp = "$env:TEMP\yuko-v4-pytest"
.\.venv\Scripts\python.exe -m pytest tests -v --basetemp=$tmp
Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue

# 3. 启动完整工坊 (http://127.0.0.1:8770) 或试听擂台 (http://127.0.0.1:8778)
.\studio.bat
.\audition_web.bat
```

> **可选云端环境变量**：如需启用“AI 气口标点导演”或重新标注 RAG 库，可设置标准环境变量 `OPENAI_API_KEY`、`OPENAI_BASE_URL`（默认 `https://api.openai.com/v1`）、`OPENAI_DIRECTOR_MODEL`；未配置时自动使用纯本地 `<1 ms` 的 `Astral_RAG_Local` 引擎，零外部依赖。

---

## 仓库目录结构

<details>
<summary>展开查看完整工程目录与模块说明</summary>

```text
YukoShionji-Studio/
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
├── docs/                # 架构规范、技术报告 (technical-report.md)、训练备忘与视觉资产
├── notebooks/           # Google Colab 免费 T4 GPU 双引擎在线推理 Notebook
├── scripts/
│   ├── infer_standalone.py         # 独立轻量 CLI 推理工具 (支持 GSV V6.0 + BWE & SBV2)
│   ├── serve_tts_arena.py          # 全版本 TTS 试听擂台服务
│   ├── eval_tts_candidates.py      # VoxBlink2 + Whisper + Kana CER 统一客观评测
│   ├── build_v6_model_soup.py      # 同流形权重融合 (含 v2ProPlus 魔数头保留)
│   ├── build_v6_rag_bank.py        # 178 条全景 RAG 参考库构建
│   ├── build_gsv_crown_dataset.py  # 静音谷 + 词级间隙气口标点对齐数据集构建
│   ├── colab_train_*.py            # 云端训练与实例安全回收自动化脚本
│   └── verify_sanitized.py         # 开源前敏感信息零泄露扫描门禁
└── tests/               # 全隔离 V4 回归测试套件 (16/16 Passed)
```

</details>

---

## 许可协议与非商业合规声明

> [!IMPORTANT]
> **严格非商业与版权声明 (Strictly Non-Commercial & Research Use Only)**
> 1. 本仓库工具源码、前端 UI、DSP 模块与训练/评测脚本基于 **[MIT License](LICENSE)** 开源，可用于任意声学数据集工程研究；
> 2. 本仓库**不包含**任何受版权保护的动画原片、商业 OST 或角色原始音频；
> 3. 配套发布的模型权重与音频数据集（紫苑寺有子 / CV: 小倉唯）均以 **`CC-BY-NC-4.0`** 协议发布，**严格限定于非商业学术研究、语音合成技术验证与同人技术交流**；
> 4. **严禁**用于任何商业盈利、付费服务、声优本人冒充、欺诈或任何违反法律法规及公序良俗的内容生成。如版权方或声优事务所联系要求下架，收到通知后将立即配合移除全部相关资产。
