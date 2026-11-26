<div align="center">

<a href="https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio">
  <img src="docs/assets/hero_banner_studio.png" width="100%" alt="YukoShionji Studio" />
</a>

<br />

<h1>YukoShionji Studio</h1>

<p>
  <a href="README.md">简体中文</a> · <strong>English</strong> · <a href="README.ja.md">日本語</a>
</p>

<p>
  <strong>Timeline-First EDL Japanese Anime Voice Dataset Studio · V6.0 Astral Symphony High-Fidelity TTS Stack</strong><br />
  <em>"It's the only NEET thing to do." — Validated on Yuko Shionji / Alice (CV: Yui Ogura)</em>
</p>

<p>
  <a href="https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio"><img src="https://img.shields.io/badge/Space-Voice%20Studio-0284c7?style=flat-square&labelColor=0d1117" alt="Voice Studio" /></a>
  <a href="https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb"><img src="https://img.shields.io/badge/Colab-T4%20GPU%20Inference-1e293b?style=flat-square&labelColor=0d1117" alt="Open In Colab" /></a>
  <a href="https://huggingface.co/DivinationHW/YukoShionji-TTS-v6"><img src="https://img.shields.io/badge/Model-V6.0%20Weights-1e293b?style=flat-square&labelColor=0d1117" alt="HF Model" /></a>
  <a href="https://huggingface.co/datasets/DivinationHW/YukoShionji-Dataset-48k"><img src="https://img.shields.io/badge/Dataset-48kHz%20446%20Clips-1e293b?style=flat-square&labelColor=0d1117" alt="HF Dataset" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20(Code)-334155?style=flat-square&labelColor=0d1117" alt="MIT License" /></a>
</p>

<p>
  <a href="#ecosystem-links">Ecosystem</a> ·
  <a href="#four-generation-evolution--benchmarks">Benchmarks</a> ·
  <a href="#core-engineering-pillars">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#repository-structure">Structure</a> ·
  <a href="#license--non-commercial-compliance">Compliance</a>
</p>

</div>

---

**YukoShionji Studio** is an end-to-end Windows/Python workstation for building clean single-speaker Japanese anime voice datasets via **Timeline-First EDL** (48 kHz 3-layer sample-aligned master stack + two-stage adaptive lossless OST physical cancellation), paired with a full **GPT-SoVITS v2ProPlus / Style-Bert-VITS2 JP-Extra** training, **Model Soup**, **local 178-clip RAG Director (`<1 ms`)**, **40-candidate blind audition arena**, and **48 kHz Bandwidth Extension (`YukoHiFiBWE`)** inference pipeline.

---

## Ecosystem Links

| Node | URL | Highlights | License |
| :--- | :--- | :--- | :---: |
| **Voice Showcase Space** | [DivinationHW/YukoShionji-Voice-Studio](https://huggingface.co/spaces/DivinationHW/YukoShionji-Voice-Studio) | Zero-wait instant playback: 13m+ first-person light-novel audio dramas, 10 emotion demos, 7-gen blind arena | `CC-BY-NC-4.0` |
| **Free GPU Inference** | [Google Colab T4 Notebook](https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb) | Dual-engine Gradio web UI (V6.0 48kHz BWE + SBV2), ~1–2s per utterance | `MIT / NC` |
| **Model Weights Hub** | [DivinationHW/YukoShionji-TTS-v6](https://huggingface.co/DivinationHW/YukoShionji-TTS-v6) | S1/S2 Model Soup, 0.36 MB 48kHz BWE, RAG-178 index, and SBV2 JP-Extra | `CC-BY-NC-4.0` |
| **48kHz Clean Dataset** | [DivinationHW/YukoShionji-Dataset-48k](https://huggingface.co/datasets/DivinationHW/YukoShionji-Dataset-48k) | Full (446) / Elite (320) / Ultra-Pure (256) lossless FLAC clips | `CC-BY-NC-4.0` |
| **HF Collection** | [HF Voice Studio Collection](https://huggingface.co/collections/DivinationHW/yukoshionji-voice-studio-6b082870fb2a92e3d0e4a0c5) | Unified collection linking the model, dataset, and showcase Space | `—` |
| **Technical Writeups** | [Technical Report](docs/technical-report.md) · [Architecture](docs/architecture.md) · [Training Notes](docs/tts-training-memory.md) | Deep dive into EDL, OST cancellation, DPO curriculum, Model Soup, and BWE math | `MIT` |

---

## Four-Generation Evolution & Benchmarks

Evaluated across **40 candidate snapshots** on an 8-sentence standardized Japanese blind test from **Baseline (43 clips) -> V4.0 SBV2 (`e26_s1500`) -> V5.0 Crown -> V6.0 Astral Symphony**:

| Metric | Baseline (43 clips) | V4.0 SBV2 (`e26_s1500`) | V5.0 Crown | V6.0 Astral Symphony (Flagship) |
| :--- | :---: | :---: | :---: | :---: |
| **VoxBlink2 Mean Speaker Sim** | 0.8483 | 0.9042 | 0.9237 / Bo3 0.9295 | **0.9266** / 48k BWE **0.9261** (RAG Bo3: **0.9292**) |
| **Min Sentence Speaker Sim** | 0.8448 | 0.8359 | 0.9029 / Bo3 0.9121 | **0.9174** |
| **OpenJTalk `Kana CER`** | — | 0.0209 | 0.0161 | **0.0069** *(Lowest across all 40 runs)* |
| **Sample Rate & High-Freq Air** | 44.1 kHz | 44.1 kHz (-34.2 dB) | 32 kHz (16kHz brickwall) | **48 kHz Master** (-39.1 dB, HF-LSD -53.9%) |
| **Clipping Count** | 5 | 8 *(0 after -1.5 dB gain)* | 0 | **0** |

<div align="center">
  <img src="docs/assets/evolution_chart.png" width="96%" alt="V4.0 to V6.0 Objective Evolution Curve" />
  <p><sub>Figure 1: VoxBlink2 speaker similarity and OpenJTalk Kana CER trajectory across 40 evaluated candidates</sub></p>
  <br />
  <img src="docs/assets/bwe_spectrogram_compare.png" width="96%" alt="32kHz Brickwall vs 48kHz YukoHiFiBWE Spectrogram" />
  <p><sub>Figure 2: Native 32 kHz brickwall cutoff (left) vs 88K-parameter YukoHiFiBWE 48 kHz extension (right)</sub></p>
</div>

---

## Core Engineering Pillars

| Module | Design & Acoustic Guarantee | Source |
| :--- | :--- | :--- |
| **Timeline-First EDL Studio** | Eliminates thousands of fragmented WAV/MP4 caches; all clips are non-destructive `[start_sample, end_sample]` spans referencing a sample-accurate 48 kHz master stack (`raw` / `vocal` RoFormer / `ost_clean` **two-stage adaptive OST physical cancellation**), paired with a custom 60fps Canvas stage and 540p short-GOP proxy video for instant `1 / 2 / 3` layer switching. | [app/dsp/](app/dsp/) · [frontend/](frontend/) |
| **`YukoHiFiBWE` Zero-Drift 48kHz BWE** | Ultra-light **88,081-parameter** (0.36 MB) 1D ConvNeXt residual generator coupled with a **385-tap Kaiser linear-phase high-pass FIR** (`-99.8 dB` stopband attenuation at `<=14.5 kHz`) and silence envelope gating; physically locks fundamental speaker identity and articulation while synthesizing natural air in `15.6–24.0 kHz`. | [app/dsp/hifi_bwe.py](app/dsp/hifi_bwe.py) |
| **`<1 ms` Local RAG-178 Director** | Indexes 178 multi-emotion studio utterances with 10 character emotion priors, Japanese 2-gram coupling, punctuation heuristics, and optimal duration windows in `<1 ms` completely offline; optionally supports any `OPENAI_API_KEY` compatible endpoint for pause/breath punctuation tuning. | [app/engines/rag_director.py](app/engines/rag_director.py) |
| **40-Candidate Arena & Objective Eval** | Unifies VoxBlink2 speaker embedding similarity, Faster-Whisper large-v3 ASR, OpenJTalk phoneme/kana CER, and real-time Best-of-3 reranking. | [scripts/serve_tts_arena.py](scripts/serve_tts_arena.py) · [scripts/eval_tts_candidates.py](scripts/eval_tts_candidates.py) |

---

## Quick Start

### Option 1: Free Google Colab T4 GPU (Recommended)

Launch [YukoShionji_V6_Inference_Colab.ipynb](https://colab.research.google.com/github/DivinationHW/YukoShionji-Studio/blob/main/notebooks/YukoShionji_V6_Inference_Colab.ipynb) and run the first two cells to pull weights automatically and start the dual-engine Gradio web UI (V6.0 48kHz BWE + SBV2 JP-Extra).

### Option 2: Standalone 3-Line CLI Inference

Download weights from HuggingFace and synthesize directly via [scripts/infer_standalone.py](scripts/infer_standalone.py):

```bash
# Download released weights
hf download DivinationHW/YukoShionji-TTS-v6 --local-dir ./hf_model

# 1) V6.0 Astral Symphony (48kHz YukoHiFiBWE + Local RAG-178)
python scripts/infer_standalone.py \
  --engine gsv \
  --model-dir ./hf_model/v6_astral_symphony \
  --gsv-repo ./GPT-SoVITS \
  --text "私はアリス。ニート探偵だよ。よろしくね、ナルミ。" \
  --style Astral_RAG_Local \
  --out output_v6_48k.wav

# 2) Style-Bert-VITS2 JP-Extra (CPU-friendly, -1.5 dB anti-clipping headroom)
python scripts/infer_standalone.py \
  --engine sbv2 \
  --model-dir ./hf_model/v4_sbv2_jp_extra \
  --text "ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！" \
  --out output_sbv2.wav
```

### Option 3: Full Windows EDL Dataset Studio

```powershell
# 1. Check Python, FFmpeg, CUDA, and local offline models
.\studio.bat diag

# 2. Run isolated regression suite (never touches data/workspace/studio.db)
$tmp = "$env:TEMP\yuko-v4-pytest"
.\.venv\Scripts\python.exe -m pytest tests -v --basetemp=$tmp
Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue

# 3. Launch Studio (http://127.0.0.1:8770) or Audition Arena (http://127.0.0.1:8778)
.\studio.bat
.\audition_web.bat
```

> **Optional Cloud Director Variables**: Set standard `OPENAI_API_KEY`, `OPENAI_BASE_URL` (defaults to `https://api.openai.com/v1`), and `OPENAI_DIRECTOR_MODEL` if you wish to enable LLM punctuation refinement or re-annotate the RAG bank; otherwise `Astral_RAG_Local` runs purely offline with zero external API calls.

---

## Repository Structure

<details>
<summary>Expand full directory layout and module overview</summary>

```text
YukoShionji-Studio/
├── app/
│   ├── core/            # SQLite WAL Schema v4, domain errors, lossless V3->V4 migrator
│   ├── store/           # Episodes / Clips (EDL) / References / Jobs repositories
│   ├── media/           # FFmpeg probe, 540p short-GOP proxy video, waveform pyramid, PCM stream
│   ├── dsp/             # Two-stage adaptive lossless OST cancellation & YukoHiFiBWE 48kHz SR
│   ├── engines/         # Silero VAD / VoxBlink2 / Whisper / RoFormer / GSV & SBV2 / RAG Director
│   ├── services/        # Job scheduling, EDL snapshot export, external subtitle matching
│   └── routers/         # FastAPI REST endpoints and HTTP Range streaming
├── frontend/            # React 19 + TS + Tailwind v4 + custom 60fps Canvas/WebAudio studio
├── launcher/            # .NET 8 windowless system tray launcher
├── docs/                # Architecture spec, technical report, training notes, and visual assets
├── notebooks/           # Google Colab T4 GPU dual-engine inference notebook
├── scripts/
│   ├── infer_standalone.py         # Standalone CLI inference (GSV V6.0 + BWE & SBV2)
│   ├── serve_tts_arena.py          # Multi-generation blind audition arena server
│   ├── eval_tts_candidates.py      # VoxBlink2 + Whisper + Kana CER objective benchmark
│   ├── build_v6_model_soup.py      # Same-manifold weight merging (preserving v2ProPlus headers)
│   ├── build_v6_rag_bank.py        # 178-clip multi-emotion RAG bank builder
│   ├── build_gsv_crown_dataset.py  # Silence-valley and word-gap punctuation alignment builder
│   ├── colab_train_*.py            # Cloud training and instance lifecycle automation
│   └── verify_sanitized.py         # Pre-release zero-leak sanitization gate
└── tests/               # Isolated V4 regression test suite (16/16 Passed)
```

</details>

---

## License & Non-Commercial Compliance

> [!IMPORTANT]
> **Strictly Non-Commercial & Research Use Only**
> 1. All source code, frontend UI, DSP modules, and training/evaluation scripts in this repository are released under the **[MIT License](LICENSE)**;
> 2. This repository contains **no** copyrighted anime footage, commercial OST tracks, or original raw character audio;
> 3. Accompanying model weights and speech corpus (Yuko Shionji / CV: Yui Ogura) are distributed under **`CC-BY-NC-4.0`**, **strictly restricted to non-commercial academic research, speech synthesis verification, and fan technical study**;
> 4. Any commercial use, paid service, voice actor impersonation, fraud, or unlawful/harmful content generation is **strictly prohibited**. Upon request from the original rights holders or voice agency, all associated assets will be promptly removed.
