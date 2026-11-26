# Agent.md — 项目开发规范

本文件为仓库唯一代理开发规范，发现入口为 [AGENTS.md](AGENTS.md)。

## 1. 架构与审美准则 (V4.0 Timeline-First EDL)

**YukoShionji (v4.0)** 是面向 Windows 本机工作站的**整集时间轴 EDL 日语角色声学数据集工坊**，默认监听 `127.0.0.1:8770`。

- **模块化后端分层**：FastAPI 路由按资源拆分为 `app/routers/*`；核心数据层 `app/core/` 与仓储 `app/store/*`、整集底盘与零落盘流 `app/media/*`、OST 物理抵消 `app/dsp/`、推理沙箱 `app/engines/*` 与后台服务 `app/services/*` 职责正交，绝不回退为上帝文件或重新引入碎 WAV/MP4 缓存。
- **单一暗夜声学工坊 UI（Nocturne Acoustic Studio）**：`frontend/` 统一采用高对比度、深浅自适应的专业 DAW 界面，自研 60fps Canvas 时间轴与 WebAudio 时钟引擎，禁止引入 `wavesurfer.js` 或双套冗余皮肤条件分支。

## 2. 数据安全红线

- `data/sources/`、`data/references/`、`data/models/`、`data/exports/` 与 `vendor/wheels/` **一律只读保护**。
- `data/workspace/studio.db` 为正式工作库，自动化测试必须使用 `--basetemp` 隔离目录与临时 DB，严禁污染正式库。

## 3. 核心工程规约与避坑指南

1. **统一整集 48kHz 绝对采样点坐标**：所有片段的 `spans` 必须保持为升序且互不重叠的 `[[start_sample, end_sample], ...]`，通过 `app/store/common.py` 中的 `normalize_spans` / `excise_span_range` / `split_spans_at` 统一处理；极少数遗留单句补丁存放在 `episodes/<fp>/overrides/<clip_id>.wav`，不可擅自抹除用户已保留成果。
2. **三虚拟环境隔离与 GPU 显存互斥**：`.venv`（主服务 + Silero/VoxBlink2/Whisper）、`.venv-purify`（RoFormer）、`.venv-sbv2`（Style-Bert-VITS2）严格物理隔离。调度整集 `Mel-Band-RoFormer` 前必须先卸载主推理进程 `models` 显存，分离完毕立即卸载 `purifier`。
3. **VoxBlink2 CUDA BFC Arena 保护**：`opts.enable_mem_pattern = False` 不可移除，防变长音频在 2 GiB BFC Arena 下内存碎片溢出。
4. **整集短 GOP 代理视频**：`ensure_proxy_video` 使用 `-g 15 -keyint_min 15 -bf 0 -an -movflags +faststart`，保证前端 `<video>` 跨挖除点瞬时跳转（< 15 ms）且无双声重音。
5. **Windows 批处理与本机回环**：`studio.bat` 必须保持 `UTF-8 + CRLF` 与扁平 `goto` 标签；Python/PS 探测 `127.0.0.1:8770` 时必须禁用代理（`trust_env=False` / `-Proxy $null`）。

## 4. 构建与回归验证

```powershell
# 1. 依赖检查
.\.venv\Scripts\python.exe -m pip check

# 2. 全隔离 V4 自动化测试
$tmp = "$env:TEMP\yuko-v4-pytest"
.\.venv\Scripts\python.exe -m pytest tests -v --basetemp=$tmp
Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue

# 3. 前端生产构建 & 托盘启动器自检
.\studio.bat build
.\YukoShionji.exe --self-check
```

## 5. 云端训练与模型评估记忆

详见完整训练手册 [docs/tts-training-memory.md](docs/tts-training-memory.md)，核心红线：

1. **Colab G4 (Blackwell `sm_120`, 96 GB VRAM)**：禁止在云端脚本中安装 `torch==2.4.1`，必须使用 Python 3.11 + `torch>=2.7.1+cu128` (`cu128` 源) 并注入 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`，避免 CUDA kernel 缺失与 `weights_only=True` 反序列化报错。
2. **实例防泄漏铁律**：任何 Colab 训练脚本必须在 `try...finally` 中双重执行 `colab stop` 与服务端 `Client.unassign` 兜底回收，结束后校验 `colab sessions` 为空。
3. **防过拟合与客观横评**：`Style-Bert-VITS2`（`bs=8, ep=60, save_every_steps=500`）与 `GPT-SoVITS`（`v2ProPlus` 全参 `8 ep` + `v4` LoRA `4 ep`）均保留多档权重，统一使用 8 句标准测试集并在本地经 `scripts/eval_tts_candidates.py` 做 VoxBlink2 声纹与日语 ASR 横评后择优交付。
