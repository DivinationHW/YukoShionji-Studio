# 云端训练与 TTS 模型评估工程备忘

本文档沉淀 **YukoShionji (v4.0 → v6.0)** 在完成全季 12 集纯净台词精校后，面向云端 GPU（Google Colab G4 / L4）双框架正式训练（`Style-Bert-VITS2 2.7.0 JP-Extra` + `GPT-SoVITS v2ProPlus / v4`）与本地客观横评的长期工程基准。

---

## 1. 正式训练数据集基线

- **来源与规模**：动画全 12 话蓝光原盘音轨（`ep01` ~ `ep12`），经时间轴人工短句合并去重、超长句按句末精准拆分及 `<1.0s` 孤立短句暂存后，最终 `keep` 训练池共 **446 条 / 40.12 分钟（2,407.08 秒）**，句长严格落在 **`1.05s ~ 11.52s`**，属于日语单角色微调的黄金甜点区间。
- **声学与说话人纯度**：
  - 声纹一致度（VoxBlink2）：中位数 **`0.8606`**；
  - 声学底噪与信噪比：高纯净度底盘，最大峰值 `-1.9 dBFS`（零削波）；
  - 多说话人串音：`overlaps = 0`（已隔离混入配角应答片段）。
- **台词精校标准与约束**：
  - 结合外挂台词字幕参考、全季片尾演职员汉字词表、双路高精度日语语音识别与 LLM 时序仲裁，并经 OpenJTalk 读音校验全量精校；
  - 已清零 `empty`、`cjk_compat`、`digits`、`ascii` 残余与同音错词（如 `照子/証拠→翔子`、`職業から→職業柄`、`木村みっく→木村ミク`、`若は…未人工→バカは…ミジンコ`、`袴坂志郎→墓見坂史郎`），多音口语与人名均做 OpenJTalk 读音安全化。

---

## 2. Google Colab CLI 与 G4 Blackwell 适配红线

- **CLI 工具**：使用 `google-colab-cli`（`colab`），支持 `--gpu G4` 与 `--gpu L4`。
- **G4 硬件规格**：Google Cloud G4 实例为 **NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB GDDR7，Blackwell `sm_120`）**。
- **两大必避工程坑点**：
  1. **CUDA Kernel 架构支持（禁用旧 PyTorch）**：`sm_120` 无法运行 `torch==2.4.1`（最高仅支持 `sm_90`，会直接报 `no kernel image is available for execution on the device`）。所有 G4 脚本必须使用 Python 3.11 隔离环境并安装 **`torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128`**（向后兼容 `T4/L4/A100`），且禁止后续依赖解析将 `torch` 降级，安装后必跑 CUDA `matmul` 自检。
  2. **PyTorch 2.6+ 安全反序列化变更**：PyTorch >= 2.6 将 `torch.load(..., weights_only=True)` 设为默认，加载 SBV2 / GPT-SoVITS / `pyannote` / `lightning` 旧 `.ckpt`/`.pth` 预训练底模时会触发 `UnpicklingError`。所有云端远端进程必须注入环境变量 **`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`**。
- **防计算单元泄漏铁律**：所有云端训练脚本必须用 `try...finally` 包裹全生命周期，无论成功、断连或报错都在 `finally` 中顺序执行 `colab stop -s <session>` 与服务端 `Client.unassign` 兜底释放，收尾必须检查 `colab sessions` 为空。

---

## 3. 双框架超参配方与防过拟合基准

| 训练框架 | 采样格式 | 核心训练配置 | 防过拟合与选优策略 |
| :--- | :--- | :--- | :--- |
| **Style-Bert-VITS2 2.7.0 (`JP-Extra`)** | `44.1 kHz` / mono / 16-bit PCM WAV + `esd.list` | `use_jp_extra=True`，`bf16_run=True`，**`batch_size=8`**，**`epochs=60`**（~3,360 steps），`save_every_steps=500` | 大显存**严禁把 batch 拉至 32+**（会导致每 epoch 步数过少、判别器收敛发糊）；按步数保留多档 `.safetensors` 同题试听择优 |
| **GPT-SoVITS `s1` (共享语义 GPT)** | `48 kHz` / mono / 16-bit PCM WAV + `gsv.list` + `refs/` | 底模 `s1v3.ckpt` (`s1longer-v2.yaml`)，**`batch_size=4`**（配合源码每 4 batch 更新 1 次），`if_dpo=True`，`save_every_n_epoch=4` | `v2ProPlus` 与 `v4` 共享预处理特征 |
| **GPT-SoVITS `v2ProPlus` (S2 全参)** | 自动重采样至 `32 kHz` + `eres2net` 声纹 (`2-get-sv.py`) | `s2_train.py` 全参微调，`s2v2ProPlus.json`，**`batch_size=8`**，两阶段课程微调 | 音色还原最稳、推理最快、无流匹配抽卡抖动 |
| **GPT-SoVITS `v4` (S2 LoRA)** | `48 kHz` 原生高频 + CFM & 改进 HiFi-GAN | `s2_train_v3_lora.py`，**`lora_rank=32`**，**`batch_size=8`**，**`epochs=4`**，`save_every_epoch=2` | 建议小步数防破坏日语韵律与音素；对比 `e2 / e4` |

---

## 4. 统一 8 句标准盲听集与执行命令手册

两个框架与多档权重统一使用同一套 **8 句跨情绪测试台词**（覆盖自我介绍、推理顿悟、傲娇吐槽、日常偏好、侦探信条、长句逻辑、毒舌训斥与沉静独白）：
1. `sample_01_greeting.wav`：`私はアリス。ニート探偵だよ。よろしくね、ナルミ。`
2. `sample_02_deduction.wav`：`ふぅん、そういうことだったんだ。やっとパズルのピースが揃ったよ。`
3. `sample_03_tsukkomi.wav`：`ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！`
4. `sample_04_drpepper.wav`：`ドクターペッパーとネギ抜きラーメン、ちゃんと買ってきてくれた？`
5. `sample_05_creed.wav`：`死者には代弁者が必要なんだ。それが探偵の役目だからね。`
6. `sample_06_long_logic.wav`：`あらかじめ神様のメモ帳に記されている事実に過ぎない。僕たちにできるのは、そこから失われた言葉を掘り起こすことだけだ。`
7. `sample_07_scold.wav`：`まったく、この程度のことで僕の時間を空費させないでくれたまえ。少しは観察力を養ったらどうだい？`
8. `sample_08_whisper_calm.wav`：`真の探偵は、俗人には理解されない仕事だからね。だから鳴海、君も覚悟を決めるんだ。`

### 标准执行顺序
```powershell
# 1. 只读打包 SBV2 (44.1kHz) 与 GPT-SoVITS (48kHz + refs/)
.\.venv\Scripts\python.exe scripts\prepare_sbv2_trial.py --only-kept --no-duration-filter --out-dir runs\v4_sbv2_jp_extra\dataset
.\.venv\Scripts\python.exe scripts\prepare_sbv2_trial.py --only-kept --no-duration-filter --format gptsovits --out-dir runs\v4_gptsovits\dataset

# 2. 云端训练 Style-Bert-VITS2 JP-Extra (产出自检并自动停机回收)
.\.venv\Scripts\python.exe -u scripts\colab_train_sbv2.py --gpu G4 --epochs 60 --batch-size 8 --save-every-steps 500 --dataset-tar runs\v4_sbv2_jp_extra\dataset\sbv2_dataset.tar.gz --out-dir runs\v4_sbv2_jp_extra\artifacts

# 3. 云端同机双训 GPT-SoVITS v2ProPlus + v4 (共享预处理与 s1 训练，完成后自动停机回收)
.\.venv\Scripts\python.exe -u scripts\colab_train_gptsovits.py --gpu G4 --variants v2ProPlus,v4 --dataset-tar runs\v4_gptsovits\dataset\gsv_dataset.tar.gz --out-dir runs\v4_gptsovits\artifacts

# 4. 本地 GPU 统一客观横评 (VoxBlink2 声纹 + Whisper ASR CER + 响度/削波)
.\.venv\Scripts\python.exe scripts\eval_tts_candidates.py
```

---

## 5. V4.0 基础双训实测与上游避坑清单

### 5.1 耗时与核心指标
- **Style-Bert-VITS2 2.7.0 (`JP-Extra`)**：L4 云端训练 `3401.5 秒`（60 Epoch / 3,600 steps，保留 `e9/e26/e42/e51/e60` 5 档权重）。
  - 冠军档 **`sbv2_v4_shionji_yuko_e26_s1500`**：平均声纹 **`0.9042`**（最低 `0.8359`）、平均 CER **`0.0270`**、削波 `8`（默认归一化满幅，推理时降 `1.5 dB` 即可消除）。
  - 对比初版 43 条基线（`0.8483`），扩充至 446 条精校库后主干声纹提升 `+0.0559`。
- **GPT-SoVITS (`s1v3` + `v2ProPlus` + `v4`)**：L4 训练耗时 `s1` 15ep `97.23s`、`v2ProPlus` 8ep 全参 `226.69s`、`v4` 4ep LoRA `179.0s`。
  - **`gsv_v2ProPlus_e8`**：平均声纹 **`0.9087`**（最低 **`0.8939`**）、平均 CER **`0.0548`**、削波 **`0`**。
  - **`gsv_v4_e4`**：48kHz LoRA Rank-32 4ep 实现平均声纹 `0.8941` / CER `0.0855`。

### 5.2 `RVC-Boss/GPT-SoVITS` 最新 `main` 分支对接避坑清单
1. **`uv pip install` 多索引阻塞**：使用 `--extra-index-url https://download.pytorch.org/whl/cu128` 时必须附带 **`--index-strategy unsafe-best-match`**，否则会被 CUDA 索引中的 `urllib3==1.26.13` 锁死导致 `gradio` 无法解析。
2. **`gradio` 与 `gradio_client` 版本冲突**：上游 `requirements.txt` 仅写 `gradio<5` 会在约束回溯下误装 `gradio 3.x` 配 `gradio_client 1.x`，引发 `No module named 'gradio_client.serializing'`；需显式锁定 **`gradio>=4.32,<5`** 与 **`gradio-client>=1.0,<2`**。
3. **推理隐含依赖与缓存目录**：上游 `requirements.txt` 遗漏 `resampy`（`TTS.py` 运行期延迟导入）；且 `LangSegmenter` 固定要求 **`GPT_SoVITS/pretrained_models/fast_langdetect`** 目录存在，需在建环境时主动 `mkdir` 并执行 Stage 1 端到端推理烟测（注意 `TTS.py` 要求参考音频时长严格位于 `3~10` 秒之间）。
4. **v4 预训练权重与训练模板**：`gsv-v4-pretrained/` 仅包含 `s2Gv4.pth` 与 `vocoder.pth`（无 `s2Dv4.pth`）；仓库 `configs/` 下并无 `s2v4.json`，需读取 **`GPT_SoVITS/configs/s2.json`** 并显式注入 **`cfg["model"]["version"] = "v4"`** 与 `cfg["version"] = "v4"`。
5. **`TTS_Config` 入参格式陷阱**：`TTS_Config(cfg_dict)` 内部执行 `configs_.get("custom", configs_["v2"])`；直接传扁平字典会静默回退至默认 `v2` CPU 底模，必须外包 **`{"custom": cfg_dict}`**；纯日语推理时传入 **`text_lang="all_ja"` / `prompt_lang="all_ja"`** 避免短汉字词被误分语种。
6. **`STAGE_OK` 标记防 traceback 误判**：禁止将字面量 `STAGE_OK:...` 写于会被报错打印的源码上下文尾部，应采用字符串拼接（`"STAGE_" + "OK:..."`）确保仅真实执行成功才匹配。

---

## 6. V4.5 Apex 深度进化消融实验

### 6.1 S1 训练步数陷阱与数据分层配方
- **发现根因**：`GPT_SoVITS/AR/models/t2s_lightning_module.py` 硬编码每 4 个 batch 执行 1 次 `opt.step()`（且跳过 `batch_idx==0`）。此前 `batch_size=16`（28 batches/ep）训 15 轮实际仅更新 **90 步**，配合默认 `warmup_steps=2000` 处于严重欠拟合。
- **Apex 黄金配方**：
  1. **S1（全量 446 条）**：改用 `batch_size=4`（每轮 27 次真实更新，等效物理 batch=16）+ `warmup_steps=150, decay_steps=1000`；实测 **`if_dpo=True`（16ep ≈ 432 步，`660.65s`）** 在抑制吞词上表现最佳，`if_dpo=False`（24ep ≈ 648 步，`308.76s`）紧随其后。
  2. **S2（精选 320 条 Elite 子集）**：筛选 `grade=='clean' & score>=0.835 & snr_db>=45.0`（共 **320 条 / 31.73 分钟**）通过软链接共享特征，`batch_size=8` 训至 **`e12`（504 步甜点；`e16` 开始微过拟合）**，全面超越 446 全量训练的 S2。
  3. **6 路黄金参考音与多参考融合**：精选 6 条 `score 0.895~0.915` / `SNR 68.9~75.1 dB` 完整句参考音，开启 **`aux_ref_audio_paths`** 融合其余 5 条声纹锚点。

### 6.2 Apex 阶段核心结论
- **`apex_s1dpo16_elite12_fusion`**：平均声纹 **`0.9215`**（最低 `0.9066`）、平均 ASR CER **`0.0227`**、削波 **`0`**。
- **`apex_s1std24_elite12_director`**：平均声纹 **`0.9203`**（最低 **`0.9125`**）、平均 CER **`0.0260`**、削波 **`0`**。
- **`apex_v5dev_48k`**：48kHz LoRA Rank-32 (`e6`) 实现平均声纹 **`0.8995`**（最低 `0.8836`）、CER **`0.0238`**。

---

## 7. V5.0 Nocturne Crown（气口标点对齐 · 两阶段课程微调）

### 7.1 四引擎联合气口标点对齐 & 三层数据视图
- **脚本**：`scripts/build_gsv_crown_dataset.py` + `scripts/colab_train_gptsovits_crown.py`
- **数据对齐流水线**：对 123 条含停顿候选片段先用本机 `faster-whisper large-v3` 获取词级停顿时间戳与 10ms RMS 静音谷（仅采纳 `>=150ms` 真实停顿），结合云端听写与 LLM 逐字校验停顿点并插入 `、`。共安全采纳 **44 条**气口标点对齐，字符不变量守门拦截 0 条误改。
- **三层子集**：`Full 446`（供给深度 S1-DPO）、`Elite 320`（`score >= 0.835 & snr_db >= 45.0`，供给 Stage 1 课程底座）、`Ultra-Pure 256`（`Elite` 前 80% 约 25.43 分钟高纯度，供给 Stage 2 精修）。

### 7.2 训练策略对比与 `Kana CER` + `Best-of-3` 客观横评结论
- **总榜突破**：
  - **`crown_bo3_reranked_fusion`（Multi-Seed Bo3 优选）**：平均声纹相似度 **`0.9295`**（最低 **`0.9121`**），平均 `Kana CER` **`0.0161`**（6/8 句读音零错字），削波 **`0`**。
  - **`crown_dpo20_cur4_fusion`（单模型冠军）**：`shionji_yuko_crowndpo-e20.ckpt` + `shionji_yuko_crown_cur_e4_s132.pth`，平均声纹 **`0.9237`**（最低 `0.9029`）、字符 CER **`0.0166`**（5/8 字符零错、6/8 读音零错）、削波 `0`。
  - **`crown_dpo20_cur4_director`**：平均声纹 **`0.9234`**（最低 `0.9065`）、字符 CER `0.0216`、读音 CER `0.0161`。
- **核心消融验证**：
  - **两阶段课程微调完胜单阶段**：从 `Elite` 第 10ep 完整检查点（`G_233333333333.pth` + `D_233333333333.pth`）保留 `enc_q` 后，切换至 `Ultra-Pure 256` 并降学习率（`4e-5`）精修 4ep（`cur4`）效果达到峰值，`cur6` 略微回落，直接单训 `elite12` 显著落后（`0.9170`）。
  - **S1-DPO 20ep 甜点**：`dpo20` 稳定领跑；继续训练至 `dpo22` 时 ASR CER 恶化至 `0.1436`，验证 **20 epoch** 为 `if_dpo=True` + `bs=4` 的收敛上限。

### 7.3 本机双引擎隔离集成
- **隔离环境**：`scripts/setup_gsv_local.py` 构建独立 Python 3.11 环境 `.venv-gsv`（PyTorch `2.7.1+cu128` + `pyopenjtalk-dict` + `opencc` + 纯 Python `jieba_fast` 兼容垫片）。
- **核心引擎与工坊接入**：`app/engines/_gsv_worker.py` 禁用 `torch_static_cuda_graph` 避免 Windows 访问冲突，纯日语（`all_ja`）跳过加载冗余 RoBERTa 与 `g2pw` 权重并严控虚拟内存提交峰值；`app/engines/tts.py` 自动扫描 `runs/*/artifacts/gsv_bundle.json` 与 SBV2 `.safetensors`，实现 GSV ↔ SBV2 进程级显存互斥调度。

---

## 8. V6.0 Astral Symphony（Model Soup · 178 条 RAG 导演 · 专属 48kHz BWE）

### 8.1 四维协同进化架构
1. **同流形权重融合（Model Soup）**：`scripts/build_v6_model_soup.py` 严格解析并写入 `v2ProPlus` `b"06"` 魔数头，构造：
   - S1 融合：`0.65 * crowndpo-e20 + 0.35 * crowndpo-e16` -> `shionji_yuko_v6_s1soup.ckpt` (148.12 MB)；
   - S2 Cur-Soup：`0.65 * cur_e4 + 0.35 * cur_e6` -> `shionji_yuko_v6_cur_soup.pth` (164.75 MB)；
   - S2 Omni-Soup：`0.55 * cur_e4 + 0.30 * cur_e6 + 0.15 * elite_e12` -> `shionji_yuko_v6_omni_soup.pth` (164.75 MB)。
2. **178 条全景真声 RAG 导演**：`scripts/build_v6_rag_bank.py` 筛选 `Ultra-Pure` 中 178 条 `3.2s~9.5s` 48kHz 原声并做 10 大情绪分类；`app/engines/rag_director.py` 提供 `<1ms` 本地 `Astral_RAG_Local` 与可选 OpenAI 兼容呼吸标点微调 `direct_with_cloud_gpt`。
3. **角色专属 `32kHz → 48kHz` 低频直通频带超分器（`YukoHiFiBWE`）**：`app/dsp/hifi_bwe.py` 采用 88,081 参数轻量 1D ConvNeXt 残差结构 + 385 抽头 Kaiser 窗线性相位高通 FIR（`<=14.5kHz` 衰减 **`-99.8 dB`**，硬锁死声纹与咬字零漂移）+ 静音门控；经 `scripts/colab_train_v6_bwe.py` 基于 `Elite-320` 全部 48kHz 原声训练 40 epochs，验证集 `HF-LSD` 从 `5.0220` 降至 **`2.3153`**（降幅 **`53.9%`**），高频空气感由 `-53.79 dB` 恢复至 **`-37.73 dB`**。
4. **全引擎 Best-of-3 CPU 声纹优选**：`app/engines/tts.py` 与 `app/routers/tts.py` 支持 `best_of=1..3`，在不占用显存的情况下于主进程 CPU 上调用 `VoxBlink2` 实时择优并输出 `48kHz` 母带。

### 8.2 40 组全世代同题横评总榜前茅
- **🥇 全场第 1 名 — `v6_soup_omni_fusion_32k`**：平均声纹 **`0.9266`**（最低 `0.9108`）、平均 `Kana CER` 暴降至 **`0.0069`**（全榜历史最低）、削波 `0`。
- **🥈 全场第 2 名（48kHz 母带旗舰）— `v6_astral_bo3_fusion_48k`**：平均声纹 **`0.9261`**、最低句声纹 **`0.9165`**、`Kana CER` **`0.0069`**、高频空气感 **`-39.1 dB`**、削波 `0`。
- **✨ 48kHz 全景 RAG + Bo3 — `v6_astral_bo3_rag178_48k`**：平均声纹 **`0.9292`**、**最低句声纹 `0.9174`（全榜最高下限）**、`Kana CER` **`0.0137`**、高频空气感 **`-39.4 dB`**。
