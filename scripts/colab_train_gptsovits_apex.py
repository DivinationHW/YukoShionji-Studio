# -*- coding: utf-8 -*-
"""V4.5 Apex 进化训练管线：S1 真实步数 + DPO + S2 Full/Elite 对比 + v5dev 48kHz + 6 路参考音融合/情绪路由。

特点：
1. 修复 S1 实际更新步数不足问题（batch_size=4 + 短 warmup_steps=150 + decay_steps=1000），
   并同机隔离对比标准 S1（24ep ≈ 648 步）与 DPO 对齐 S1（if_dpo=True, 16ep ≈ 432 步）。
2. 共享特征预处理（全量 446 条），并通过软链接+过滤清单零额外开销派生 Elite 320 条高纯度子集视图。
3. 同机训练 v2ProPlus 全量（16ep）、v2ProPlus 精选（16ep）与前沿 v5dev 48kHz LoRA（6ep）。
4. Stage 1 提前执行 v2ProPlus(aux_ref) 与 v5dev 双底模 4.0s 参考音端到端推理烟测，杜绝训练后推理翻车。
5. 全程包裹 try...finally，完成或异常时立即双重销毁 Colab 实例，确保零计算单元泄漏。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_train_sbv2 import (  # noqa: E402
    _list_active_endpoints,
    _read_session_endpoint,
    chunked_download,
    chunked_upload,
    find_colab_bin,
    force_unassign_fallback,
    run_colab_cmd,
)
from prepare_sbv2_trial import STANDARD_EVAL_PROMPTS  # noqa: E402


REMOTE_APEX_STAGE1_SETUP = r'''
import json, os, shutil, subprocess
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["PATH"] = f"/root/.local/bin:/root/.cargo/bin:{os.environ.get('PATH', '')}"

def run_cmd(cmd, cwd=None, env=None):
    import threading
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    done = threading.Event()
    def _hb():
        while not done.wait(15.0):
            print("[apex-stage1-hb] 命令执行中 ...", flush=True)
    threading.Thread(target=_hb, daemon=True).start()
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if len(lines) <= 15 or len(lines) % 30 == 0 or "Downloading" in ln or "Installed" in ln or "Error" in ln:
            print(ln.rstrip(), flush=True)
    ret = proc.wait()
    done.set()
    out = "".join(lines)
    if ret != 0:
        print(out[-4000:], flush=True)
        raise RuntimeError(f"命令失败 (code={ret}): {cmd}")
    return out

try:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[apex-stage1] 宿主机 GPU: {smi}", flush=True)
except Exception as exc:
    print(f"[apex-stage1] nvidia-smi 警告: {exc}", flush=True)

if not shutil.which("cmake") or not shutil.which("ffmpeg"):
    print("[apex-stage1] 补充系统依赖 (cmake, ffmpeg, libsndfile1) ...", flush=True)
    subprocess.run("apt-get update -qq && apt-get install -y -qq cmake build-essential ffmpeg libsndfile1", shell=True, check=False)

if not shutil.which("uv"):
    subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, check=True)

repo_dir = Path("/content/GPT-SoVITS")
if not repo_dir.exists():
    print("[apex-stage1] 正在克隆 RVC-Boss/GPT-SoVITS ...", flush=True)
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git", str(repo_dir)])

venv_dir = Path("/content/.venv-gsv")
venv_py = venv_dir / "bin" / "python"
if not venv_py.is_file():
    print("[apex-stage1] 通过 uv 创建 Python 3.11 隔离环境 (/content/.venv-gsv) ...", flush=True)
    run_cmd(["uv", "python", "install", "3.11"])
    run_cmd(["uv", "venv", "--python", "3.11", str(venv_dir)])

pin_path = Path("/content/gsv_torch_pin.txt")
pin_path.write_text("torch==2.7.1\ntorchaudio==2.7.1\ntorchvision==0.22.1\nnumpy<2.0\n", encoding="utf-8")

print("[apex-stage1] 安装 PyTorch 2.7.1+cu128 (支持 Blackwell G4 / L4 / A100) ...", flush=True)
run_cmd([
    "uv", "pip", "install", "--python", str(venv_py),
    "torch==2.7.1", "torchaudio==2.7.1", "torchvision==0.22.1",
    "--index-url", "https://download.pytorch.org/whl/cu128",
    "--no-progress",
])

raw_reqs = (repo_dir / "requirements.txt").read_text(encoding="utf-8").splitlines()
filtered_reqs = []
for ln in raw_reqs:
    s = ln.strip()
    if not s or s.startswith("#") or s.startswith("--"):
        continue
    low = s.lower()
    if any(low.startswith(p) for p in ("torch==", "torch>=", "torch<", "torch ", "torchaudio", "torchvision", "onnxruntime", "gradio")):
        continue
    filtered_reqs.append(s)
filtered_reqs.extend([
    "gradio>=4.32,<5",
    "gradio-client>=1.0,<2",
    "huggingface_hub>=0.23,<1.0",
    "onnxruntime-gpu>=1.18,<1.22",
    "pyopenjtalk-dict",
    "pyyaml",
    "resampy",
])
req_file = Path("/content/gsv_filtered_reqs.txt")
req_file.write_text("\n".join(filtered_reqs) + "\n", encoding="utf-8")

print("[apex-stage1] 安装 GPT-SoVITS 依赖栈 ...", flush=True)
run_cmd([
    "uv", "pip", "install", "--python", str(venv_py),
    "-c", str(pin_path),
    "-r", str(req_file),
    "--extra-index-url", "https://download.pytorch.org/whl/cu128",
    "--index-strategy", "unsafe-best-match",
    "--no-progress",
])

gpu_probe = run_cmd([
    str(venv_py), "-c",
    "import json, sys, torch, pyopenjtalk, gradio, gradio_client, resampy, fast_langdetect; "
    "sys.path.insert(0, '/content/GPT-SoVITS'); "
    "from tools.my_utils import clean_path; "
    "assert torch.cuda.is_available(), 'CUDA unavailable'; "
    "a = torch.randn(64, 64, device='cuda'); b = torch.randn(64, 64, device='cuda'); c = torch.matmul(a, b); torch.cuda.synchronize(); "
    "kana = pyopenjtalk.g2p('私はアリス、ニート探偵だよ。', kana=True); "
    "print(json.dumps({'gpu': torch.cuda.get_device_name(0), 'cap': list(torch.cuda.get_device_capability(0)), "
    "'vram_gb': round(torch.cuda.get_device_properties(0).total_memory/(1024**3), 2), 'torch': torch.__version__, "
    "'gradio': gradio.__version__, 'matmul_ok': bool(c.isfinite().all()), 'kana_sample': kana}, ensure_ascii=False))"
]).strip().splitlines()[-1]
print(f"[apex-stage1] 环境校验通过: {gpu_probe}", flush=True)

dl_code = r"""
from pathlib import Path
from huggingface_hub import snapshot_download

pt_dir = Path("/content/GPT-SoVITS/GPT_SoVITS/pretrained_models")
pt_dir.mkdir(parents=True, exist_ok=True)
(pt_dir / "fast_langdetect").mkdir(parents=True, exist_ok=True)
patterns = [
    "chinese-hubert-base/*",
    "chinese-roberta-wwm-ext-large/*",
    "s1v3.ckpt",
    "v2Pro/s2Gv2ProPlus.pth",
    "v2Pro/s2Dv2ProPlus.pth",
    "sv/pretrained_eres2netv2w24s4ep4.ckpt",
    "gsv-v5-pretrained/*",
    "gsv-v2final-pretrained/*",
]
print("[apex-stage1] 拉取 v2ProPlus + v5dev 核心底模 ...", flush=True)
snapshot_download(repo_id="lj1995/GPT-SoVITS", allow_patterns=patterns, local_dir=str(pt_dir))
required = [
    pt_dir / "s1v3.ckpt",
    pt_dir / "v2Pro" / "s2Gv2ProPlus.pth",
    pt_dir / "v2Pro" / "s2Dv2ProPlus.pth",
    pt_dir / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt",
    pt_dir / "gsv-v5-pretrained" / "s2Gv5dev.pth",
    pt_dir / "gsv-v5-pretrained" / "vocoder.pth",
]
for req in required:
    assert req.is_file(), f"缺少预训练底模: {req}"
print("[apex-stage1] 全部核心底模校验完毕:", len(required))
"""
run_cmd([str(venv_py), "-c", dl_code], cwd=str(repo_dir))

smoke_code = r"""
import gc, json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.path.insert(0, "/content/GPT-SoVITS")
sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS")
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
import utils
from module.models import SynthesizerTrnV3
from peft import LoraConfig, get_peft_model

pt_dir = "/content/GPT-SoVITS/GPT_SoVITS/pretrained_models"
sr_ref = 32000
t = np.linspace(0.0, 4.0, sr_ref * 4, endpoint=False, dtype=np.float32)
wave = 0.08 * np.sin(2.0 * np.pi * 440.0 * t) + 0.02 * np.sin(2.0 * np.pi * 880.0 * t)
ref_wav = Path("/content/_smoke_ref.wav")
sf.write(str(ref_wav), wave, sr_ref, subtype="PCM_16")

v5_lora_ok = False
try:
    hps = utils.get_hparams_from_file("/content/GPT-SoVITS/GPT_SoVITS/configs/s2.json")
    hps.model.version = "v5dev"
    m = SynthesizerTrnV3(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    sd = torch.load(f"{pt_dir}/gsv-v5-pretrained/s2Gv5dev.pth", map_location="cpu", weights_only=False)["weight"]
    m.load_state_dict(sd, strict=False)
    lc = LoraConfig(target_modules=["to_k", "to_q", "to_v", "to_out.0"], r=32, lora_alpha=32, init_lora_weights=True)
    m.cfm = get_peft_model(m.cfm, lc)
    v5_lora_ok = True
    del m, sd
    print("[apex-stage1] v5dev PEFT LoRA 兼容检查: SUPPORTED", flush=True)
except Exception as exc:
    print(f"[apex-stage1] v5dev PEFT LoRA 兼容检查回退零样本直推: {exc}", flush=True)

Path("/content/v5_lora_supported.json").write_text(json.dumps({"supported": v5_lora_ok}), encoding="utf-8")
gc.collect()
torch.cuda.empty_cache()

try:
    for ver, ckpt, exp_sr, aux in (
        ("v2ProPlus", f"{pt_dir}/v2Pro/s2Gv2ProPlus.pth", 32000, [str(ref_wav)]),
        ("v5dev", f"{pt_dir}/gsv-v5-pretrained/s2Gv5dev.pth", 48000, []),
    ):
        cfg = {
            "device": "cuda",
            "is_half": True,
            "version": ver,
            "t2s_weights_path": f"{pt_dir}/s1v3.ckpt",
            "vits_weights_path": ckpt,
            "bert_base_path": f"{pt_dir}/chinese-roberta-wwm-ext-large",
            "cnhuhbert_base_path": f"{pt_dir}/chinese-hubert-base",
        }
        tts = TTS(TTS_Config({"custom": cfg}))
        req = {
            "text": "私はアリス、ニート探偵だよ。",
            "text_lang": "all_ja",
            "ref_audio_path": str(ref_wav),
            "aux_ref_audio_paths": aux,
            "prompt_text": "テスト音声です。",
            "prompt_lang": "all_ja",
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": 1.0,
            "top_k": 8,
            "top_p": 0.85,
            "temperature": 0.75,
            "repetition_penalty": 1.35,
            "sample_steps": 4 if ver == "v2ProPlus" else 8,
            "cfg_rate": 1.30 if ver == "v5dev" else 0.0,
            "seed": 42,
        }
        chunks = []
        got_sr = 0
        for s_r, aud in tts.run(req):
            got_sr = int(s_r)
            chunks.append(np.asarray(aud, dtype=np.float32).reshape(-1))
        arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        assert got_sr == exp_sr, f"烟测采样率异常: {ver} got {got_sr} != {exp_sr}"
        assert arr.size > 0 and bool(np.isfinite(arr).all()), f"烟测波形异常: {ver}"
        print(f"[apex-stage1] 端到端推理烟测通过: {ver}, sr={got_sr}, samples={arr.size}", flush=True)
        del tts
        gc.collect()
        torch.cuda.empty_cache()
finally:
    if ref_wav.exists():
        ref_wav.unlink()
"""
print("[apex-stage1] 执行 v2ProPlus(aux_ref) + v5dev 底模端到端推理烟测 ...", flush=True)
run_cmd([str(venv_py), "-c", smoke_code], cwd=str(repo_dir))
print("STAGE_" + "OK:apex_setup", flush=True)
'''


def make_remote_apex_preprocess_script(speaker: str) -> str:
    return f'''
import json, os, shutil, subprocess, tarfile
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
repo_dir = Path("/content/GPT-SoVITS")
venv_py = Path("/content/.venv-gsv/bin/python")
speaker = {speaker!r}

gsv_data = Path("/content/gsv_data")
if gsv_data.exists():
    shutil.rmtree(gsv_data)

with tarfile.open("/content/gsv_apex_dataset.tar.gz", "r:gz") as tf:
    tf.extractall(path="/content")

raw_list = (gsv_data / "gsv.list").read_text(encoding="utf-8").splitlines()
abs_lines = []
for ln in raw_list:
    s = ln.strip()
    if not s:
        continue
    parts = s.split("|", 3)
    if len(parts) != 4:
        continue
    rel_w, spk, lang, txt = parts
    abs_w = str((gsv_data / rel_w).resolve())
    abs_lines.append(f"{{abs_w}}|{{spk}}|{{lang}}|{{txt}}")

abs_list_path = gsv_data / "gsv_abs.list"
abs_list_path.write_text("\\n".join(abs_lines) + "\\n", encoding="utf-8")
print(f"[apex-stage2] 已解压全量标注: {{len(abs_lines)}} 条", flush=True)

opt_dir = repo_dir / "logs" / speaker
if opt_dir.exists():
    shutil.rmtree(opt_dir)
opt_dir.mkdir(parents=True, exist_ok=True)

pt_dir = repo_dir / "GPT_SoVITS" / "pretrained_models"
s2cfg_cand = repo_dir / "GPT_SoVITS" / "configs" / "s2v2ProPlus.json"

env = {{
    **os.environ,
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONPATH": f"{{repo_dir}}:{{repo_dir / 'GPT_SoVITS'}}:{{os.environ.get('PYTHONPATH', '')}}",
    "inp_text": str(abs_list_path),
    "inp_wav_dir": str(gsv_data / "wavs"),
    "exp_name": speaker,
    "i_part": "0",
    "all_parts": "1",
    "opt_dir": str(opt_dir),
    "bert_pretrained_dir": str(pt_dir / "chinese-roberta-wwm-ext-large"),
    "cnhubert_base_dir": str(pt_dir / "chinese-hubert-base"),
    "sv_path": str(pt_dir / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"),
    "pretrained_s2G": str(pt_dir / "v2Pro" / "s2Gv2ProPlus.pth"),
    "s2config_path": str(s2cfg_cand),
    "is_half": "True",
    "version": "v2ProPlus",
}}

def run_prep(rel_script: str):
    print(f"[apex-stage2] 执行 {{rel_script}} ...", flush=True)
    p = subprocess.run([str(venv_py), rel_script], cwd=str(repo_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout[-1500:], flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{{rel_script}} 退出码 {{p.returncode}}")

run_prep("GPT_SoVITS/prepare_datasets/1-get-text.py")
t_part = opt_dir / "2-name2text-0.txt"
t_merged = opt_dir / "2-name2text.txt"
if t_part.is_file():
    shutil.copy2(t_part, t_merged)
assert t_merged.is_file() and t_merged.stat().st_size > 0, "2-name2text.txt 生成失败"

run_prep("GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py")
wav32_dir = opt_dir / "5-wav32k"
assert wav32_dir.is_dir() and any(wav32_dir.iterdir()), "5-wav32k 生成失败"

run_prep("GPT_SoVITS/prepare_datasets/2-get-sv.py")
sv_dir = opt_dir / "7-sv_cn"
assert sv_dir.is_dir() and any(sv_dir.iterdir()), "7-sv_cn 生成失败"

run_prep("GPT_SoVITS/prepare_datasets/3-get-semantic.py")
s_part = opt_dir / "6-name2semantic-0.tsv"
s_merged = opt_dir / "6-name2semantic.tsv"
if s_part.is_file():
    lines = [ln for ln in s_part.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if lines and not lines[0].startswith("item_name\\t"):
        lines.insert(0, "item_name\\tsemantic_audio")
    s_merged.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
assert s_merged.is_file() and s_merged.stat().st_size > 0, "6-name2semantic.tsv 生成失败"

# 构建零额外开销 Elite 子集特征视图
elite_wavs = set(json.loads((gsv_data / "elite_wavs.json").read_text(encoding="utf-8")))
elite_dir = repo_dir / "logs" / f"{{speaker}}_elite"
if elite_dir.exists():
    shutil.rmtree(elite_dir)
elite_dir.mkdir(parents=True, exist_ok=True)
for sub_name in ("3-bert", "4-cnhubert", "5-wav32k", "7-sv_cn"):
    src_sub = opt_dir / sub_name
    if src_sub.exists():
        os.symlink(src_sub, elite_dir / sub_name, target_is_directory=True)

elite_text_lines = [ln for ln in t_merged.read_text(encoding="utf-8").splitlines() if ln.strip() and ln.split("\\t")[0] in elite_wavs]
(elite_dir / "2-name2text.txt").write_text("\\n".join(elite_text_lines) + "\\n", encoding="utf-8")

sem_lines = s_merged.read_text(encoding="utf-8").splitlines()
elite_sem_lines = [sem_lines[0]] + [ln for ln in sem_lines[1:] if ln.strip() and ln.split("\\t")[0] in elite_wavs]
(elite_dir / "6-name2semantic.tsv").write_text("\\n".join(elite_sem_lines) + "\\n", encoding="utf-8")
assert len(elite_text_lines) >= 280 and len(elite_sem_lines) >= 281, f"Elite 视图过滤异常: {{len(elite_text_lines)}}"

print(json.dumps({{
    "full_text": len(t_merged.read_text(encoding="utf-8").splitlines()),
    "elite_text": len(elite_text_lines),
    "elite_sem": len(elite_sem_lines) - 1,
    "wav32k": sum(1 for _ in wav32_dir.glob("*.wav")),
    "sv": sum(1 for _ in sv_dir.glob("*.pt")),
}}), flush=True)
print("STAGE_" + "OK:apex_preprocess", flush=True)
'''


REMOTE_APEX_INFER_SCRIPT = r'''
import gc, json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.path.insert(0, "/content/GPT-SoVITS")
sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS")
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

spec = json.loads(Path("/content/apex_infer_spec.json").read_text(encoding="utf-8"))
pt_dir = "/content/GPT-SoVITS/GPT_SoVITS/pretrained_models"
refs_map = spec["refs_map"]
emo_route = spec["emotion_route"]
all_ref_files = list(refs_map.keys())
all_results = {}

tts_cache = {}
for job in spec["jobs"]:
    label = job["label"]
    ver = job["version_tag"]
    s1_ckpt = job["s1_ckpt"]
    s2_ckpt = job["s2_ckpt"]
    mode = job["ref_mode"]  # single_fixed / fusion_fixed / director_emo
    cache_key = (ver, s1_ckpt, s2_ckpt)

    if cache_key not in tts_cache:
        for k in list(tts_cache.keys()):
            old = tts_cache.pop(k)
            del old
            gc.collect()
            torch.cuda.empty_cache()
        cfg_dict = {
            "device": "cuda",
            "is_half": True,
            "version": ver,
            "t2s_weights_path": s1_ckpt,
            "vits_weights_path": s2_ckpt,
            "bert_base_path": f"{pt_dir}/chinese-roberta-wwm-ext-large",
            "cnhuhbert_base_path": f"{pt_dir}/chinese-hubert-base",
        }
        tts_cfg = TTS_Config({"custom": cfg_dict})
        assert tts_cfg.version == ver, f"版本未生效: {tts_cfg.version} != {ver}"
        assert tts_cfg.t2s_weights_path == s1_ckpt
        assert tts_cfg.vits_weights_path == s2_ckpt
        tts_cache[cache_key] = TTS(tts_cfg)
    tts = tts_cache[cache_key]

    out_sub = Path("/content/gsv_apex_deliverables/samples") / label
    out_sub.mkdir(parents=True, exist_ok=True)
    rows = []
    for fname, txt in spec["prompts"]:
        if mode == "director_emo":
            main_ref_name = emo_route.get(fname, job["fixed_ref"])
        else:
            main_ref_name = job["fixed_ref"]
        main_ref = refs_map[main_ref_name]
        if mode == "single_fixed" or ver == "v5dev":
            aux_paths = []
        else:
            aux_paths = [refs_map[rn]["path"] for rn in all_ref_files if rn != main_ref_name]

        req = {
            "text": txt,
            "text_lang": "all_ja",
            "ref_audio_path": main_ref["path"],
            "aux_ref_audio_paths": aux_paths,
            "prompt_text": main_ref["text"],
            "prompt_lang": "all_ja",
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": 1.0,
            "top_k": int(job.get("top_k", 8)),
            "top_p": float(job.get("top_p", 0.85)),
            "temperature": float(job.get("temperature", 0.75)),
            "repetition_penalty": float(job.get("repetition_penalty", 1.35)),
            "sample_steps": 32 if ver == "v5dev" else 8,
            "cfg_rate": 1.30 if ver == "v5dev" else 0.0,
            "seed": 42,
        }
        sr = 48000 if ver == "v5dev" else 32000
        chunks = []
        for s_r, aud in tts.run(req):
            sr = int(s_r)
            chunks.append(np.asarray(aud, dtype=np.float32).reshape(-1))
        arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if arr.size and float(np.max(np.abs(arr))) > 1.5:
            arr = arr / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        dur = round(len(arr) / float(sr), 3) if sr else 0.0
        assert dur >= 0.5 and rms >= 1e-4 and np.isfinite(rms), f"推理异常: {label}/{fname} dur={dur}, rms={rms}"
        sf.write(str(out_sub / fname), arr, sr, subtype="PCM_16")
        rows.append({
            "file": fname,
            "text": txt,
            "sample_rate": sr,
            "duration_sec": dur,
            "rms": round(rms, 5),
            "main_ref": main_ref_name,
            "aux_count": len(aux_paths),
        })
    (out_sub / "prompts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    all_results[label] = rows
    print(f"[apex-infer] 合成完成: {label} ({len(rows)} 句, sr={rows[0]['sample_rate']}, mode={mode})", flush=True)

for k in list(tts_cache.keys()):
    del tts_cache[k]
gc.collect()
torch.cuda.empty_cache()

Path("/content/gsv_apex_deliverables/samples/all_prompts.json").write_text(
    json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
)
'''


def make_remote_apex_train_infer_script(speaker: str) -> str:
    prompts_literal = json.dumps([list(x) for x in STANDARD_EVAL_PROMPTS], ensure_ascii=False)
    emo_route = {
        "sample_01_greeting.wav": "ref_03_casual_request.wav",
        "sample_02_deduction.wav": "ref_02_reasoning_deploy.wav",
        "sample_03_tsukkomi.wav": "ref_05_scold_tsukkomi.wav",
        "sample_04_drpepper.wav": "ref_03_casual_request.wav",
        "sample_05_creed.wav": "ref_04_firm_creed.wav",
        "sample_06_long_logic.wav": "ref_02_reasoning_deploy.wav",
        "sample_07_scold.wav": "ref_05_scold_tsukkomi.wav",
        "sample_08_whisper_calm.wav": "ref_06_deep_monologue.wav",
    }
    emo_literal = json.dumps(emo_route, ensure_ascii=False)
    return f'''
import json, os, re, shutil, subprocess, tarfile, time, yaml
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
repo_dir = Path("/content/GPT-SoVITS")
venv_py = Path("/content/.venv-gsv/bin/python")
speaker = {speaker!r}
prompts = {prompts_literal}
emo_route = {emo_literal}
opt_full = repo_dir / "logs" / speaker
opt_elite = repo_dir / "logs" / f"{{speaker}}_elite"
pt_dir = repo_dir / "GPT_SoVITS" / "pretrained_models"
v5_lora_supported = json.loads(Path("/content/v5_lora_supported.json").read_text(encoding="utf-8")).get("supported", False)

env = {{
    **os.environ,
    "MPLBACKEND": "Agg",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONPATH": f"{{repo_dir}}:{{repo_dir / 'GPT_SoVITS'}}:{{os.environ.get('PYTHONPATH', '')}}",
}}

def run_train(cmd, tag):
    import threading
    t0 = time.time()
    print(f"[{{tag}}] 启动: {{' '.join(cmd)}}", flush=True)
    done = threading.Event()
    def _hb():
        while not done.wait(20.0):
            print(f"[{{tag}}-hb] 运行中 ({{round(time.time()-t0)}}s) ...", flush=True)
    threading.Thread(target=_hb, daemon=True).start()
    p = subprocess.Popen(cmd, cwd=str(repo_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    assert p.stdout is not None
    for ln in p.stdout:
        s = ln.rstrip()
        if s:
            lines.append(s)
            if len(lines) <= 12 or any(k in s for k in ("Epoch", "epoch", "loss", "Saving", "saving", "top_3_acc", "lr_epoch", "apex-infer", "合成完成", "Error", "Traceback")):
                print(s, flush=True)
    ret = p.wait()
    done.set()
    dt = round(time.time() - t0, 2)
    if ret != 0:
        print("\\n".join(lines[-80:]), flush=True)
        raise RuntimeError(f"{{tag}} 失败: code={{ret}}")
    print(f"[{{tag}}] 完成 (耗时 {{dt}}s)", flush=True)
    return dt, lines

def _epoch_num(p: Path) -> int:
    m = re.search(r"[-_]e(\\d+)", p.name)
    return int(m.group(1)) if m else 0

deliver_dir = Path("/content/gsv_apex_deliverables")
if deliver_dir.exists():
    shutil.rmtree(deliver_dir)
for sub in ("weights/s1_std", "weights/s1_dpo", "weights/v2ProPlus_full", "weights/v2ProPlus_elite", "weights/v5dev", "samples"):
    (deliver_dir / sub).mkdir(parents=True, exist_ok=True)
shutil.copytree(Path("/content/gsv_data/refs"), deliver_dir / "refs")

train_logs = {{}}

# ---------- Stage 3A: S1 标准优化版 (bs=4, 24ep ≈ 648真实步, 短warmup=150) ----------
s1_cfg_tpl = repo_dir / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"
def run_s1_variant(tag: str, exp_name: str, out_sub: str, save_sub: str, epochs: int, save_every: int, if_dpo: bool):
    w_dir = repo_dir / f"GPT_weights_{{tag}}"
    if w_dir.exists():
        shutil.rmtree(w_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    log_dir = opt_full / out_sub
    if log_dir.exists():
        shutil.rmtree(log_dir)
    cfg = yaml.safe_load(s1_cfg_tpl.read_text(encoding="utf-8"))
    cfg["output_dir"] = str(log_dir)
    cfg["train"]["epochs"] = int(epochs)
    cfg["train"]["batch_size"] = 4
    cfg["train"]["save_every_n_epoch"] = int(save_every)
    cfg["train"]["if_save_latest"] = True
    cfg["train"]["if_save_every_weights"] = True
    cfg["train"]["if_dpo"] = bool(if_dpo)
    cfg["train"]["half_weights_save_dir"] = str(w_dir)
    cfg["train"]["exp_name"] = exp_name
    cfg["optimizer"]["lr"] = 0.01
    cfg["optimizer"]["warmup_steps"] = 150
    cfg["optimizer"]["decay_steps"] = 1000
    cfg["train_semantic_path"] = str(opt_full / "6-name2semantic.tsv")
    cfg["train_phoneme_path"] = str(opt_full / "2-name2text.txt")
    cfg["pretrained_s1"] = str(pt_dir / "s1v3.ckpt")
    ypath = Path(f"/content/tmp_{{tag}}.yaml")
    ypath.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    sec, lns = run_train([str(venv_py), "GPT_SoVITS/s1_train.py", "--config_file", str(ypath)], tag)
    train_logs[tag] = lns[-120:]
    ckpts = sorted(w_dir.glob(f"{{exp_name}}*.ckpt"), key=_epoch_num)
    assert ckpts, f"{{tag}} 未产出 ckpt"
    out_map = {{}}
    for ck in ckpts:
        ep = _epoch_num(ck)
        dst = deliver_dir / "weights" / save_sub / ck.name
        shutil.copy2(ck, dst)
        out_map[ep] = str(dst)
    print(f"[{{tag}}] 产出 S1 权重: {{sorted(out_map.keys())}}", flush=True)
    return sec, out_map

s1_std_sec, s1_std_map = run_s1_variant("s1_std", f"{{speaker}}_s1std", "logs_s1_std", "s1_std", epochs=24, save_every=8, if_dpo=False)

# ---------- Stage 3B: S1 DPO 偏好对齐版 (if_dpo=True, bs=4, 16ep ≈ 432真实步) ----------
s1_dpo_sec, s1_dpo_map = 0.0, {{}}
try:
    s1_dpo_sec, s1_dpo_map = run_s1_variant("s1_dpo", f"{{speaker}}_s1dpo", "logs_s1_dpo", "s1_dpo", epochs=16, save_every=8, if_dpo=True)
except Exception as exc:
    print(f"[s1_dpo-warn] DPO 训练出现异常，自动跳过并继续使用 s1_std: {{exc}}", flush=True)
    train_logs["s1_dpo_error"] = str(exc)

# ---------- Stage 4: S2 训练 (v2ProPlus Full vs Elite, 以及 v5dev 48kHz) ----------
def run_s2_v2pp(tag: str, exp_name: str, data_dir: Path, save_sub: str, epochs: int = 16, save_every: int = 4, bs: int = 8):
    w_dir = repo_dir / f"SoVITS_weights_{{tag}}"
    if w_dir.exists():
        shutil.rmtree(w_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    log_sub = data_dir / "logs_s2_v2ProPlus"
    if log_sub.exists():
        shutil.rmtree(log_sub)
    log_sub.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((repo_dir / "GPT_SoVITS" / "configs" / "s2v2ProPlus.json").read_text(encoding="utf-8"))
    cfg["train"]["epochs"] = int(epochs)
    cfg["train"]["batch_size"] = int(bs)
    cfg["train"]["save_every_epoch"] = int(save_every)
    cfg["train"]["if_save_latest"] = True
    cfg["train"]["if_save_every_weights"] = True
    cfg["train"]["gpu_numbers"] = "0"
    cfg["train"]["pretrained_s2G"] = str(pt_dir / "v2Pro" / "s2Gv2ProPlus.pth")
    cfg["train"]["pretrained_s2D"] = str(pt_dir / "v2Pro" / "s2Dv2ProPlus.pth")
    cfg["data"]["exp_dir"] = str(data_dir)
    cfg["model"]["version"] = "v2ProPlus"
    cfg["s2_ckpt_dir"] = str(data_dir)
    cfg["save_weight_dir"] = str(w_dir)
    cfg["name"] = exp_name
    cfg["version"] = "v2ProPlus"
    jpath = Path(f"/content/tmp_{{tag}}.json")
    jpath.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    sec, lns = run_train([str(venv_py), "GPT_SoVITS/s2_train.py", "--config", str(jpath)], tag)
    train_logs[tag] = lns[-120:]
    pths = sorted(w_dir.glob(f"{{exp_name}}*.pth"), key=_epoch_num)
    assert pths, f"{{tag}} 未产出 .pth"
    out_map = {{}}
    for pth in pths:
        ep = _epoch_num(pth)
        if ep in (8, 12, 16) or pth == pths[-1]:
            dst = deliver_dir / "weights" / save_sub / pth.name
            shutil.copy2(pth, dst)
            out_map[ep] = str(dst)
    print(f"[{{tag}}] 产出 S2 权重: {{sorted(out_map.keys())}}", flush=True)
    return sec, out_map

v2pp_full_sec, v2pp_full_map = run_s2_v2pp("v2pp_full", f"{{speaker}}_full", opt_full, "v2ProPlus_full", epochs=16, save_every=4, bs=8)
v2pp_elite_sec, v2pp_elite_map = run_s2_v2pp("v2pp_elite", f"{{speaker}}_elite", opt_elite, "v2ProPlus_elite", epochs=16, save_every=4, bs=8)

v5dev_sec, v5dev_ckpt = 0.0, str(pt_dir / "gsv-v5-pretrained" / "s2Gv5dev.pth")
v5dev_is_tuned = False
if v5_lora_supported:
    try:
        w_dir = repo_dir / "SoVITS_weights_v5dev"
        if w_dir.exists():
            shutil.rmtree(w_dir)
        w_dir.mkdir(parents=True, exist_ok=True)
        (opt_elite / "logs_s2_v5dev").mkdir(parents=True, exist_ok=True)
        cfg = json.loads((repo_dir / "GPT_SoVITS" / "configs" / "s2.json").read_text(encoding="utf-8"))
        cfg["train"]["epochs"] = 6
        cfg["train"]["batch_size"] = 8
        cfg["train"]["save_every_epoch"] = 3
        cfg["train"]["if_save_latest"] = True
        cfg["train"]["if_save_every_weights"] = True
        cfg["train"]["gpu_numbers"] = "0"
        cfg["train"]["grad_ckpt"] = False
        cfg["train"]["lora_rank"] = "32"
        cfg["train"]["pretrained_s2G"] = str(pt_dir / "gsv-v5-pretrained" / "s2Gv5dev.pth")
        cfg["train"]["pretrained_s2D"] = ""
        cfg["data"]["exp_dir"] = str(opt_elite)
        cfg["model"]["version"] = "v5dev"
        cfg["s2_ckpt_dir"] = str(opt_elite)
        cfg["save_weight_dir"] = str(w_dir)
        cfg["name"] = f"{{speaker}}_v5dev"
        cfg["version"] = "v5dev"
        jpath = Path("/content/tmp_v5dev.json")
        jpath.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        v5dev_sec, lns = run_train([str(venv_py), "GPT_SoVITS/s2_train_v3_lora.py", "--config", str(jpath)], "gsv-v5dev")
        train_logs["v5dev"] = lns[-120:]
        pths = sorted(w_dir.glob(f"{{speaker}}_v5dev*.pth"), key=_epoch_num)
        if pths:
            dst = deliver_dir / "weights" / "v5dev" / pths[-1].name
            shutil.copy2(pths[-1], dst)
            v5dev_ckpt = str(dst)
            v5dev_is_tuned = True
            print(f"[gsv-v5dev] LoRA 微调成功: {{dst.name}}", flush=True)
    except Exception as exc:
        print(f"[gsv-v5dev-warn] v5dev LoRA 训练异常，回退零样本直推: {{exc}}", flush=True)
        train_logs["v5dev_error"] = str(exc)

# ---------- Stage 5: 组织完整消融对比推理矩阵 ----------
refs_meta = json.loads((Path("/content/gsv_data/refs/refs.json")).read_text(encoding="utf-8"))
refs_map = {{}}
for item in refs_meta:
    refs_map[item["ref_file"]] = {{
        "path": str((Path("/content/gsv_data/refs") / item["ref_file"]).resolve()),
        "text": item["text"],
        "score": item["score"],
    }}

s1_16 = s1_std_map.get(16) or s1_std_map[max(s1_std_map)]
s1_24 = s1_std_map.get(24) or s1_std_map[max(s1_std_map)]
full_12 = v2pp_full_map.get(12) or v2pp_full_map[max(v2pp_full_map)]
full_16 = v2pp_full_map.get(16) or v2pp_full_map[max(v2pp_full_map)]
elite_12 = v2pp_elite_map.get(12) or v2pp_elite_map[max(v2pp_elite_map)]
elite_16 = v2pp_elite_map.get(16) or v2pp_elite_map[max(v2pp_elite_map)]

fixed_ref = "ref_05_scold_tsukkomi.wav"
jobs = [
    {{"label": "apex_s1std24_full12_fusion", "version_tag": "v2ProPlus", "s1_ckpt": s1_24, "s2_ckpt": full_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref}},
    {{"label": "apex_s1std24_full16_fusion", "version_tag": "v2ProPlus", "s1_ckpt": s1_24, "s2_ckpt": full_16, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref}},
    {{"label": "apex_s1std24_elite12_single", "version_tag": "v2ProPlus", "s1_ckpt": s1_24, "s2_ckpt": elite_12, "ref_mode": "single_fixed", "fixed_ref": fixed_ref}},
    {{"label": "apex_s1std24_elite12_fusion", "version_tag": "v2ProPlus", "s1_ckpt": s1_24, "s2_ckpt": elite_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref}},
    {{"label": "apex_s1std24_elite16_fusion", "version_tag": "v2ProPlus", "s1_ckpt": s1_24, "s2_ckpt": elite_16, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref}},
    {{"label": "apex_s1std16_elite12_fusion", "version_tag": "v2ProPlus", "s1_ckpt": s1_16, "s2_ckpt": elite_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref}},
    {{"label": "apex_s1std24_elite12_director", "version_tag": "v2ProPlus", "s1_ckpt": s1_24, "s2_ckpt": elite_12, "ref_mode": "director_emo", "fixed_ref": fixed_ref}},
    {{"label": "apex_s1std24_full12_director", "version_tag": "v2ProPlus", "s1_ckpt": s1_24, "s2_ckpt": full_12, "ref_mode": "director_emo", "fixed_ref": fixed_ref}},
]
if s1_dpo_map:
    s1_dpo_best = s1_dpo_map.get(16) or s1_dpo_map[max(s1_dpo_map)]
    jobs.extend([
        {{"label": "apex_s1dpo16_elite12_fusion", "version_tag": "v2ProPlus", "s1_ckpt": s1_dpo_best, "s2_ckpt": elite_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref}},
        {{"label": "apex_s1dpo16_full12_fusion", "version_tag": "v2ProPlus", "s1_ckpt": s1_dpo_best, "s2_ckpt": full_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref}},
        {{"label": "apex_s1dpo16_elite12_director", "version_tag": "v2ProPlus", "s1_ckpt": s1_dpo_best, "s2_ckpt": elite_12, "ref_mode": "director_emo", "fixed_ref": fixed_ref}},
    ])
jobs.append({{"label": "apex_v5dev_48k", "version_tag": "v5dev", "s1_ckpt": s1_24, "s2_ckpt": v5dev_ckpt, "ref_mode": "director_emo", "fixed_ref": fixed_ref}})

Path("/content/apex_infer_spec.json").write_text(json.dumps({{
    "prompts": prompts,
    "refs_map": refs_map,
    "emotion_route": emo_route,
    "jobs": jobs,
}}, ensure_ascii=False, indent=2), encoding="utf-8")
Path("/content/run_apex_infer.py").write_text({REMOTE_APEX_INFER_SCRIPT!r}, encoding="utf-8")

run_train([str(venv_py), "/content/run_apex_infer.py"], "apex-infer")

summary = {{
    "speaker": speaker,
    "s1_std": {{"train_sec": s1_std_sec, "weights": {{str(k): Path(v).name for k, v in s1_std_map.items()}}}},
    "s1_dpo": {{"train_sec": s1_dpo_sec, "weights": {{str(k): Path(v).name for k, v in s1_dpo_map.items()}}}},
    "v2ProPlus_full": {{"train_sec": v2pp_full_sec, "weights": {{str(k): Path(v).name for k, v in v2pp_full_map.items()}}}},
    "v2ProPlus_elite": {{"train_sec": v2pp_elite_sec, "weights": {{str(k): Path(v).name for k, v in v2pp_elite_map.items()}}}},
    "v5dev": {{"lora_tuned": v5dev_is_tuned, "train_sec": v5dev_sec, "ckpt": Path(v5dev_ckpt).name}},
    "infer_jobs": [j["label"] for j in jobs],
}}
(deliver_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
(deliver_dir / "train_tail.log").write_text(json.dumps(train_logs, ensure_ascii=False, indent=2), encoding="utf-8")

tar_out = Path("/content/gsv_apex_deliverables.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    for item in deliver_dir.iterdir():
        tf.add(item, arcname=item.name)

print(json.dumps({{"stage": "apex_all_done", **summary}}, ensure_ascii=False), flush=True)
print("STAGE_" + "OK:apex_train_infer", flush=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Google Colab 上运行 V4.5 Apex 多维进化双训实验")
    parser.add_argument(
        "--dataset-tar",
        type=Path,
        default=ROOT_DIR / "runs" / "v4_gptsovits_apex" / "dataset" / "gsv_apex_dataset.tar.gz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "runs" / "v4_gptsovits_apex" / "artifacts",
    )
    parser.add_argument("--speaker", type=str, default="shionji_yuko")
    parser.add_argument("--gpu", type=str, default="L4", choices=["T4", "L4", "A100", "G4"])
    parser.add_argument("--session", type=str, default="yuko-gsv-apex")
    parser.add_argument(
        "--harvest-session-file",
        type=Path,
        default=None,
        help="接管已完成远端训练的会话配置文件，校验打包后下载产物并立即销毁云端实例",
    )
    args = parser.parse_args()

    if not args.harvest_session_file and not args.dataset_tar.is_file():
        raise FileNotFoundError(f"未找到 Apex 训练数据包：{args.dataset_tar}")

    colab_bin = find_colab_bin()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yuko-colab-apex-") as scratch_str:
        scratch = Path(scratch_str)
        cfg_file = scratch / "sessions.json"
        initial_endpoints = _list_active_endpoints(colab_bin)
        target_endpoint: str | None = None

        print("=== [0/5] 检查 Colab 账户与初始算力余额 ===", flush=True)
        run_colab_cmd(colab_bin, cfg_file, ["whoami"])
        run_colab_cmd(colab_bin, cfg_file, ["usage"])

        t_start = time.time()
        try:
            if args.harvest_session_file:
                if not args.harvest_session_file.is_file():
                    raise FileNotFoundError(f"未找到会话备份文件：{args.harvest_session_file}")
                raw_sess = json.loads(args.harvest_session_file.read_text(encoding="utf-8"))
                for v in raw_sess.values():
                    if isinstance(v, dict):
                        v["running"] = None
                cfg_file.write_text(json.dumps(raw_sess, ensure_ascii=False, indent=2), encoding="utf-8")
                initial_endpoints = set()
                target_endpoint = _read_session_endpoint(cfg_file, args.session)
                print(f"\n=== [接管收割] 已载入现存会话 {args.session} (endpoint={target_endpoint})，开始校验远端压缩包 ===", flush=True)
                run_colab_cmd(colab_bin, cfg_file, ["status", "-s", args.session], timeout=60, idle_timeout=45)
                harvest_py = scratch / "apex_harvest_check.py"
                harvest_py.write_text(
                    "import json, tarfile\n"
                    "from pathlib import Path\n"
                    "deliver = Path('/content/gsv_apex_deliverables')\n"
                    "tar_out = Path('/content/gsv_apex_deliverables.tar.gz')\n"
                    "assert (deliver / 'samples' / 'all_prompts.json').is_file(), '缺少 all_prompts.json'\n"
                    "assert (deliver / 'weights').is_dir(), '缺少 weights 目录'\n"
                    "need_repack = not tar_out.is_file()\n"
                    "names = []\n"
                    "if not need_repack:\n"
                    "    try:\n"
                    "        with tarfile.open(tar_out, 'r:gz') as tf:\n"
                    "            names = tf.getnames()\n"
                    "        if 'samples/all_prompts.json' not in names:\n"
                    "            need_repack = True\n"
                    "    except Exception as exc:\n"
                    "        print('现有压缩包校验异常，准备重打包:', exc, flush=True)\n"
                    "        need_repack = True\n"
                    "if need_repack:\n"
                    "    print('正在从 /content/gsv_apex_deliverables 重新打包 ...', flush=True)\n"
                    "    with tarfile.open(tar_out, 'w:gz') as tf:\n"
                    "        for item in deliver.iterdir():\n"
                    "            tf.add(item, arcname=item.name)\n"
                    "    with tarfile.open(tar_out, 'r:gz') as tf:\n"
                    "        names = tf.getnames()\n"
                    "print(json.dumps({'tar_members': len(names), 'tar_mb': round(tar_out.stat().st_size/1048576, 2)}), flush=True)\n"
                    "print('STAGE_' + 'OK:apex_harvest_ready', flush=True)\n",
                    encoding="utf-8",
                )
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "300", "-s", args.session, "-f", str(harvest_py)],
                    expect_marker="STAGE_OK:apex_harvest_ready",
                    timeout=600,
                    idle_timeout=180,
                    retries=2,
                    session_for_retry=args.session,
                )
            else:
                print(f"\n=== [1/5] 分配云端 GPU 实例 (--gpu {args.gpu}, session={args.session}) ===", flush=True)
                run_colab_cmd(colab_bin, cfg_file, ["new", "-s", args.session, "--gpu", args.gpu], timeout=450, idle_timeout=240)
                target_endpoint = _read_session_endpoint(cfg_file, args.session) or target_endpoint
                run_colab_cmd(colab_bin, cfg_file, ["status", "-s", args.session], timeout=60, idle_timeout=45)

                print(f"\n=== [2/5] 上传 Apex 数据包 ({round(args.dataset_tar.stat().st_size / 1048576, 2)} MB) 并构建依赖与烟测 ===", flush=True)
                chunked_upload(
                    colab_bin,
                    cfg_file,
                    args.session,
                    args.dataset_tar.resolve(),
                    "/content/gsv_apex_dataset.tar.gz",
                    scratch,
                )
                s1 = scratch / "apex_stage1_setup.py"
                s1.write_text(REMOTE_APEX_STAGE1_SETUP, encoding="utf-8")
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "1200", "-s", args.session, "-f", str(s1)],
                    expect_marker="STAGE_OK:apex_setup",
                    timeout=2400,
                    idle_timeout=240,
                    retries=2,
                    session_for_retry=args.session,
                )

                print("\n=== [3/5] 执行特征预处理与构建 Elite 320 子集视图 ===", flush=True)
                s2 = scratch / "apex_stage2_preprocess.py"
                s2.write_text(make_remote_apex_preprocess_script(args.speaker), encoding="utf-8")
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "900", "-s", args.session, "-f", str(s2)],
                    expect_marker="STAGE_OK:apex_preprocess",
                    timeout=1800,
                    idle_timeout=180,
                    retries=2,
                    session_for_retry=args.session,
                )

                print("\n=== [4/5] 启动 S1 (Std+DPO) + S2 (Full/Elite/v5dev) 与多路组合推理 ===", flush=True)
                s3 = scratch / "apex_stage3_train_infer.py"
                s3.write_text(make_remote_apex_train_infer_script(args.speaker), encoding="utf-8")
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "3600", "-s", args.session, "-f", str(s3)],
                    expect_marker="STAGE_OK:apex_train_infer",
                    timeout=7200,
                    idle_timeout=240,
                    retries=2,
                    session_for_retry=args.session,
                )

            print("\n=== [5/5] 回传全部 Apex 权重与多维对比试听样本 ===", flush=True)
            dl_tar = scratch / "gsv_apex_deliverables.tar.gz"
            chunked_download(
                colab_bin,
                cfg_file,
                args.session,
                "/content/gsv_apex_deliverables.tar.gz",
                dl_tar,
                scratch,
            )
            with tarfile.open(dl_tar, "r:gz") as tf:
                members = tf.getmembers()
                for m in members:
                    m.mode = None
                tf.extractall(path=str(args.out_dir.resolve()), members=members)
            if os.name == "nt":
                subprocess.run(["icacls", str(args.out_dir.resolve()), "/inheritance:e", "/t"], check=False)
            print(f"V4.5 Apex 产物已完整解压至: {args.out_dir.resolve()}", flush=True)
        finally:
            print("\n=== [安全收尾] 正在销毁并释放 Colab 实例 ===", flush=True)
            target_endpoint = _read_session_endpoint(cfg_file, args.session) or target_endpoint
            run_colab_cmd(colab_bin, cfg_file, ["stop", "-s", args.session], check=False, timeout=90, idle_timeout=45)
            force_unassign_fallback(colab_bin, target_endpoint, ignore_endpoints=initial_endpoints)
            run_colab_cmd(colab_bin, cfg_file, ["sessions"], check=False, timeout=45, idle_timeout=30)
            run_colab_cmd(colab_bin, cfg_file, ["usage"], check=False, timeout=45, idle_timeout=30)
            print(f"云端会话总存活时长: {round(time.time() - t_start, 1)} 秒", flush=True)


if __name__ == "__main__":
    main()
