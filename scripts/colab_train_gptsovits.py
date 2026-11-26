# -*- coding: utf-8 -*-
"""通过 Google Colab CLI 在 G4 (Blackwell) 上全自动同机双训 GPT-SoVITS (v2ProPlus + v4)。

特点：
1. 共享特征预处理（1-get-text / 2-get-hubert-wav32k / 2-get-sv / 3-get-semantic）与 s1 GPT 微调，
   在同一实例内先后完成 v2ProPlus（32kHz 全参）与 v4（48kHz LoRA）训练与 8 句同题推理校验。
2. 强制 PyTorch 2.7.1+cu128（支持 G4 Blackwell sm_120）及 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1。
3. 全程包裹 try...finally，异常或完成后立即双重释放 Colab 实例，严防计算单元泄漏。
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


REMOTE_GSV_STAGE1_SETUP = r'''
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
            print("[gsv-stage1-hb] 命令执行中 ...", flush=True)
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
    print(f"[gsv-stage1] 宿主机 GPU: {smi}", flush=True)
except Exception as exc:
    print(f"[gsv-stage1] nvidia-smi 警告: {exc}", flush=True)

if not shutil.which("cmake") or not shutil.which("ffmpeg"):
    print("[gsv-stage1] 正在补充系统编译/音频工具 (cmake, ffmpeg, libsndfile1) ...", flush=True)
    subprocess.run("apt-get update -qq && apt-get install -y -qq cmake build-essential ffmpeg libsndfile1", shell=True, check=False)

if not shutil.which("uv"):
    subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, check=True)

repo_dir = Path("/content/GPT-SoVITS")
if not repo_dir.exists():
    print("[gsv-stage1] 正在克隆 RVC-Boss/GPT-SoVITS ...", flush=True)
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git", str(repo_dir)])

venv_dir = Path("/content/.venv-gsv")
venv_py = venv_dir / "bin" / "python"
if not venv_py.is_file():
    print("[gsv-stage1] 正在通过 uv 创建 Python 3.11 隔离环境 (/content/.venv-gsv) ...", flush=True)
    run_cmd(["uv", "python", "install", "3.11"])
    run_cmd(["uv", "venv", "--python", "3.11", str(venv_dir)])

pin_path = Path("/content/gsv_torch_pin.txt")
pin_path.write_text(
    "torch==2.7.1\ntorchaudio==2.7.1\ntorchvision==0.22.1\nnumpy<2.0\n",
    encoding="utf-8",
)

print("[gsv-stage1] 安装 PyTorch 2.7.1+cu128 (兼容 Blackwell G4 sm_120) ...", flush=True)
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

print("[gsv-stage1] 正在安装 GPT-SoVITS 依赖栈 (constraint 锁定 PyTorch 2.7.1+cu128) ...", flush=True)
run_cmd([
    "uv", "pip", "install", "--python", str(venv_py),
    "-c", str(pin_path),
    "-r", str(req_file),
    "--extra-index-url", "https://download.pytorch.org/whl/cu128",
    "--index-strategy", "unsafe-best-match",
    "--no-progress",
])

# 校验 Blackwell CUDA Kernel、pyopenjtalk 日语前端与 gradio/resampy/tools.my_utils 导入
gpu_probe = run_cmd([
    str(venv_py), "-c",
    "import json, sys, torch, pyopenjtalk, gradio, gradio_client, resampy; "
    "sys.path.insert(0, '/content/GPT-SoVITS'); "
    "from tools.my_utils import clean_path; "
    "assert torch.cuda.is_available(), 'CUDA unavailable'; "
    "a = torch.randn(64, 64, device='cuda'); b = torch.randn(64, 64, device='cuda'); c = torch.matmul(a, b); torch.cuda.synchronize(); "
    "kana = pyopenjtalk.g2p('私はアリス、ニート探偵だよ。', kana=True); "
    "print(json.dumps({'gpu': torch.cuda.get_device_name(0), 'cap': list(torch.cuda.get_device_capability(0)), "
    "'vram_gb': round(torch.cuda.get_device_properties(0).total_memory/(1024**3), 2), 'torch': torch.__version__, "
    "'gradio': gradio.__version__, 'matmul_ok': bool(c.isfinite().all()), 'kana_sample': kana}, ensure_ascii=False))"
]).strip().splitlines()[-1]
print(f"[gsv-stage1] 环境与 Blackwell CUDA 校验通过: {gpu_probe}", flush=True)

# 从 HuggingFace lj1995/GPT-SoVITS 拉取预训练底模与中/日语编码器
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
    "gsv-v4-pretrained/*",
    "gsv-v2final-pretrained/*",
]
print("[gsv-stage1] 开始从 lj1995/GPT-SoVITS 下载底模权重 ...", flush=True)
snapshot_download(repo_id="lj1995/GPT-SoVITS", allow_patterns=patterns, local_dir=str(pt_dir))
required = [
    pt_dir / "s1v3.ckpt",
    pt_dir / "v2Pro" / "s2Gv2ProPlus.pth",
    pt_dir / "v2Pro" / "s2Dv2ProPlus.pth",
    pt_dir / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt",
    pt_dir / "gsv-v4-pretrained" / "s2Gv4.pth",
    pt_dir / "gsv-v4-pretrained" / "vocoder.pth",
]
for req in required:
    assert req.is_file(), f"缺少预训练底模: {req}"
assert (pt_dir / "fast_langdetect").is_dir(), "fast_langdetect 缓存目录未就绪"
import fast_langdetect  # noqa: F401
print("[gsv-stage1] 全部核心底模校验完毕:", len(required))
"""
run_cmd([str(venv_py), "-c", dl_code], cwd=str(repo_dir))

smoke_code = r"""
import gc, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.path.insert(0, "/content/GPT-SoVITS")
sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS")
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

pt_dir = "/content/GPT-SoVITS/GPT_SoVITS/pretrained_models"
sr_ref = 32000
t = np.linspace(0.0, 4.0, sr_ref * 4, endpoint=False, dtype=np.float32)
wave = 0.08 * np.sin(2.0 * np.pi * 440.0 * t) + 0.02 * np.sin(2.0 * np.pi * 880.0 * t)
ref_wav = Path("/content/_smoke_ref.wav")
sf.write(str(ref_wav), wave, sr_ref, subtype="PCM_16")

try:
    for ver, ckpt, exp_sr in (
        ("v2ProPlus", f"{pt_dir}/v2Pro/s2Gv2ProPlus.pth", 32000),
        ("v4", f"{pt_dir}/gsv-v4-pretrained/s2Gv4.pth", 48000),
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
        chunks = []
        got_sr = 0
        for s_r, aud in tts.run({
            "text": "私はアリス、ニート探偵だよ。",
            "text_lang": "all_ja",
            "ref_audio_path": str(ref_wav),
            "prompt_text": "テスト音声です。",
            "prompt_lang": "all_ja",
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": 1.0,
            "top_k": 15,
            "top_p": 1.0,
            "temperature": 1.0,
            "sample_steps": 4,
        }):
            got_sr = int(s_r)
            chunks.append(np.asarray(aud, dtype=np.float32).reshape(-1))
        arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        assert got_sr == exp_sr, f"烟测采样率异常: {ver} got {got_sr} != {exp_sr}"
        assert arr.size > 0 and bool(np.isfinite(arr).all()), f"烟测波形异常: {ver} size={arr.size}"
        print(f"[gsv-stage1] 端到端推理烟测通过: {ver}, sr={got_sr}, samples={arr.size}", flush=True)
        del tts
        gc.collect()
        torch.cuda.empty_cache()
finally:
    if ref_wav.exists():
        ref_wav.unlink()
"""
print("[gsv-stage1] 执行 v2ProPlus + v4 底模端到端推理烟测 ...", flush=True)
run_cmd([str(venv_py), "-c", smoke_code], cwd=str(repo_dir))
print("STAGE_" + "OK:gsv_setup", flush=True)
'''


def make_remote_gsv_preprocess_script(speaker: str) -> str:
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

with tarfile.open("/content/gsv_dataset.tar.gz", "r:gz") as tf:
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
print(f"[gsv-stage2] 已解压并生成绝对路径标注 list: {{len(abs_lines)}} 条", flush=True)

opt_dir = repo_dir / "logs" / speaker
if opt_dir.exists():
    shutil.rmtree(opt_dir)
opt_dir.mkdir(parents=True, exist_ok=True)

pt_dir = repo_dir / "GPT_SoVITS" / "pretrained_models"
s2cfg_cand = repo_dir / "GPT_SoVITS" / "configs" / "s2v2ProPlus.json"
if not s2cfg_cand.is_file():
    s2cfg_cand = repo_dir / "GPT_SoVITS" / "configs" / "s2.json"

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
    print(f"[gsv-stage2] 执行 {{rel_script}} ...", flush=True)
    p = subprocess.run(
        [str(venv_py), rel_script],
        cwd=str(repo_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(p.stdout[-1500:], flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{{rel_script}} 退出码 {{p.returncode}}")

run_prep("GPT_SoVITS/prepare_datasets/1-get-text.py")
# 合并 2-name2text-0.txt -> 2-name2text.txt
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
assert sv_dir.is_dir() and any(sv_dir.iterdir()), "7-sv_cn 声纹特征生成失败"

run_prep("GPT_SoVITS/prepare_datasets/3-get-semantic.py")
s_part = opt_dir / "6-name2semantic-0.tsv"
s_merged = opt_dir / "6-name2semantic.tsv"
if s_part.is_file():
    lines = [ln for ln in s_part.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if lines and not lines[0].startswith("item_name\\t"):
        lines.insert(0, "item_name\\tsemantic_audio")
    s_merged.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
assert s_merged.is_file() and s_merged.stat().st_size > 0, "6-name2semantic.tsv 生成失败"

print(json.dumps({{
    "name2text_lines": len(t_merged.read_text(encoding="utf-8").splitlines()),
    "wav32k_files": sum(1 for _ in wav32_dir.glob("*.wav")),
    "sv_files": sum(1 for _ in sv_dir.glob("*.pt")),
    "semantic_lines": len(s_merged.read_text(encoding="utf-8").splitlines()) - 1,
}}), flush=True)
print("STAGE_" + "OK:gsv_preprocess", flush=True)
'''


REMOTE_GSV_INFER_SCRIPT = r'''
import json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.path.insert(0, "/content/GPT-SoVITS")
sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS")
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

spec = json.loads(Path("/content/gsv_infer_spec.json").read_text(encoding="utf-8"))
pt_dir = "/content/GPT-SoVITS/GPT_SoVITS/pretrained_models"
all_results = {}

for item in spec["models"]:
    label = item["label"]
    ver = item["version_tag"]
    cfg_dict = {
        "device": "cuda",
        "is_half": True,
        "version": ver,
        "t2s_weights_path": spec["s1_ckpt"],
        "vits_weights_path": item["ckpt"],
        "bert_base_path": f"{pt_dir}/chinese-roberta-wwm-ext-large",
        "cnhuhbert_base_path": f"{pt_dir}/chinese-hubert-base",
    }
    tts_cfg = TTS_Config({"custom": cfg_dict})
    assert tts_cfg.version == ver, f"TTS_Config 版本未生效: {tts_cfg.version} != {ver}"
    assert tts_cfg.t2s_weights_path == spec["s1_ckpt"], f"S1 权重未生效: {tts_cfg.t2s_weights_path}"
    assert tts_cfg.vits_weights_path == item["ckpt"], f"S2 权重未生效: {tts_cfg.vits_weights_path}"
    tts = TTS(tts_cfg)

    out_sub = Path("/content/gsv_deliverables/samples") / label
    out_sub.mkdir(parents=True, exist_ok=True)
    rows = []
    for fname, txt in spec["prompts"]:
        req = {
            "text": txt,
            "text_lang": "all_ja",
            "ref_audio_path": spec["ref_wav"],
            "prompt_text": spec["ref_text"],
            "prompt_lang": "all_ja",
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": 1.0,
            "top_k": 15,
            "top_p": 1.0,
            "temperature": 1.0,
            "sample_steps": 32 if ver == "v4" else 8,
        }
        sr = 48000 if ver == "v4" else 32000
        chunks = []
        for s_r, aud in tts.run(req):
            sr = int(s_r)
            chunks.append(np.asarray(aud, dtype=np.float32).reshape(-1))
        arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if arr.size and float(np.max(np.abs(arr))) > 1.5:
            arr = arr / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        dur = round(len(arr) / float(sr), 3) if sr else 0.0
        assert dur >= 0.6 and rms >= 1e-4 and np.isfinite(rms), f"推理异常: {label}/{fname} dur={dur}, rms={rms}"
        sf.write(str(out_sub / fname), arr, sr, subtype="PCM_16")
        rows.append({"file": fname, "text": txt, "sample_rate": sr, "duration_sec": dur, "rms": round(rms, 5)})
    (out_sub / "prompts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    all_results[label] = rows
    print(f"[gsv-infer] 合成完成: {label} ({len(rows)} 句, sr={rows[0]['sample_rate']})", flush=True)
    import gc, torch
    del tts
    gc.collect()
    torch.cuda.empty_cache()

(Path("/content/gsv_deliverables/samples/all_prompts.json")).write_text(
    json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
)
'''


def make_remote_gsv_train_infer_script(
    speaker: str,
    variants: list[str],
    s1_epochs: int,
    s1_bs: int,
    v2pp_epochs: int,
    v2pp_bs: int,
    v4_epochs: int,
    v4_bs: int,
    v4_lora_rank: int,
) -> str:
    prompts_literal = json.dumps([list(x) for x in STANDARD_EVAL_PROMPTS], ensure_ascii=False)
    variants_literal = json.dumps(variants, ensure_ascii=False)
    return f'''
import json, os, re, shutil, subprocess, tarfile, time, yaml
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
repo_dir = Path("/content/GPT-SoVITS")
venv_py = Path("/content/.venv-gsv/bin/python")
speaker = {speaker!r}
variants = {variants_literal}
prompts = {prompts_literal}
opt_dir = repo_dir / "logs" / speaker
pt_dir = repo_dir / "GPT_SoVITS" / "pretrained_models"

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
    print(f"[{{tag}}] 启动命令: {{' '.join(cmd)}}", flush=True)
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
            if len(lines) <= 15 or any(k in s for k in ("Epoch", "epoch", "loss", "Saving", "ckpt", "pth", "Error", "Traceback")):
                print(s, flush=True)
    ret = p.wait()
    done.set()
    dt = round(time.time() - t0, 2)
    if ret != 0:
        print("\\n".join(lines[-80:]), flush=True)
        raise RuntimeError(f"{{tag}} 失败: code={{ret}}")
    print(f"[{{tag}}] 完成 (耗时 {{dt}}s)", flush=True)
    return dt, lines

# ---------- Stage 3: 训练共享 S1 GPT 语义模型 ----------
s1_out_dir = repo_dir / "GPT_weights_v2ProPlus"
s1_out_dir.mkdir(parents=True, exist_ok=True)
s1_cfg_tpl = repo_dir / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"
s1_cfg = yaml.safe_load(s1_cfg_tpl.read_text(encoding="utf-8"))
s1_cfg["output_dir"] = str(opt_dir / "logs_s1")
s1_cfg["train"]["epochs"] = int({s1_epochs})
s1_cfg["train"]["batch_size"] = int({s1_bs})
s1_cfg["train"]["save_every_n_epoch"] = max(1, min(5, int({s1_epochs}) // 2))
s1_cfg["train"]["if_save_latest"] = True
s1_cfg["train"]["if_save_every_weights"] = True
s1_cfg["train"]["half_weights_save_dir"] = str(s1_out_dir)
s1_cfg["train"]["exp_name"] = speaker
s1_cfg["train_semantic_path"] = str(opt_dir / "6-name2semantic.tsv")
s1_cfg["train_phoneme_path"] = str(opt_dir / "2-name2text.txt")
s1_cfg["pretrained_s1"] = str(pt_dir / "s1v3.ckpt")

s1_tmp_yaml = Path("/content/tmp_s1.yaml")
s1_tmp_yaml.write_text(yaml.safe_dump(s1_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
s1_sec, s1_logs = run_train([str(venv_py), "GPT_SoVITS/s1_train.py", "--config_file", str(s1_tmp_yaml)], "gsv-s1")

def _epoch_num(p: Path) -> int:
    m = re.search(r"[-_]e(\\d+)", p.name)
    return int(m.group(1)) if m else 0

s1_ckpts = sorted(s1_out_dir.glob(f"{{speaker}}*.ckpt"), key=_epoch_num)
if not s1_ckpts:
    s1_ckpts = sorted((opt_dir / "logs_s1").rglob("*.ckpt"), key=lambda p: p.stat().st_mtime)
assert s1_ckpts, "未找到 S1 GPT 训练产出权重"
best_s1 = s1_ckpts[-1]
print(f"[gsv-s1] 选中 S1 权重: {{best_s1.name}} (共 {{len(s1_ckpts)}} 档)", flush=True)

# ---------- Stage 4: 训练 S2 声学模型 (v2ProPlus 全参 & v4 LoRA) ----------
deliver_dir = Path("/content/gsv_deliverables")
if deliver_dir.exists():
    shutil.rmtree(deliver_dir)
(deliver_dir / "weights" / "s1").mkdir(parents=True, exist_ok=True)
(deliver_dir / "samples").mkdir(parents=True, exist_ok=True)
shutil.copy2(best_s1, deliver_dir / "weights" / "s1" / best_s1.name)
shutil.copytree(Path("/content/gsv_data/refs"), deliver_dir / "refs")

refs_meta = json.loads((Path("/content/gsv_data/refs/refs.json")).read_text(encoding="utf-8"))
primary_ref = refs_meta[0]
primary_ref_wav = str((Path("/content/gsv_data/refs") / primary_ref["ref_file"]).resolve())
primary_ref_txt = primary_ref["text"]

trained_s2 = []
train_logs = {{"s1": s1_logs[-120:]}}

if "v2ProPlus" in variants:
    w_dir = repo_dir / "SoVITS_weights_v2ProPlus"
    w_dir.mkdir(parents=True, exist_ok=True)
    (opt_dir / "logs_s2_v2ProPlus").mkdir(parents=True, exist_ok=True)
    tpl_p = repo_dir / "GPT_SoVITS" / "configs" / "s2v2ProPlus.json"
    cfg = json.loads(tpl_p.read_text(encoding="utf-8"))
    cfg["train"]["epochs"] = int({v2pp_epochs})
    cfg["train"]["batch_size"] = int({v2pp_bs})
    cfg["train"]["save_every_epoch"] = max(1, min(4, int({v2pp_epochs}) // 2))
    cfg["train"]["if_save_latest"] = True
    cfg["train"]["if_save_every_weights"] = True
    cfg["train"]["gpu_numbers"] = "0"
    cfg["train"]["pretrained_s2G"] = str(pt_dir / "v2Pro" / "s2Gv2ProPlus.pth")
    cfg["train"]["pretrained_s2D"] = str(pt_dir / "v2Pro" / "s2Dv2ProPlus.pth")
    cfg["data"]["exp_dir"] = str(opt_dir)
    cfg["model"]["version"] = "v2ProPlus"
    cfg["s2_ckpt_dir"] = str(opt_dir)
    cfg["save_weight_dir"] = str(w_dir)
    cfg["name"] = speaker
    cfg["version"] = "v2ProPlus"
    tmp_json = Path("/content/tmp_s2_v2pp.json")
    tmp_json.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    sec, lns = run_train([str(venv_py), "GPT_SoVITS/s2_train.py", "--config", str(tmp_json)], "gsv-v2ProPlus")
    train_logs["v2ProPlus"] = lns[-120:]
    pths = sorted(w_dir.glob(f"{{speaker}}*.pth"), key=_epoch_num)
    assert pths, "v2ProPlus 未生成 .pth 权重"
    out_w_dir = deliver_dir / "weights" / "v2ProPlus"
    out_w_dir.mkdir(parents=True, exist_ok=True)
    for pth in pths[-2:]:
        shutil.copy2(pth, out_w_dir / pth.name)
        trained_s2.append({{"variant": "v2ProPlus", "version_tag": "v2ProPlus", "ckpt": str(out_w_dir / pth.name), "label": f"gsv_v2ProPlus_e{{_epoch_num(pth)}}", "train_sec": sec}})

if "v4" in variants:
    w_dir = repo_dir / "SoVITS_weights_v4"
    w_dir.mkdir(parents=True, exist_ok=True)
    (opt_dir / "logs_s2_v4").mkdir(parents=True, exist_ok=True)
    tpl_p = repo_dir / "GPT_SoVITS" / "configs" / "s2.json"
    cfg = json.loads(tpl_p.read_text(encoding="utf-8"))
    cfg["train"]["epochs"] = int({v4_epochs})
    cfg["train"]["batch_size"] = int({v4_bs})
    cfg["train"]["save_every_epoch"] = max(1, min(2, int({v4_epochs}) // 2))
    cfg["train"]["if_save_latest"] = True
    cfg["train"]["if_save_every_weights"] = True
    cfg["train"]["gpu_numbers"] = "0"
    cfg["train"]["grad_ckpt"] = False
    cfg["train"]["lora_rank"] = str({v4_lora_rank})
    cfg["train"]["pretrained_s2G"] = str(pt_dir / "gsv-v4-pretrained" / "s2Gv4.pth")
    cfg["train"]["pretrained_s2D"] = ""
    cfg["data"]["exp_dir"] = str(opt_dir)
    cfg["model"]["version"] = "v4"
    cfg["s2_ckpt_dir"] = str(opt_dir)
    cfg["save_weight_dir"] = str(w_dir)
    cfg["name"] = speaker
    cfg["version"] = "v4"
    tmp_json = Path("/content/tmp_s2_v4.json")
    tmp_json.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    sec, lns = run_train([str(venv_py), "GPT_SoVITS/s2_train_v3_lora.py", "--config", str(tmp_json)], "gsv-v4")
    train_logs["v4"] = lns[-120:]
    pths = sorted(w_dir.glob(f"{{speaker}}*.pth"), key=_epoch_num)
    assert pths, "v4 LoRA 未生成 .pth 权重"
    out_w_dir = deliver_dir / "weights" / "v4"
    out_w_dir.mkdir(parents=True, exist_ok=True)
    for pth in pths[-2:]:
        shutil.copy2(pth, out_w_dir / pth.name)
        trained_s2.append({{"variant": "v4", "version_tag": "v4", "ckpt": str(out_w_dir / pth.name), "label": f"gsv_v4_e{{_epoch_num(pth)}}", "train_sec": sec}})

# ---------- Stage 5: 统一 8 句推理验证与打包 ----------
Path("/content/gsv_infer_spec.json").write_text(json.dumps({{
    "s1_ckpt": str(deliver_dir / "weights" / "s1" / best_s1.name),
    "models": trained_s2,
    "ref_wav": primary_ref_wav,
    "ref_text": primary_ref_txt,
    "prompts": prompts,
}}, ensure_ascii=False, indent=2), encoding="utf-8")
Path("/content/run_gsv_infer.py").write_text({REMOTE_GSV_INFER_SCRIPT!r}, encoding="utf-8")

p_inf = subprocess.run([str(venv_py), "/content/run_gsv_infer.py"], cwd=str(repo_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(p_inf.stdout[-2500:], flush=True)
if p_inf.returncode != 0:
    raise RuntimeError(f"GPT-SoVITS 云端推理失败: code={{p_inf.returncode}}")

summary = {{
    "speaker": speaker,
    "variants": variants,
    "s1_checkpoint": best_s1.name,
    "s1_train_sec": s1_sec,
    "s2_models": [{{"label": m["label"], "variant": m["variant"], "file": Path(m["ckpt"]).name, "train_sec": m["train_sec"]}} for m in trained_s2],
    "primary_reference": primary_ref,
}}
(deliver_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
(deliver_dir / "train_tail.log").write_text(json.dumps(train_logs, ensure_ascii=False, indent=2), encoding="utf-8")

tar_out = Path("/content/gsv_deliverables.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    for item in deliver_dir.iterdir():
        tf.add(item, arcname=item.name)

print(json.dumps({{"stage": "gsv_all_done", **summary}}, ensure_ascii=False), flush=True)
print("STAGE_" + "OK:gsv_train_infer", flush=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Google Colab G4 上同机双训 GPT-SoVITS (v2ProPlus + v4)")
    parser.add_argument(
        "--dataset-tar",
        type=Path,
        default=ROOT_DIR / "runs" / "v4_gptsovits" / "dataset" / "gsv_dataset.tar.gz",
        help="prepare_sbv2_trial.py --format gptsovits 产出的 gsv_dataset.tar.gz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "runs" / "v4_gptsovits" / "artifacts",
        help="本地接收权重与试听样本的目录",
    )
    parser.add_argument("--speaker", type=str, default="shionji_yuko", help="角色说话人名称")
    parser.add_argument("--gpu", type=str, default="G4", choices=["T4", "L4", "A100", "G4"], help="Colab GPU 型号")
    parser.add_argument("--variants", type=str, default="v2ProPlus,v4", help="逗号分隔的训练版本，默认 v2ProPlus,v4")
    parser.add_argument("--s1-epochs", type=int, default=15, help="S1 GPT 微调轮数")
    parser.add_argument("--s1-batch-size", type=int, default=16, help="S1 GPT 批大小")
    parser.add_argument("--v2pp-epochs", type=int, default=8, help="v2ProPlus S2 全参轮数")
    parser.add_argument("--v2pp-batch-size", type=int, default=16, help="v2ProPlus S2 批大小")
    parser.add_argument("--v4-epochs", type=int, default=4, help="v4 S2 LoRA 轮数（推荐 2~4 防过拟合）")
    parser.add_argument("--v4-batch-size", type=int, default=8, help="v4 S2 批大小")
    parser.add_argument("--v4-lora-rank", type=int, default=32, help="v4 LoRA Rank")
    parser.add_argument("--session", type=str, default="yuko-gsv-g4", help="Colab 会话名")
    args = parser.parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in ("v2ProPlus", "v4"):
            raise ValueError(f"不支持的版本 {v}，仅支持 v2ProPlus / v4")
    if not args.dataset_tar.is_file():
        raise FileNotFoundError(f"未找到训练数据包：{args.dataset_tar}")

    colab_bin = find_colab_bin()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yuko-colab-gsv-") as scratch_str:
        scratch = Path(scratch_str)
        cfg_file = scratch / "sessions.json"
        initial_endpoints = _list_active_endpoints(colab_bin)
        target_endpoint: str | None = None

        print("=== [0/5] 检查 Colab 账户与初始算力余额 ===", flush=True)
        run_colab_cmd(colab_bin, cfg_file, ["whoami"])
        run_colab_cmd(colab_bin, cfg_file, ["usage"])

        t_start = time.time()
        try:
            print(f"\n=== [1/5] 分配云端 GPU 实例 (--gpu {args.gpu}, session={args.session}) ===", flush=True)
            run_colab_cmd(colab_bin, cfg_file, ["new", "-s", args.session, "--gpu", args.gpu], timeout=450, idle_timeout=240)
            target_endpoint = _read_session_endpoint(cfg_file, args.session) or target_endpoint
            run_colab_cmd(colab_bin, cfg_file, ["status", "-s", args.session], timeout=60, idle_timeout=45)

            print(f"\n=== [2/5] 上传 GPT-SoVITS 数据包 ({round(args.dataset_tar.stat().st_size / 1048576, 2)} MB) 并构建依赖与拉取底模 ===", flush=True)
            chunked_upload(
                colab_bin,
                cfg_file,
                args.session,
                args.dataset_tar.resolve(),
                "/content/gsv_dataset.tar.gz",
                scratch,
            )
            s1 = scratch / "gsv_stage1_setup.py"
            s1.write_text(REMOTE_GSV_STAGE1_SETUP, encoding="utf-8")
            run_colab_cmd(
                colab_bin,
                cfg_file,
                ["exec", "--timeout", "1200", "-s", args.session, "-f", str(s1)],
                expect_marker="STAGE_OK:gsv_setup",
                timeout=2400,
                idle_timeout=240,
                retries=2,
                session_for_retry=args.session,
            )

            print("\n=== [3/5] 执行特征预处理 (Text/HuBERT/32kHz/eres2net-SV/Semantic) ===", flush=True)
            s2 = scratch / "gsv_stage2_preprocess.py"
            s2.write_text(make_remote_gsv_preprocess_script(args.speaker), encoding="utf-8")
            run_colab_cmd(
                colab_bin,
                cfg_file,
                ["exec", "--timeout", "900", "-s", args.session, "-f", str(s2)],
                expect_marker="STAGE_OK:gsv_preprocess",
                timeout=1800,
                idle_timeout=180,
                retries=2,
                session_for_retry=args.session,
            )

            print(f"\n=== [4/5] 启动 S1 + S2 ({', '.join(variants)}) 双训与 8 句推理校验 ===", flush=True)
            s3 = scratch / "gsv_stage3_train_infer.py"
            s3.write_text(
                make_remote_gsv_train_infer_script(
                    args.speaker,
                    variants,
                    args.s1_epochs,
                    args.s1_batch_size,
                    args.v2pp_epochs,
                    args.v2pp_batch_size,
                    args.v4_epochs,
                    args.v4_batch_size,
                    args.v4_lora_rank,
                ),
                encoding="utf-8",
            )
            run_colab_cmd(
                colab_bin,
                cfg_file,
                ["exec", "--timeout", "2400", "-s", args.session, "-f", str(s3)],
                expect_marker="STAGE_OK:gsv_train_infer",
                timeout=5400,
                idle_timeout=240,
                retries=2,
                session_for_retry=args.session,
            )

            print("\n=== [5/5] 回传 GPT-SoVITS 双版本权重、参考音频与试听样本 ===", flush=True)
            dl_tar = scratch / "gsv_deliverables.tar.gz"
            chunked_download(
                colab_bin,
                cfg_file,
                args.session,
                "/content/gsv_deliverables.tar.gz",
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
            print(f"GPT-SoVITS 训练产物已完整解压至: {args.out_dir.resolve()}", flush=True)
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
