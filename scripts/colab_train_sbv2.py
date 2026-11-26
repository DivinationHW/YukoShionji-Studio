"""通过 Google Colab CLI 自动化微调 Style-Bert-VITS2 (JP-Extra)、多档权重试听验证与安全回收实例。

针对 Google Colab G4 (RTX PRO 6000 Blackwell sm_120) 及通用 CUDA 宿主的兼容方案：
- 使用 uv 安装独立 Python 3.11 虚拟环境 (/content/.venv-sbv2)，强制锁定 torch==2.7.1+cu128，
  通过 constraint 防止依赖解析降级 PyTorch 导致 Blackwell sm_120 报 no kernel image。
- 全局注入 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 兼容 PyTorch 2.6+ 加载旧底模权重。
- 全程包裹 try...finally，任何阶段异常立即中止并强制执行 colab stop + unassign 销毁云端 GPU。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def find_colab_bin() -> Path:
    uv_bin = Path(os.environ.get("APPDATA", "")) / "uv" / "tools" / "google-colab-cli" / "Scripts" / "colab.exe"
    if uv_bin.is_file():
        return uv_bin
    which_bin = shutil.which("colab")
    if which_bin:
        return Path(which_bin)
    raise FileNotFoundError("未找到 colab CLI，请先安装: uv tool install google-colab-cli")


REMOTE_STAGE_SETUP = r'''
import json, os, shutil, subprocess
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["PATH"] = f"/root/.local/bin:/root/.cargo/bin:{os.environ.get('PATH', '')}"

try:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[stage1] 检测到宿主机 GPU: {smi}", flush=True)
except Exception as exc:
    print(f"[stage1] nvidia-smi 查询异常: {exc}", flush=True)

def run_cmd(cmd, cwd=None, env=None):
    import threading, time as _t
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    done = threading.Event()
    def _hb():
        while not done.wait(15.0):
            print("[heartbeat] 子进程执行中 ...", flush=True)
    t = threading.Thread(target=_hb, daemon=True)
    t.start()
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if len(lines) <= 15 or len(lines) % 25 == 0 or "Downloading" in ln or "Installed" in ln or "Error" in ln:
            print(ln.rstrip(), flush=True)
    ret = proc.wait()
    done.set()
    out = "".join(lines)
    if ret != 0:
        print(out[-4000:], flush=True)
        raise RuntimeError(f"命令失败 (code={ret}): {cmd}")
    return out

if not shutil.which("uv"):
    subprocess.run("curl -LsSf https://astral.sh/uv/install.sh | sh", shell=True, check=True)

repo_dir = Path("/content/Style-Bert-VITS2")
if not repo_dir.exists():
    print("[stage1] 正在克隆 Style-Bert-VITS2 仓库 ...", flush=True)
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/litagin02/Style-Bert-VITS2.git", str(repo_dir)])

# 1. 确保 Turing (T4 sm_75) 下启用 math SDP 回退核，防止 flash-only SDP 报错
for train_py in (repo_dir / "train_ms_jp_extra.py", repo_dir / "train_ms.py"):
    if train_py.is_file():
        txt = train_py.read_text(encoding="utf-8")
        if "enable_math_sdp(True)" not in txt:
            txt = txt.replace(
                'torch.backends.cuda.sdp_kernel("flash")',
                'torch.backends.cuda.enable_math_sdp(True)',
            )
            train_py.write_text(txt, encoding="utf-8")

# 2. 修复容器环境下 pyopenjtalk_worker 使用 socket.gethostname() 绑定失败及首包词典解压超时问题
w_dir = repo_dir / "style_bert_vits2" / "nlp" / "japanese" / "pyopenjtalk_worker"
for wf in ("worker_server.py", "worker_client.py"):
    p_wf = w_dir / wf
    if p_wf.is_file():
        p_wf.write_text(p_wf.read_text(encoding="utf-8").replace("socket.gethostname()", '"127.0.0.1"'), encoding="utf-8")
p_winit = w_dir / "__init__.py"
if p_winit.is_file():
    p_winit.write_text(p_winit.read_text(encoding="utf-8").replace("if count == 20:", "if count == 120:"), encoding="utf-8")

venv_dir = Path("/content/.venv-sbv2")
venv_py = venv_dir / "bin" / "python"
if not venv_py.is_file():
    print("[stage1] 正在通过 uv 创建独立 Python 3.11 虚拟环境 (/content/.venv-sbv2) ...", flush=True)
    run_cmd(["uv", "python", "install", "3.11"])
    run_cmd(["uv", "venv", "--python", "3.11", str(venv_dir)])

reqs = """
accelerate>=0.27,<1.3
cmudict
cn2an
g2p_en
GPUtil
gradio>=4.32,<5.0
huggingface_hub>=0.23,<1.0
jieba
librosa==0.9.2
scipy<1.13
setuptools<80
loguru
nltk<=3.8.1
num2words
numpy>=1.26,<2.0
onnx
onnxconverter-common
onnxruntime-gpu>=1.18,<1.22
onnxsim-prebuilt
protobuf>=4.25,<5.0
psutil
pyannote.audio>=3.1.1,<3.4.0
pyloudnorm
pyopenjtalk-dict
pypinyin
pyworld-prebuilt
safetensors
soundfile
tensorboard
transformers>=4.40,<4.49
umap-learn
""".strip()
req_path = Path("/content/sbv2_py311_reqs.txt")
req_path.write_text(reqs + "\n", encoding="utf-8")

pin_path = Path("/content/sbv2_torch_pin.txt")
pin_path.write_text(
    "torch==2.7.1\ntorchaudio==2.7.1\ntorchvision==0.22.1\nnumpy>=1.26,<2.0\n",
    encoding="utf-8",
)

print("[stage1] 正在向 Python 3.11 隔离环境安装 PyTorch 2.7.1+cu128 (兼容 Blackwell G4 / A100 / L4 / T4) ...", flush=True)
run_cmd([
    "uv", "pip", "install", "--python", str(venv_py),
    "torch==2.7.1", "torchaudio==2.7.1", "torchvision==0.22.1",
    "--index-url", "https://download.pytorch.org/whl/cu128",
    "--no-progress",
])

print("[stage1] 正在安装其余锁定依赖栈 (constraint 防 torch 降级) ...", flush=True)
run_cmd([
    "uv", "pip", "install", "--python", str(venv_py),
    "-c", str(pin_path),
    "-r", str(req_path),
    "--extra-index-url", "https://download.pytorch.org/whl/cu128",
    "--index-strategy", "unsafe-best-match",
    "--no-progress",
])
run_cmd(["uv", "pip", "install", "--python", str(venv_py), "--no-deps", "-e", str(repo_dir), "--no-progress"])

print("[stage1] 正在预热 OpenJTalk 日语词典、NLTK 词性与 pyopenjtalk_worker 守护服务 ...", flush=True)
run_cmd([
    str(venv_py), "-c",
    "import nltk, pyopenjtalk; "
    "nltk.download('averaged_perceptron_tagger', quiet=True); "
    "nltk.download('averaged_perceptron_tagger_eng', quiet=True); "
    "nltk.download('cmudict', quiet=True); "
    "feats = pyopenjtalk.run_frontend('私はアリス、ニート探偵だよ。'); "
    "from pyannote.audio import Inference, Model; "
    "from style_bert_vits2.tts_model import TTSModel; "
    "from style_bert_vits2.nlp.japanese import pyopenjtalk_worker; "
    "pyopenjtalk_worker.initialize_worker(); "
    "res = pyopenjtalk_worker.run_frontend('テスト成功'); "
    "pyopenjtalk_worker.terminate_worker(); "
    "print('OpenJTalk worker verified:', len(feats), len(res))"
], cwd=str(repo_dir))

gpu_probe = run_cmd([
    str(venv_py), "-c",
    "import json, torch; assert torch.cuda.is_available(), 'CUDA unavailable in .venv-sbv2'; "
    "a = torch.randn(64, 64, device='cuda'); b = torch.randn(64, 64, device='cuda'); c = torch.matmul(a, b); torch.cuda.synchronize(); "
    "print(json.dumps({'gpu': torch.cuda.get_device_name(0), 'cap': list(torch.cuda.get_device_capability(0)), "
    "'vram_gb': round(torch.cuda.get_device_properties(0).total_memory/(1024**3), 2), 'torch': torch.__version__, 'matmul_ok': bool(c.isfinite().all())}))"
]).strip().splitlines()[-1]
print(f"[stage1] 虚拟环境 GPU 与 CUDA Kernel 实测通过: {gpu_probe}", flush=True)

print("[stage1] 正在拉取 JP-Extra 底模与日语 DeBERTa 预训练权重 ...", flush=True)
run_cmd([str(venv_py), "initialize.py", "--skip_default_models"], cwd=str(repo_dir))

print("STAGE_OK:setup", flush=True)
'''


def make_remote_preprocess_script(speaker: str, epochs: int, batch_size: int, save_every_steps: int = 500) -> str:
    return f'''
import json, os, re, shutil, subprocess, tarfile
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
repo_dir = Path("/content/Style-Bert-VITS2")
venv_py = Path("/content/.venv-sbv2/bin/python")
data_root = repo_dir / "Data"
data_root.mkdir(parents=True, exist_ok=True)

speaker = {speaker!r}
epochs = int({epochs})
batch_size = int({batch_size})
req_save_steps = int({save_every_steps})

spk_dir = data_root / speaker
if spk_dir.exists():
    shutil.rmtree(spk_dir)

with tarfile.open("/content/sbv2_dataset.tar.gz", "r:gz") as tf:
    tf.extractall(path=str(data_root))

esd_lines = [ln for ln in (spk_dir / "esd.list").read_text(encoding="utf-8").splitlines() if ln.strip()]
est_steps_per_ep = max(1, len(esd_lines) // max(1, batch_size))
save_steps = req_save_steps if req_save_steps > 0 else max(40, (est_steps_per_ep * epochs) // 5)
print(f"[stage2] 原始条数={{len(esd_lines)}}, batch={{batch_size}}, epochs={{epochs}}, save_steps={{save_steps}}", flush=True)

runner_code = f"""
import sys
from multiprocessing import cpu_count
from gradio_tabs.train import preprocess_all
from style_bert_vits2.nlp.japanese import pyopenjtalk_worker
from style_bert_vits2.nlp.japanese.user_dict import update_dict

pyopenjtalk_worker.initialize_worker()
update_dict()
ok, msg = preprocess_all(
    model_name={speaker!r},
    batch_size={batch_size},
    epochs={epochs},
    save_every_steps={{save_steps}},
    num_processes=max(1, (cpu_count() or 2) // 2),
    normalize=True,
    trim=True,
    freeze_EN_bert=False,
    freeze_JP_bert=False,
    freeze_ZH_bert=False,
    freeze_style=False,
    freeze_decoder=False,
    use_jp_extra=True,
    val_per_lang=0,
    log_interval=20,
    yomi_error="skip",
)
print("PREPROCESS_RESULT:", ok, msg, flush=True)
pyopenjtalk_worker.terminate_worker()
if not ok:
    sys.exit(2)
"""
cmd = [str(venv_py), "-c", runner_code]
import threading
done_ev = threading.Event()
def _hb2():
    while not done_ev.wait(15.0):
        print("[stage2-heartbeat] 预处理进行中 ...", flush=True)
threading.Thread(target=_hb2, daemon=True).start()
p = subprocess.Popen(cmd, cwd=str(repo_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
out_lines = []
assert p.stdout is not None
for ln in p.stdout:
    out_lines.append(ln)
    if len(out_lines) % 15 == 0 or "Error" in ln or "SUCCESS" in ln or "Done" in ln:
        print(ln.rstrip(), flush=True)
ret2 = p.wait()
done_ev.set()
full_out2 = "".join(out_lines)
if ret2 != 0:
    print(full_out2[-4000:], flush=True)
    raise RuntimeError(f"preprocess_all.py 失败: code={{ret2}}")
print(full_out2[-1200:], flush=True)

train_list = spk_dir / "train.list"
actual_train = len([ln for ln in train_list.read_text(encoding="utf-8").splitlines() if ln.strip()]) if train_list.is_file() else len(esd_lines)
if actual_train < 4:
    raise RuntimeError(f"预处理后有效样本过少: {{actual_train}}")

cap_major = int(subprocess.check_output([
    str(venv_py), "-c", "import torch; print(torch.cuda.get_device_capability(0)[0])"
], text=True).strip())

eff_batch = min(batch_size, max(2, actual_train // 2))
steps_per_epoch = max(1, actual_train // eff_batch)
total_steps = steps_per_epoch * epochs
final_save_steps = req_save_steps if req_save_steps > 0 else max(40, total_steps // 5)

cfg_path = spk_dir / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
cfg["train"]["batch_size"] = eff_batch
cfg["train"]["epochs"] = epochs
cfg["train"]["log_interval"] = max(10, steps_per_epoch // 2)
cfg["train"]["eval_interval"] = final_save_steps
if "bf16_run" in cfg["train"]:
    cfg["train"]["bf16_run"] = bool(cap_major >= 8)
cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

for yml_path in (repo_dir / "config.yml", spk_dir / "config.yml"):
    if yml_path.is_file():
        yml_txt = yml_path.read_text(encoding="utf-8")
        yml_txt = re.sub(r"(save_every_steps:\\s*)\\d+", rf"\\g<1>{{final_save_steps}}", yml_txt)
        yml_path.write_text(yml_txt, encoding="utf-8")

print(json.dumps({{
    "input_lines": len(esd_lines),
    "actual_train": actual_train,
    "batch_size": eff_batch,
    "epochs": epochs,
    "steps_per_epoch": steps_per_epoch,
    "est_total_steps": total_steps,
    "save_every_steps": final_save_steps,
    "bf16_run": cfg["train"].get("bf16_run"),
}}), flush=True)
print("STAGE_OK:preprocess", flush=True)
'''


REMOTE_INFER_SCRIPT = r'''
import json
import os
import re
import shutil
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from style_bert_vits2.nlp import bert_models
from style_bert_vits2.constants import Languages
from style_bert_vits2.tts_model import TTSModel

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
speaker = sys.argv[1]
local_bert = Path("/content/Style-Bert-VITS2/bert/deberta-v2-large-japanese-char-wwm")
bert_ref = str(local_bert) if local_bert.is_dir() else "ku-nlp/deberta-v2-large-japanese-char-wwm"
bert_models.load_model(Languages.JP, bert_ref)
bert_models.load_tokenizer(Languages.JP, bert_ref)

asset_dir = Path("/content/sbv2_deliverables/model_assets") / speaker
ckpts = sorted(
    asset_dir.glob("*.safetensors"),
    key=lambda p: int(m.group(1)) if (m := re.search(r"_s(\d+)\.safetensors$", p.name)) else 0,
)
if not ckpts:
    raise RuntimeError(f"未找到可用权重: {asset_dir}")

prompts = [
    ("sample_01_greeting.wav", "私はアリス。ニート探偵だよ。よろしくね、ナルミ。"),
    ("sample_02_deduction.wav", "ふぅん、そういうことだったんだ。やっとパズルのピースが揃ったよ。"),
    ("sample_03_tsukkomi.wav", "ちょっと！勝手に部屋に入ってこないでって言ってるでしょ！"),
    ("sample_04_drpepper.wav", "ドクターペッパーとネギ抜きラーメン、ちゃんと買ってきてくれた？"),
    ("sample_05_creed.wav", "死者には代弁者が必要なんだ。それが探偵の役目だからね。"),
    ("sample_06_long_logic.wav", "あらかじめ神様のメモ帳に記されている事実に過ぎない。僕たちにできるのは、そこから失われた言葉を掘り起こすことだけだ。"),
    ("sample_07_scold.wav", "まったく、この程度のことで僕の時間を空費させないでくれたまえ。少しは観察力を養ったらどうだい？"),
    ("sample_08_whisper_calm.wav", "真の探偵は、俗人には理解されない仕事だからね。だから鳴海、君も覚悟を決めるんだ。"),
]

by_checkpoint = {}
latest_results = []
for ckpt in ckpts:
    model = TTSModel(
        model_path=ckpt,
        config_path=asset_dir / "config.json",
        style_vec_path=asset_dir / "style_vectors.npy",
        device="cuda",
    )
    sub_dir = Path("/content/sbv2_deliverables/samples") / ckpt.stem
    sub_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for fname, text in prompts:
        sr, audio = model.infer(text=text, language=Languages.JP)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.squeeze()
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.5:
            arr = arr / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        dur = round(len(arr) / float(sr), 3)
        out_wav = sub_dir / fname
        sf.write(str(out_wav), arr, int(sr), subtype="PCM_16")
        if dur < 0.8 or rms < 1e-4 or not np.isfinite(rms):
            raise RuntimeError(f"合成音频异常 ({ckpt.name}/{fname}): dur={dur}, rms={rms}")
        results.append({"file": fname, "text": text, "sample_rate": int(sr), "duration_sec": dur, "rms": round(rms, 5)})
    (sub_dir / "prompts.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    by_checkpoint[ckpt.stem] = results
    latest_results = results
    del model

# 最末档同步复制一份到 samples/ 根目录以兼容基线列表展示
for fname, _ in prompts:
    shutil.copy2(Path("/content/sbv2_deliverables/samples") / ckpts[-1].stem / fname, Path("/content/sbv2_deliverables/samples") / fname)
Path("/content/sbv2_deliverables/samples/prompts.json").write_text(
    json.dumps(latest_results, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps({"synthesized_checkpoints": list(by_checkpoint.keys()), "prompts_per_ckpt": len(prompts)}, ensure_ascii=False), flush=True)
'''


def make_remote_train_infer_script(speaker: str) -> str:
    return f'''
import json, os, re, shutil, subprocess, tarfile, time
from pathlib import Path

repo_dir = Path("/content/Style-Bert-VITS2")
venv_py = Path("/content/.venv-sbv2/bin/python")
speaker = {speaker!r}
spk_dir = repo_dir / "Data" / speaker
assets_dir = repo_dir / "model_assets" / speaker

env = {{
    **os.environ,
    "MPLBACKEND": "Agg",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONPATH": f"{{repo_dir}}:{{os.environ.get('PYTHONPATH', '')}}",
}}

t0 = time.time()
log_lines = []
cmd = [
    str(venv_py), "train_ms_jp_extra.py",
    "--config", f"Data/{{speaker}}/config.json",
    "--model", f"Data/{{speaker}}",
    "--assets_root", "model_assets",
    "--speedup",
    "--no_progress_bar",
]
print("[stage3] 启动 Style-Bert-VITS2 JP-Extra 微调训练 ...", flush=True)
import threading
st3_done = threading.Event()
def _hb3():
    while not st3_done.wait(20.0):
        print(f"[stage3-heartbeat] 训练运行中 (已耗时 {{round(time.time() - t0)}}s) ...", flush=True)
threading.Thread(target=_hb3, daemon=True).start()
proc = subprocess.Popen(
    cmd,
    cwd=str(repo_dir),
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    s = line.rstrip()
    if s:
        log_lines.append(s)
        if any(k in s for k in ("Epoch", "Step", "loss", "Saving", "safetensors", "Error", "Traceback", "Start training", "Loaded")):
            print(s, flush=True)
ret = proc.wait()
st3_done.set()
train_sec = round(time.time() - t0, 2)
if ret != 0:
    tail = "\\n".join(log_lines[-80:])
    print(tail, flush=True)
    raise RuntimeError(f"train_ms_jp_extra.py 退出码 {{ret}}")

def _step_num(p: Path) -> int:
    m = re.search(r"_s(\\d+)\\.safetensors$", p.name)
    return int(m.group(1)) if m else 0

safetensors_list = sorted(assets_dir.glob("*.safetensors"), key=_step_num) if assets_dir.is_dir() else []
if not safetensors_list:
    raise RuntimeError(f"未在 {{assets_dir}} 找到导出的 .safetensors 模型权重")

# 按步数均匀保留最多 5 档候选权重（覆盖早/中/中后/末期，防止过拟合）
if len(safetensors_list) <= 5:
    retained_ckpts = safetensors_list
else:
    idxs = sorted({{round(i * (len(safetensors_list) - 1) / 4) for i in range(5)}})
    retained_ckpts = [safetensors_list[i] for i in idxs]
best_ckpt = retained_ckpts[-1]
cfg_asset = assets_dir / "config.json"
style_asset = assets_dir / "style_vectors.npy"
print(f"[stage3] 训练完成 (耗时 {{train_sec}}s)，选中最终权重: {{best_ckpt.name}} (同步保留 {{[p.name for p in retained_ckpts]}})", flush=True)

infer_out_dir = Path("/content/sbv2_deliverables")
if infer_out_dir.exists():
    shutil.rmtree(infer_out_dir)
(infer_out_dir / "model_assets" / speaker).mkdir(parents=True, exist_ok=True)
(infer_out_dir / "samples").mkdir(parents=True, exist_ok=True)

for ckpt_file in retained_ckpts:
    shutil.copy2(ckpt_file, infer_out_dir / "model_assets" / speaker / ckpt_file.name)
shutil.copy2(cfg_asset, infer_out_dir / "model_assets" / speaker / "config.json")
shutil.copy2(style_asset, infer_out_dir / "model_assets" / speaker / "style_vectors.npy")
(infer_out_dir / "train_tail.log").write_text("\\n".join(log_lines[-300:]) + "\\n", encoding="utf-8")

infer_script_path = Path("/content/run_infer_check.py")
infer_script_path.write_text({REMOTE_INFER_SCRIPT!r}, encoding="utf-8")

p_inf = subprocess.run([str(venv_py), str(infer_script_path), speaker], cwd=str(repo_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
if p_inf.returncode != 0:
    print(p_inf.stdout[-4000:], flush=True)
    raise RuntimeError(f"TTSModel 推理合成校验失败: code={{p_inf.returncode}}")
print(p_inf.stdout[-1500:], flush=True)

samples_meta = json.loads((infer_out_dir / "samples" / "prompts.json").read_text(encoding="utf-8"))
summary = {{
    "speaker": speaker,
    "checkpoint": best_ckpt.name,
    "checkpoint_size_mb": round(best_ckpt.stat().st_size / (1024 * 1024), 2),
    "retained_checkpoints": [p.name for p in retained_ckpts],
    "all_checkpoints_generated": [p.name for p in safetensors_list],
    "train_wall_sec": train_sec,
    "samples": samples_meta,
}}
(infer_out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

tar_out = Path("/content/sbv2_deliverables.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    for item in infer_out_dir.iterdir():
        tf.add(item, arcname=item.name)

print(json.dumps({{"stage": "all_done", **summary}}, ensure_ascii=False), flush=True)
print("STAGE_OK:train_infer", flush=True)
'''


def run_colab_cmd(
    colab_bin: Path,
    cfg_file: Path,
    args: list[str],
    check: bool = True,
    expect_marker: str | None = None,
    timeout: int = 3600,
    idle_timeout: int = 180,
    retries: int = 0,
    session_for_retry: str | None = None,
) -> str:
    full_cmd = [str(colab_bin), "--config", str(cfg_file), *args]
    last_err: Exception | None = None

    for attempt in range(retries + 1):
        proc = subprocess.Popen(
            full_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        captured: list[str] = []
        q: queue.Queue[str | None] = queue.Queue()
        start = time.time()
        last_output = start
        fatal_seen_at: float | None = None

        assert proc.stdout is not None

        def _reader() -> None:
            try:
                assert proc.stdout is not None
                for ln in proc.stdout:
                    q.put(ln)
            except Exception:
                pass
            finally:
                q.put(None)

        threading.Thread(target=_reader, daemon=True).start()

        killed_reason: str | None = None
        total_timed_out = False
        while True:
            now = time.time()
            if now - start > timeout:
                proc.kill()
                total_timed_out = True
                killed_reason = f"Colab 命令总超时 ({timeout}s): {' '.join(args)}"
                break
            if now - last_output > idle_timeout:
                proc.kill()
                killed_reason = f"Colab 命令静默挂死 (超过 {idle_timeout}s 无输出): {' '.join(args)}"
                break
            if fatal_seen_at is not None and (now - fatal_seen_at) >= 5.0:
                proc.kill()
                killed_reason = f"Colab 连接断开后进程挂死 (RuntimeError: Connection was lost.): {' '.join(args)}"
                break

            try:
                item = q.get(timeout=1.0)
            except queue.Empty:
                if proc.poll() is not None and (time.time() - last_output) >= 2.0:
                    break
                continue

            if item is None:
                break

            print(item, end="", flush=True)
            captured.append(item)
            last_output = time.time()
            if "RuntimeError: Connection was lost." in item and fatal_seen_at is None:
                fatal_seen_at = time.time()

        try:
            ret = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            ret = proc.wait(timeout=10)

        while not q.empty():
            leftover = q.get_nowait()
            if leftover:
                print(leftover, end="", flush=True)
                captured.append(leftover)

        joined = "".join(captured)

        if killed_reason:
            if total_timed_out:
                last_err = TimeoutError(killed_reason)
            else:
                last_err = RuntimeError(killed_reason)
        elif "RuntimeError: Connection was lost." in joined:
            last_err = RuntimeError(f"Colab 连接断开 (Connection was lost.): {' '.join(args)}")
        elif check and ret != 0:
            last_err = RuntimeError(f"Colab 命令失败 ({' '.join(args)}): code={ret}")
        elif expect_marker and expect_marker not in joined:
            last_err = RuntimeError(f"远端阶段未成功完成（缺少标记 {expect_marker}）")
        else:
            return joined

        err_msg = str(last_err)
        is_conn_or_hang = (
            "Connection was lost." in err_msg
            or "Connection was lost." in joined
            or "Upload failed" in joined
            or "Download failed" in joined
            or "ConnectionResetError" in joined
            or "Connection aborted" in joined
            or "静默挂死" in err_msg
        )
        if is_conn_or_hang and attempt < retries:
            print(
                f"\n[colab-retry] 检测到网络瞬断/异常 ({err_msg})，5s 后进行第 {attempt + 1}/{retries} 次重试 ...",
                flush=True,
            )
            time.sleep(5)
            is_xfer = args and args[0] in ("upload", "download")
            if session_for_retry and not is_xfer:
                if attempt == 0:
                    run_colab_cmd(
                        colab_bin,
                        cfg_file,
                        ["status", "-s", session_for_retry],
                        check=False,
                        timeout=45,
                        idle_timeout=30,
                    )
                else:
                    run_colab_cmd(
                        colab_bin,
                        cfg_file,
                        ["restart-kernel", "-s", session_for_retry],
                        check=False,
                        timeout=45,
                        idle_timeout=30,
                    )
            continue

        if not check:
            print(f"\n[colab-warn] 非致命命令异常已忽略: {err_msg}", flush=True)
            return joined
        raise last_err

    if last_err is not None:
        raise last_err
    return ""


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            blk = fp.read(1048576)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def chunked_upload(
    colab_bin: Path,
    cfg_file: Path,
    session: str,
    local_file: Path,
    remote_path: str,
    scratch: Path,
    chunk_mb: int = 16,
) -> None:
    """分片上传大文件至 Colab 并做端到端 SHA256 校验，规避代理长连接 10054 断开。"""
    chunk_bytes = chunk_mb * 1024 * 1024
    expected_sha = _file_sha256(local_file)
    total_size = local_file.stat().st_size
    part_dir = scratch / "_up_parts"
    if part_dir.exists():
        shutil.rmtree(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)

    parts: list[tuple[Path, str]] = []
    with local_file.open("rb") as src:
        idx = 0
        while True:
            buf = src.read(chunk_bytes)
            if not buf:
                break
            p_local = part_dir / f"up_{idx:03d}.bin"
            p_local.write_bytes(buf)
            parts.append((p_local, f"/content/_up_{idx:03d}.bin"))
            idx += 1

    print(f"[chunked-upload] {local_file.name} ({round(total_size/1048576, 2)} MB) 分为 {len(parts)} 片上传 ...", flush=True)
    for idx, (p_local, p_remote) in enumerate(parts, 1):
        run_colab_cmd(
            colab_bin,
            cfg_file,
            ["upload", "-s", session, str(p_local), p_remote],
            timeout=300,
            idle_timeout=120,
            retries=3,
            session_for_retry=session,
        )
        print(f"  [upload] 分片 {idx}/{len(parts)} 完成", flush=True)

    merge_script = scratch / "merge_upload.py"
    merge_script.write_text(
        f"""
import hashlib, os
from pathlib import Path
n = {len(parts)}
target = Path({remote_path!r})
h = hashlib.sha256()
with target.open("wb") as out:
    for i in range(n):
        p = Path(f"/content/_up_{{i:03d}}.bin")
        data = p.read_bytes()
        out.write(data)
        h.update(data)
        p.unlink()
actual = h.hexdigest()
assert actual == {expected_sha!r}, f"SHA256 不匹配: {{actual}} != {expected_sha}"
print("UPLOAD_MERGE_OK:", target, target.stat().st_size, actual, flush=True)
""",
        encoding="utf-8",
    )
    run_colab_cmd(
        colab_bin,
        cfg_file,
        ["exec", "--timeout", "180", "-s", session, "-f", str(merge_script)],
        expect_marker="UPLOAD_MERGE_OK:",
        timeout=240,
        idle_timeout=120,
        retries=2,
        session_for_retry=session,
    )


def chunked_download(
    colab_bin: Path,
    cfg_file: Path,
    session: str,
    remote_path: str,
    local_file: Path,
    scratch: Path,
    chunk_mb: int = 16,
) -> None:
    """将 Colab 远端大产物分片拉回本地并校验 SHA256，防止数百 MB 权重传输断连。"""
    chunk_bytes = chunk_mb * 1024 * 1024
    split_script = scratch / "split_download.py"
    split_script.write_text(
        f"""
import hashlib, json
from pathlib import Path
src = Path({remote_path!r})
assert src.is_file(), f"远端文件不存在: {{src}}"
h = hashlib.sha256()
idx = 0
with src.open("rb") as fp:
    while True:
        buf = fp.read({chunk_bytes})
        if not buf:
            break
        Path(f"/content/_dl_{{idx:03d}}.bin").write_bytes(buf)
        h.update(buf)
        idx += 1
print("DL_META:" + json.dumps({{"parts": idx, "size": src.stat().st_size, "sha256": h.hexdigest()}}), flush=True)
""",
        encoding="utf-8",
    )
    out = run_colab_cmd(
        colab_bin,
        cfg_file,
        ["exec", "--timeout", "300", "-s", session, "-f", str(split_script)],
        expect_marker="DL_META:",
        timeout=360,
        idle_timeout=120,
        retries=2,
        session_for_retry=session,
    )
    meta_line = [ln for ln in out.splitlines() if "DL_META:" in ln][-1]
    meta = json.loads(meta_line.split("DL_META:", 1)[1].strip())
    n_parts = int(meta["parts"])
    expected_sha = meta["sha256"]
    print(f"[chunked-download] 远端 {remote_path} ({round(meta['size']/1048576, 2)} MB) 分为 {n_parts} 片回传 ...", flush=True)

    dl_dir = scratch / "_dl_parts"
    if dl_dir.exists():
        shutil.rmtree(dl_dir)
    dl_dir.mkdir(parents=True, exist_ok=True)

    h = hashlib.sha256()
    with local_file.open("wb") as out_fp:
        for i in range(n_parts):
            p_local = dl_dir / f"dl_{i:03d}.bin"
            run_colab_cmd(
                colab_bin,
                cfg_file,
                ["download", "-s", session, f"/content/_dl_{i:03d}.bin", str(p_local)],
                timeout=300,
                idle_timeout=120,
                retries=3,
                session_for_retry=session,
            )
            data = p_local.read_bytes()
            out_fp.write(data)
            h.update(data)
            p_local.unlink(missing_ok=True)
            print(f"  [download] 分片 {i + 1}/{n_parts} 完成", flush=True)
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"回传文件 SHA256 校验失败: {actual_sha} != {expected_sha}")


def _read_session_endpoint(cfg_file: Path, session_name: str) -> str | None:
    if not cfg_file.is_file():
        return None
    try:
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        entry = data.get(session_name) if isinstance(data, dict) else None
        if isinstance(entry, dict) and entry.get("endpoint"):
            return str(entry["endpoint"])
    except Exception:
        pass
    return None


def _list_active_endpoints(colab_bin: Path) -> set[str]:
    colab_py = colab_bin.parent / "python.exe"
    if not colab_py.is_file():
        return set()
    script = (
        "import json\n"
        "from colab_cli.auth import get_credentials\n"
        "from colab_cli.client import Client, Prod\n"
        "c = Client(Prod(), get_credentials())\n"
        "print(json.dumps([a.endpoint for a in c.list_assignments()]))\n"
    )
    try:
        p = subprocess.run(
            [str(colab_py), "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if p.returncode == 0 and p.stdout.strip():
            return set(json.loads(p.stdout.strip().splitlines()[-1]))
    except Exception:
        pass
    return set()


def force_unassign_fallback(
    colab_bin: Path,
    target_endpoint: str | None,
    ignore_endpoints: set[str] | None = None,
) -> None:
    colab_py = colab_bin.parent / "python.exe"
    if not colab_py.is_file():
        print(f"[colab-fallback] 未找到 colab python.exe: {colab_py}", flush=True)
        return
    ignore_list = sorted(ignore_endpoints or set())
    script = (
        "import json, sys\n"
        "from colab_cli.auth import get_credentials\n"
        "from colab_cli.client import Client, Prod\n"
        "target = json.loads(sys.argv[1])\n"
        "ignored = set(json.loads(sys.argv[2]))\n"
        "c = Client(Prod(), get_credentials())\n"
        "active = c.list_assignments()\n"
        "for a in active:\n"
        "    if target is not None:\n"
        "        match = (a.endpoint == target)\n"
        "    else:\n"
        "        match = (a.endpoint not in ignored)\n"
        "    if match:\n"
        "        print(f'[colab-fallback] 发现残留云端实例，强制 unassign: {a.endpoint}', flush=True)\n"
        "        c.unassign(a.endpoint)\n"
    )
    try:
        p = subprocess.run(
            [str(colab_py), "-c", script, json.dumps(target_endpoint), json.dumps(ignore_list)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if p.stdout.strip():
            print(p.stdout.strip(), flush=True)
        if p.returncode != 0 and p.stderr.strip():
            print(f"[colab-fallback] stderr: {p.stderr.strip()}", flush=True)
    except Exception as exc:
        print(f"[colab-fallback] 执行服务端兜底释放失败: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Google Colab 上微调 Style-Bert-VITS2 并安全回收实例")
    parser.add_argument(
        "--dataset-tar",
        type=Path,
        default=ROOT_DIR / "runs" / "v4_sbv2_jp_extra" / "dataset" / "sbv2_dataset.tar.gz",
        help="由 prepare_sbv2_trial.py 打包的 sbv2_dataset.tar.gz 路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "runs" / "v4_sbv2_jp_extra" / "artifacts",
        help="本地接收训练产出模型与试听样本的目录",
    )
    parser.add_argument("--speaker", type=str, default="shionji_yuko", help="角色说话人名称")
    parser.add_argument("--gpu", type=str, default="G4", choices=["T4", "L4", "A100", "G4"], help="Colab GPU 型号")
    parser.add_argument("--epochs", type=int, default=60, help="微调轮数")
    parser.add_argument("--batch-size", type=int, default=8, help="批大小（40min 数据 G4/A100 推荐 8，T4 推荐 4）")
    parser.add_argument("--save-every-steps", type=int, default=500, help="Checkpoint 保存步数间隔（0 表示自动均分 5 档）")
    parser.add_argument("--session", type=str, default="yuko-sbv2-g4", help="Colab 会话名")
    parser.add_argument("--config-file", type=Path, default=None, help="指定已有 Colab sessions.json 路径")
    parser.add_argument(
        "--resume-from-stage3",
        action="store_true",
        help="跳过 [1/5]~[3/5]，直接校验现有热实例并从 Stage 3 训练推理续跑",
    )
    args = parser.parse_args()

    if not args.resume_from_stage3 and not args.dataset_tar.is_file():
        raise FileNotFoundError(f"未找到训练数据包：{args.dataset_tar}")

    colab_bin = find_colab_bin()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yuko-colab-sbv2-") as scratch_str:
        scratch = Path(scratch_str)
        cfg_file = args.config_file.resolve() if args.config_file else (scratch / "sessions.json")
        if args.resume_from_stage3 and not cfg_file.is_file():
            raise FileNotFoundError(f"续跑模式需要存在的会话配置文件：{cfg_file}")

        initial_endpoints: set[str] = set() if args.resume_from_stage3 else _list_active_endpoints(colab_bin)
        target_endpoint: str | None = _read_session_endpoint(cfg_file, args.session)

        print("=== [0/5] 检查 Colab 账户与初始算力余额 ===", flush=True)
        run_colab_cmd(colab_bin, cfg_file, ["whoami"])
        run_colab_cmd(colab_bin, cfg_file, ["usage"])

        t_start = time.time()
        try:
            if args.resume_from_stage3:
                print(f"\n=== [续跑校验] 跳过 [1/5]~[3/5]，检查热实例 session={args.session} ===", flush=True)
                st_out = run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["status", "-s", args.session],
                    timeout=60,
                    idle_timeout=45,
                )
                target_endpoint = _read_session_endpoint(cfg_file, args.session) or target_endpoint
                if f"[{args.session}]" not in st_out or "not found" in st_out.lower():
                    raise RuntimeError(f"热实例 '{args.session}' 已失效或不存在: {st_out.strip()}")
            else:
                print(f"\n=== [1/5] 分配云端 GPU 实例 (--gpu {args.gpu}, session={args.session}) ===", flush=True)
                run_colab_cmd(colab_bin, cfg_file, ["new", "-s", args.session, "--gpu", args.gpu], timeout=450, idle_timeout=240)
                target_endpoint = _read_session_endpoint(cfg_file, args.session) or target_endpoint
                run_colab_cmd(colab_bin, cfg_file, ["status", "-s", args.session], timeout=60, idle_timeout=45)

                print(f"\n=== [2/5] 上传数据包 ({round(args.dataset_tar.stat().st_size / 1048576, 2)} MB) 并构建 Python 3.11 隔离环境 ===", flush=True)
                chunked_upload(
                    colab_bin,
                    cfg_file,
                    args.session,
                    args.dataset_tar.resolve(),
                    "/content/sbv2_dataset.tar.gz",
                    scratch,
                )

                s1 = scratch / "stage1_setup.py"
                s1.write_text(REMOTE_STAGE_SETUP, encoding="utf-8")
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "600", "-s", args.session, "-f", str(s1)],
                    expect_marker="STAGE_OK:setup",
                    timeout=1800,
                    idle_timeout=180,
                    retries=2,
                    session_for_retry=args.session,
                )

                print("\n=== [3/5] 执行音频切片归一化、DeBERTa 特征与风格向量提取 ===", flush=True)
                s2 = scratch / "stage2_preprocess.py"
                s2.write_text(
                    make_remote_preprocess_script(args.speaker, args.epochs, args.batch_size, args.save_every_steps),
                    encoding="utf-8",
                )
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "600", "-s", args.session, "-f", str(s2)],
                    expect_marker="STAGE_OK:preprocess",
                    timeout=1800,
                    idle_timeout=180,
                    retries=2,
                    session_for_retry=args.session,
                )

            print("\n=== [4/5] 启动 JP-Extra 微调训练与 5 句角色语音推理合成校验 ===", flush=True)
            s3 = scratch / "stage3_train_infer.py"
            s3.write_text(make_remote_train_infer_script(args.speaker), encoding="utf-8")
            run_colab_cmd(
                colab_bin,
                cfg_file,
                ["exec", "--timeout", "1800", "-s", args.session, "-f", str(s3)],
                expect_marker="STAGE_OK:train_infer",
                timeout=5400,
                idle_timeout=180,
                retries=2,
                session_for_retry=args.session,
            )

            print("\n=== [5/5] 回传 safetensors 权重、配置文件与试听音频 ===", flush=True)
            dl_tar = scratch / "sbv2_deliverables.tar.gz"
            chunked_download(
                colab_bin,
                cfg_file,
                args.session,
                "/content/sbv2_deliverables.tar.gz",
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
            print(f"训练产物已完整解压至: {args.out_dir.resolve()}", flush=True)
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
