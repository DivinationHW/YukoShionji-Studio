# -*- coding: utf-8 -*-
"""V5.0 Nocturne Crown：气口对齐数据 + 深度 S1-DPO(e16/20/22) + S2两阶段课程微调(Elite->Ultra-Pure) + Bo3候选池。

特点：
1. 继承 Python 3.11 + PyTorch 2.7.1+cu128 + TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 与流式实时心跳输出。
2. 三层特征视图零冗余共享：全量 446 条训深度 S1-DPO，Elite 320 条与 Ultra-Pure 256 条分别训练并桥接完整 enc_q 权重做两阶段课程精修。
3. 支持 --harvest-session-file 断点接管拉回与 try...finally 双重安全回收。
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

from colab_train_gptsovits_apex import REMOTE_APEX_STAGE1_SETUP  # noqa: E402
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


def make_remote_crown_preprocess_script(speaker: str) -> str:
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

with tarfile.open("/content/gsv_crown_dataset.tar.gz", "r:gz") as tf:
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
print(f"[crown-stage2] 已解压气口对齐标注: {{len(abs_lines)}} 条", flush=True)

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
    print(f"[crown-stage2] 执行 {{rel_script}} ...", flush=True)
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

def build_subset_view(view_name: str, wav_list_json: Path) -> int:
    allowed = set(json.loads(wav_list_json.read_text(encoding="utf-8")))
    vdir = repo_dir / "logs" / view_name
    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True, exist_ok=True)
    for sub_name in ("3-bert", "4-cnhubert", "5-wav32k", "7-sv_cn"):
        src_sub = opt_dir / sub_name
        if src_sub.exists():
            os.symlink(src_sub, vdir / sub_name, target_is_directory=True)
    t_lines = [ln for ln in t_merged.read_text(encoding="utf-8").splitlines() if ln.strip() and ln.split("\\t")[0] in allowed]
    (vdir / "2-name2text.txt").write_text("\\n".join(t_lines) + "\\n", encoding="utf-8")
    sem_raw = s_merged.read_text(encoding="utf-8").splitlines()
    s_lines = [sem_raw[0]] + [ln for ln in sem_raw[1:] if ln.strip() and ln.split("\\t")[0] in allowed]
    (vdir / "6-name2semantic.tsv").write_text("\\n".join(s_lines) + "\\n", encoding="utf-8")
    return len(t_lines)

cnt_elite = build_subset_view(f"{{speaker}}_elite", gsv_data / "elite_wavs.json")
cnt_cur_p1 = build_subset_view(f"{{speaker}}_cur_p1", gsv_data / "elite_wavs.json")
cnt_ultra = build_subset_view(f"{{speaker}}_ultra", gsv_data / "ultra_wavs.json")
assert cnt_elite >= 280 and cnt_ultra >= 200, f"视图数量异常: elite={{cnt_elite}}, ultra={{cnt_ultra}}"

print(json.dumps({{
    "full": len(t_merged.read_text(encoding="utf-8").splitlines()),
    "elite": cnt_elite,
    "cur_p1": cnt_cur_p1,
    "ultra": cnt_ultra,
}}), flush=True)
print("STAGE_" + "OK:crown_preprocess", flush=True)
'''


REMOTE_CROWN_INFER_SCRIPT = r'''
import gc, json, os, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
sys.path.insert(0, "/content/GPT-SoVITS")
sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS")
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

spec = json.loads(Path("/content/crown_infer_spec.json").read_text(encoding="utf-8"))
pt_dir = "/content/GPT-SoVITS/GPT_SoVITS/pretrained_models"
refs_map = spec["refs_map"]
emo_route = spec["emotion_route"]
all_ref_files = list(refs_map.keys())
all_results = {}

tts_cache = {}
for job in spec["jobs"]:
    label = job["label"]
    ver = "v2ProPlus"
    s1_ckpt = job["s1_ckpt"]
    s2_ckpt = job["s2_ckpt"]
    mode = job["ref_mode"]  # fusion_fixed / director_emo
    seed = int(job.get("seed", 42))
    out_root = Path(job.get("out_dir") or f"/content/gsv_crown_deliverables/samples/{label}")
    out_root.mkdir(parents=True, exist_ok=True)
    cache_key = (s1_ckpt, s2_ckpt)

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
        assert tts_cfg.version == ver
        assert tts_cfg.t2s_weights_path == s1_ckpt
        assert tts_cfg.vits_weights_path == s2_ckpt
        tts_cache[cache_key] = TTS(tts_cfg)
    tts = tts_cache[cache_key]

    rows = []
    for fname, txt in spec["prompts"]:
        main_ref_name = emo_route.get(fname, job["fixed_ref"]) if mode == "director_emo" else job["fixed_ref"]
        main_ref = refs_map[main_ref_name]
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
            "top_k": 8,
            "top_p": 0.85,
            "temperature": 0.75,
            "repetition_penalty": 1.35,
            "sample_steps": 8,
            "seed": seed,
        }
        sr = 32000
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
        sf.write(str(out_root / fname), arr, sr, subtype="PCM_16")
        rows.append({"file": fname, "text": txt, "sample_rate": sr, "duration_sec": dur, "rms": round(rms, 5), "seed": seed, "main_ref": main_ref_name})
    (out_root / "prompts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    all_results[label] = rows
    print(f"[crown-infer] 合成完成: {label} (seed={seed}, {len(rows)} 句, sr={rows[0]['sample_rate']})", flush=True)

for k in list(tts_cache.keys()):
    del tts_cache[k]
gc.collect()
torch.cuda.empty_cache()
Path("/content/gsv_crown_deliverables/samples/all_prompts.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
'''


def make_remote_crown_train_infer_script(speaker: str) -> str:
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
import json, os, re, shutil, subprocess, tarfile, time, torch, yaml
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
opt_cur_p1 = repo_dir / "logs" / f"{{speaker}}_cur_p1"
opt_ultra = repo_dir / "logs" / f"{{speaker}}_ultra"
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
            if len(lines) <= 12 or any(k in s for k in ("Epoch", "epoch", "loss", "Saving", "saving", "top_3_acc", "lr_epoch", "crown-infer", "合成完成", "Error", "Traceback")):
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

deliver_dir = Path("/content/gsv_crown_deliverables")
if deliver_dir.exists():
    shutil.rmtree(deliver_dir)
for sub in ("weights/s1_crown_dpo", "weights/v2ProPlus_elite", "weights/v2ProPlus_curriculum", "samples", "bo3_pool"):
    (deliver_dir / sub).mkdir(parents=True, exist_ok=True)
shutil.copytree(Path("/content/gsv_data/refs"), deliver_dir / "refs")
train_logs = {{}}

# ---------- Stage 3: 深度 S1-Crown-DPO (446 全量气口对齐, bs=4, 22ep, 保留 e16/e20/e22) ----------
w_s1 = repo_dir / "GPT_weights_crown_dpo"
if w_s1.exists():
    shutil.rmtree(w_s1)
w_s1.mkdir(parents=True, exist_ok=True)
s1_log_dir = opt_full / "logs_s1_crown_dpo"
if s1_log_dir.exists():
    shutil.rmtree(s1_log_dir)

s1_cfg = yaml.safe_load((repo_dir / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml").read_text(encoding="utf-8"))
s1_cfg["output_dir"] = str(s1_log_dir)
s1_cfg["train"]["epochs"] = 22
s1_cfg["train"]["batch_size"] = 4
s1_cfg["train"]["save_every_n_epoch"] = 2
s1_cfg["train"]["if_save_latest"] = True
s1_cfg["train"]["if_save_every_weights"] = True
s1_cfg["train"]["if_dpo"] = True
s1_cfg["train"]["half_weights_save_dir"] = str(w_s1)
s1_cfg["train"]["exp_name"] = f"{{speaker}}_crowndpo"
s1_cfg["optimizer"]["lr"] = 0.01
s1_cfg["optimizer"]["warmup_steps"] = 150
s1_cfg["optimizer"]["decay_steps"] = 1250
s1_cfg["train_semantic_path"] = str(opt_full / "6-name2semantic.tsv")
s1_cfg["train_phoneme_path"] = str(opt_full / "2-name2text.txt")
s1_cfg["pretrained_s1"] = str(pt_dir / "s1v3.ckpt")
s1_yaml = Path("/content/tmp_s1_crown_dpo.yaml")
s1_yaml.write_text(yaml.safe_dump(s1_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

s1_sec, s1_lines = run_train([str(venv_py), "GPT_SoVITS/s1_train.py", "--config_file", str(s1_yaml)], "crown-s1-dpo")
train_logs["s1_crown_dpo"] = s1_lines[-120:]
s1_ckpts = sorted(w_s1.glob(f"{{speaker}}_crowndpo*.ckpt"), key=_epoch_num)
assert s1_ckpts, "S1-Crown-DPO 未生成权重"
s1_map = {{}}
for ck in s1_ckpts:
    ep = _epoch_num(ck)
    if ep in (16, 20, 22) or ck == s1_ckpts[-1]:
        dst = deliver_dir / "weights" / "s1_crown_dpo" / ck.name
        shutil.copy2(ck, dst)
        s1_map[ep] = str(dst)
print(f"[crown-s1-dpo] 保留档位: {{sorted(s1_map.keys())}}", flush=True)

# ---------- Stage 4A: 气口对齐版 Elite-320 单阶段微调 (bs=8, lr=1e-4, 12ep) ----------
def run_s2_stage(tag: str, exp_name: str, data_dir: Path, epochs: int, save_every: int, lr: float, pre_g: str, pre_d: str):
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
    cfg["train"]["batch_size"] = 8
    cfg["train"]["learning_rate"] = float(lr)
    cfg["train"]["save_every_epoch"] = int(save_every)
    cfg["train"]["if_save_latest"] = True
    cfg["train"]["if_save_every_weights"] = True
    cfg["train"]["gpu_numbers"] = "0"
    cfg["train"]["pretrained_s2G"] = pre_g
    cfg["train"]["pretrained_s2D"] = pre_d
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
    return sec, pths, log_sub

elite_sec, elite_pths, _ = run_s2_stage(
    "crown_elite", f"{{speaker}}_crown_elite", opt_elite,
    epochs=12, save_every=4, lr=0.0001,
    pre_g=str(pt_dir / "v2Pro" / "s2Gv2ProPlus.pth"),
    pre_d=str(pt_dir / "v2Pro" / "s2Dv2ProPlus.pth"),
)
assert elite_pths, "crown_elite 未产出权重"
elite_12 = str(deliver_dir / "weights" / "v2ProPlus_elite" / elite_pths[-1].name)
shutil.copy2(elite_pths[-1], elite_12)

# ---------- Stage 4B: 两阶段课程微调 (Elite 10ep 铺底 -> 提取完整含 enc_q 权重 -> Ultra-Pure 256 6ep 半学习率精修) ----------
cur_p1_sec, _, cur_p1_log = run_s2_stage(
    "crown_cur_p1", f"{{speaker}}_cur_p1", opt_cur_p1,
    epochs=10, save_every=5, lr=0.0001,
    pre_g=str(pt_dir / "v2Pro" / "s2Gv2ProPlus.pth"),
    pre_d=str(pt_dir / "v2Pro" / "s2Dv2ProPlus.pth"),
)

raw_g_path = cur_p1_log / "G_233333333333.pth"
raw_d_path = cur_p1_log / "D_233333333333.pth"
assert raw_g_path.is_file() and raw_d_path.is_file(), f"课程 Phase 1 完整检查点缺失: {{raw_g_path}}"

def _export_bridge_ckpt(src_path: Path, dst_path: Path):
    obj = torch.load(str(src_path), map_location="cpu", weights_only=False)
    sd = obj.get("model") or obj.get("weight") or obj
    cleaned = {{k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}}
    torch.save({{"weight": cleaned}}, str(dst_path))
    return len(cleaned)

n_g = _export_bridge_ckpt(raw_g_path, Path("/content/cur_p1_G.pth"))
n_d = _export_bridge_ckpt(raw_d_path, Path("/content/cur_p1_D.pth"))
print(f"[crown-bridge] 已完整桥接 Phase 1 训练态权重 (含 enc_q 与判别器): G={{n_g}} tensors, D={{n_d}} tensors", flush=True)

cur_p2_sec, cur_p2_pths, _ = run_s2_stage(
    "crown_cur_p2", f"{{speaker}}_crown_cur", opt_ultra,
    epochs=6, save_every=2, lr=0.00004,
    pre_g="/content/cur_p1_G.pth",
    pre_d="/content/cur_p1_D.pth",
)
assert cur_p2_pths, "课程 Phase 2 未产出权重"
cur_map = {{}}
for pth in cur_p2_pths:
    ep = _epoch_num(pth)
    if ep in (4, 6) or pth == cur_p2_pths[-1]:
        dst = deliver_dir / "weights" / "v2ProPlus_curriculum" / pth.name
        shutil.copy2(pth, dst)
        cur_map[ep] = str(dst)
print(f"[crown-cur-p2] 保留课程权重档位: {{sorted(cur_map.keys())}}", flush=True)

# ---------- Stage 5: 流式执行消融推理与 Best-of-3 多籽池 ----------
refs_meta = json.loads((Path("/content/gsv_data/refs/refs.json")).read_text(encoding="utf-8"))
refs_map = {{
    item["ref_file"]: {{
        "path": str((Path("/content/gsv_data/refs") / item["ref_file"]).resolve()),
        "text": item["text"],
    }}
    for item in refs_meta
}}

s1_16 = s1_map.get(16) or s1_map[min(s1_map)]
s1_20 = s1_map.get(20) or s1_map[sorted(s1_map)[len(s1_map)//2]]
s1_22 = s1_map.get(22) or s1_map[max(s1_map)]
cur_4 = cur_map.get(4) or cur_map[min(cur_map)]
cur_6 = cur_map.get(6) or cur_map[max(cur_map)]

fixed_ref = "ref_05_scold_tsukkomi.wav"
jobs = [
    {{"label": "crown_dpo16_elite12_fusion", "s1_ckpt": s1_16, "s2_ckpt": elite_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo16_elite12_director", "s1_ckpt": s1_16, "s2_ckpt": elite_12, "ref_mode": "director_emo", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo20_elite12_fusion", "s1_ckpt": s1_20, "s2_ckpt": elite_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo20_elite12_director", "s1_ckpt": s1_20, "s2_ckpt": elite_12, "ref_mode": "director_emo", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo22_elite12_fusion", "s1_ckpt": s1_22, "s2_ckpt": elite_12, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo16_cur4_fusion", "s1_ckpt": s1_16, "s2_ckpt": cur_4, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo20_cur4_fusion", "s1_ckpt": s1_20, "s2_ckpt": cur_4, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo20_cur4_director", "s1_ckpt": s1_20, "s2_ckpt": cur_4, "ref_mode": "director_emo", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo20_cur6_fusion", "s1_ckpt": s1_20, "s2_ckpt": cur_6, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 42}},
    {{"label": "crown_dpo20_cur6_director", "s1_ckpt": s1_20, "s2_ckpt": cur_6, "ref_mode": "director_emo", "fixed_ref": fixed_ref, "seed": 42}},
    # Best-of-3 多籽池额外种子
    {{"label": "bo3_cur4_fusion_s777", "out_dir": str(deliver_dir / "bo3_pool" / "cur4_fusion_seed777"), "s1_ckpt": s1_20, "s2_ckpt": cur_4, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 777}},
    {{"label": "bo3_cur4_fusion_s2026", "out_dir": str(deliver_dir / "bo3_pool" / "cur4_fusion_seed2026"), "s1_ckpt": s1_20, "s2_ckpt": cur_4, "ref_mode": "fusion_fixed", "fixed_ref": fixed_ref, "seed": 2026}},
    {{"label": "bo3_elite12_dir_s777", "out_dir": str(deliver_dir / "bo3_pool" / "elite12_director_seed777"), "s1_ckpt": s1_20, "s2_ckpt": elite_12, "ref_mode": "director_emo", "fixed_ref": fixed_ref, "seed": 777}},
    {{"label": "bo3_elite12_dir_s2026", "out_dir": str(deliver_dir / "bo3_pool" / "elite12_director_seed2026"), "s1_ckpt": s1_20, "s2_ckpt": elite_12, "ref_mode": "director_emo", "fixed_ref": fixed_ref, "seed": 2026}},
]

Path("/content/crown_infer_spec.json").write_text(json.dumps({{
    "prompts": prompts,
    "refs_map": refs_map,
    "emotion_route": emo_route,
    "jobs": jobs,
}}, ensure_ascii=False, indent=2), encoding="utf-8")
Path("/content/run_crown_infer.py").write_text({REMOTE_CROWN_INFER_SCRIPT!r}, encoding="utf-8")

run_train([str(venv_py), "/content/run_crown_infer.py"], "crown-infer")

summary = {{
    "speaker": speaker,
    "s1_crown_dpo": {{"train_sec": s1_sec, "weights": {{str(k): Path(v).name for k, v in s1_map.items()}}}},
    "v2ProPlus_elite_aligned": {{"train_sec": elite_sec, "ckpt": Path(elite_12).name}},
    "v2ProPlus_curriculum": {{
        "phase1_sec": cur_p1_sec,
        "phase2_sec": cur_p2_sec,
        "weights": {{str(k): Path(v).name for k, v in cur_map.items()}},
    }},
    "infer_jobs": [j["label"] for j in jobs],
}}
(deliver_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
(deliver_dir / "train_tail.log").write_text(json.dumps(train_logs, ensure_ascii=False, indent=2), encoding="utf-8")

tar_out = Path("/content/gsv_crown_deliverables.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    for item in deliver_dir.iterdir():
        tf.add(item, arcname=item.name)

print(json.dumps({{"stage": "crown_all_done", **summary}}, ensure_ascii=False), flush=True)
print("STAGE_" + "OK:crown_train_infer", flush=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Google Colab 上运行 V5.0 Nocturne Crown 训练")
    parser.add_argument(
        "--dataset-tar",
        type=Path,
        default=ROOT_DIR / "runs" / "v5_gptsovits_crown" / "dataset" / "gsv_crown_dataset.tar.gz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "runs" / "v5_gptsovits_crown" / "artifacts",
    )
    parser.add_argument("--speaker", type=str, default="shionji_yuko")
    parser.add_argument("--gpu", type=str, default="L4", choices=["T4", "L4", "A100", "G4"])
    parser.add_argument("--session", type=str, default="yuko-gsv-crown")
    parser.add_argument("--harvest-session-file", type=Path, default=None)
    args = parser.parse_args()

    if not args.harvest_session_file and not args.dataset_tar.is_file():
        raise FileNotFoundError(f"未找到 Crown 训练数据包：{args.dataset_tar}")

    colab_bin = find_colab_bin()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yuko-colab-crown-") as scratch_str:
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
                raw_sess = json.loads(args.harvest_session_file.read_text(encoding="utf-8"))
                for v in raw_sess.values():
                    if isinstance(v, dict):
                        v["running"] = None
                cfg_file.write_text(json.dumps(raw_sess, ensure_ascii=False, indent=2), encoding="utf-8")
                initial_endpoints = set()
                target_endpoint = _read_session_endpoint(cfg_file, args.session)
                run_colab_cmd(colab_bin, cfg_file, ["status", "-s", args.session], timeout=60, idle_timeout=45)
            else:
                print(f"\n=== [1/5] 分配云端 GPU 实例 (--gpu {args.gpu}, session={args.session}) ===", flush=True)
                run_colab_cmd(colab_bin, cfg_file, ["new", "-s", args.session, "--gpu", args.gpu], timeout=450, idle_timeout=240)
                target_endpoint = _read_session_endpoint(cfg_file, args.session) or target_endpoint
                run_colab_cmd(colab_bin, cfg_file, ["status", "-s", args.session], timeout=60, idle_timeout=45)

                print(f"\n=== [2/5] 上传 Crown 数据包 ({round(args.dataset_tar.stat().st_size / 1048576, 2)} MB) 并构建依赖 ===", flush=True)
                chunked_upload(
                    colab_bin,
                    cfg_file,
                    args.session,
                    args.dataset_tar.resolve(),
                    "/content/gsv_crown_dataset.tar.gz",
                    scratch,
                )
                s1 = scratch / "crown_stage1_setup.py"
                s1.write_text(REMOTE_APEX_STAGE1_SETUP.replace("STAGE_\" + \"OK:apex_setup", "STAGE_\" + \"OK:crown_setup"), encoding="utf-8")
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "1200", "-s", args.session, "-f", str(s1)],
                    expect_marker="STAGE_OK:crown_setup",
                    timeout=2400,
                    idle_timeout=240,
                    retries=2,
                    session_for_retry=args.session,
                )

                print("\n=== [3/5] 执行特征预处理与构建 Elite / Ultra-Pure 视图 ===", flush=True)
                s2 = scratch / "crown_stage2_preprocess.py"
                s2.write_text(make_remote_crown_preprocess_script(args.speaker), encoding="utf-8")
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "900", "-s", args.session, "-f", str(s2)],
                    expect_marker="STAGE_OK:crown_preprocess",
                    timeout=1800,
                    idle_timeout=180,
                    retries=2,
                    session_for_retry=args.session,
                )

                print("\n=== [4/5] 启动深度 S1-DPO + S2两阶段课程微调与 Bo3 推理 ===", flush=True)
                s3 = scratch / "crown_stage3_train_infer.py"
                s3.write_text(make_remote_crown_train_infer_script(args.speaker), encoding="utf-8")
                run_colab_cmd(
                    colab_bin,
                    cfg_file,
                    ["exec", "--timeout", "3600", "-s", args.session, "-f", str(s3)],
                    expect_marker="STAGE_OK:crown_train_infer",
                    timeout=7200,
                    idle_timeout=240,
                    retries=2,
                    session_for_retry=args.session,
                )

            print("\n=== [5/5] 回传全部 Crown 权重与 Bo3 多籽对比样本 ===", flush=True)
            dl_tar = scratch / "gsv_crown_deliverables.tar.gz"
            chunked_download(
                colab_bin,
                cfg_file,
                args.session,
                "/content/gsv_crown_deliverables.tar.gz",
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
            print(f"V5.0 Crown 产物已完整解压至: {args.out_dir.resolve()}", flush=True)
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
