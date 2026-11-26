"""V6.0 Astral Symphony 阶段 2：在 Colab L4 训练角色专属 32kHz -> 48kHz 频带超分器。

流程：
1. 打包 `Elite-320` 原生 48kHz 单声道干声片段 + `app/dsp/hifi_bwe.py` 为轻量上传包；
2. 通过 `colab new --session v6bwe --gpu L4` 申请 Colab L4 会话（始终遵循心跳流式打印，且 finally 强制 `colab stop`）；
3. 通过配对退化 `48kHz -> 32kHz(Kaiser-sinc) -> 48kHz` 构造零失真对齐真值，
   使用聚焦 `14kHz~24kHz` 子带的多分辨率 STFT + 高频对数谱距离 (`HF-LSD`) 联合训练 `YukoHiFiBWE` 40 个 epoch；
4. 回传最优权重至 `runs/v6_astral_symphony/artifacts/weights/yuko_bwe_48k.pt`
   与训练评估报告 `runs/v6_astral_symphony/artifacts/bwe_train_summary.json`。
"""

from __future__ import annotations

import json
import re
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
V5_GSV = ROOT / "runs" / "v5_gptsovits_crown" / "dataset" / "gsv_data"
V6_ROOT = ROOT / "runs" / "v6_astral_symphony"
V6_WEIGHTS = V6_ROOT / "artifacts" / "weights"
BWE_PY = ROOT / "app" / "dsp" / "hifi_bwe.py"
SESSION_NAME = "v6bwe"


def _run_cmd(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        encoding="utf-8",
        timeout=timeout,
    )


def _pack_dataset_and_code(bundle_path: Path) -> dict[str, Any]:
    elite_list: list[str] = json.loads((V5_GSV / "elite_wavs.json").read_text(encoding="utf-8"))
    wavs_dir = V5_GSV / "wavs"
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    included = 0
    total_bytes = 0
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(BWE_PY, arcname="hifi_bwe.py")
        for fn in elite_list:
            p = wavs_dir / fn
            if p.exists():
                tar.add(p, arcname=f"wavs/{fn}")
                included += 1
                total_bytes += p.stat().st_size
    return {
        "elite_requested": len(elite_list),
        "elite_packed": included,
        "raw_wav_mb": round(total_bytes / (1024 * 1024), 2),
        "bundle_mb": round(bundle_path.stat().st_size / (1024 * 1024), 2),
    }


def _stop_all_colab_sessions() -> None:
    _run_cmd(["colab", "stop", "-s", SESSION_NAME], timeout=30)
    proc = _run_cmd(["colab", "sessions"], timeout=30)
    for line in proc.stdout.splitlines():
        s = line.strip()
        if not s or s.startswith("Name") or s.startswith("-") or "No active sessions" in s:
            continue
        # 解析会话名称列
        m = re.match(r"^([A-Za-z0-9._-]+)\s+", s)
        if m:
            _run_cmd(["colab", "stop", "-s", m.group(1)], timeout=30)


def _acquire_l4_session() -> str:
    _stop_all_colab_sessions()
    last_err = ""
    for attempt in range(1, 5):
        proc = _run_cmd(["colab", "new", "-s", SESSION_NAME, "--gpu", "L4"], timeout=180)
        if proc.returncode == 0:
            return SESSION_NAME
        last_err = (proc.stderr or proc.stdout).strip()
        time.sleep(5 * attempt)
    raise RuntimeError(f"无法申请 Colab L4 会话: {last_err}")


REMOTE_TRAIN_SCRIPT = r'''
import json, math, os, pathlib, tarfile, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

part_files = sorted(pathlib.Path("/content").glob("part_*"))
if part_files:
    with open("/content/v6_bwe_bundle.tar.gz", "wb") as out_f:
        for pf in part_files:
            out_f.write(pf.read_bytes())
            pf.unlink(missing_ok=True)
    print(f"[Colab] Merged {len(part_files)} parts -> {os.path.getsize('/content/v6_bwe_bundle.tar.gz')} bytes", flush=True)

with tarfile.open("/content/v6_bwe_bundle.tar.gz", "r:gz") as tar:
    tar.extractall("/content/v6_bwe")

import sys
sys.path.insert(0, "/content/v6_bwe")
from hifi_bwe import (
    BWE_BAND_CUTOFF_HZ,
    BWE_SAMPLE_RATE,
    SOURCE_SAMPLE_RATE,
    YukoHiFiBWE,
    compute_hf_band_ratio_db,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print(f"[Colab] Device={device}, GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

wav_paths = sorted(Path("/content/v6_bwe/wavs").glob("*.wav"))
clips = []
for p in wav_paths:
    x, sr = sf.read(str(p), dtype="float32", always_2d=False)
    if getattr(x, "ndim", 1) > 1:
        x = x.mean(axis=1)
    if sr != BWE_SAMPLE_RATE:
        continue
    if len(x) >= int(1.0 * BWE_SAMPLE_RATE):
        clips.append((p.name, x))

rng = np.random.default_rng(42)
indices = np.arange(len(clips))
rng.shuffle(indices)
n_val = max(24, int(len(clips) * 0.12))
val_idx = set(indices[:n_val].tolist())
train_clips = [clips[i] for i in range(len(clips)) if i not in val_idx]
val_clips = [clips[i] for i in range(len(clips)) if i in val_idx]
print(f"[Colab] Loaded 48kHz clips: total={len(clips)}, train={len(train_clips)}, val={len(val_clips)}", flush=True)

stft_specs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
windows = {n: torch.hann_window(n, device=device) for _, _, n in stft_specs}

def hf_mr_stft_loss(pred: torch.Tensor, target: torch.Tensor):
    p = pred.squeeze(1)
    t = target.squeeze(1)
    total_sc = 0.0
    total_mag = 0.0
    total_lsd_hf = 0.0
    for n_fft, hop, win_len in stft_specs:
        win = windows[win_len]
        sp = torch.stft(p, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
        st = torch.stft(t, n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True)
        mp = torch.abs(sp) + 1e-7
        mt = torch.abs(st) + 1e-7
        freqs = torch.linspace(0.0, BWE_SAMPLE_RATE / 2.0, mp.shape[1], device=device)
        hf_mask = (freqs >= 13500.0).view(1, -1, 1)
        hf_pure = (freqs >= 15800.0).view(1, -1, 1)

        mp_hf = mp * hf_mask
        mt_hf = mt * hf_mask
        sc = torch.norm(mt_hf - mp_hf, p="fro") / (torch.norm(mt_hf, p="fro") + 1e-6)
        log_diff = torch.abs(torch.log(mt.clamp_min(1e-6)) - torch.log(mp.clamp_min(1e-6)))
        mag = (log_diff * hf_mask).sum() / (hf_mask.sum() * mp.shape[0] * mp.shape[2] + 1e-6)
        lsd_pure = (log_diff * hf_pure).sum() / (hf_pure.sum() * mp.shape[0] * mp.shape[2] + 1e-6)
        total_sc = total_sc + sc
        total_mag = total_mag + mag
        total_lsd_hf = total_lsd_hf + lsd_pure
    n = float(len(stft_specs))
    return (total_sc / n) + 1.5 * (total_mag / n), (total_lsd_hf / n)

def degrade_pair(clean_48k: torch.Tensor) -> torch.Tensor:
    down_32k = torchaudio.functional.resample(
        clean_48k,
        orig_freq=BWE_SAMPLE_RATE,
        new_freq=SOURCE_SAMPLE_RATE,
        lowpass_filter_width=24,
        rolloff=0.985,
        resampling_method="sinc_interp_kaiser",
    )
    up_48k = torchaudio.functional.resample(
        down_32k,
        orig_freq=SOURCE_SAMPLE_RATE,
        new_freq=BWE_SAMPLE_RATE,
        lowpass_filter_width=24,
        rolloff=0.985,
        resampling_method="sinc_interp_kaiser",
    )
    if up_48k.shape[-1] > clean_48k.shape[-1]:
        up_48k = up_48k[..., :clean_48k.shape[-1]]
    elif up_48k.shape[-1] < clean_48k.shape[-1]:
        up_48k = F.pad(up_48k, (0, clean_48k.shape[-1] - up_48k.shape[-1]))
    return up_48k

model = YukoHiFiBWE(channels=48, num_blocks=6, cutoff_hz=BWE_BAND_CUTOFF_HZ, hp_taps=385, res_scale=0.35).to(device)
param_count = sum(p.numel() for p in model.parameters())
print(f"[Colab] YukoHiFiBWE params={param_count:,}", flush=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.8, 0.99), weight_decay=1e-4)
epochs = 40
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

seg_len = int(0.8 * BWE_SAMPLE_RATE)
batch_size = 16
steps_per_epoch = 32

model.eval()
base_lsds = []
base_hf_ratios = []
gt_hf_ratios = []
with torch.no_grad():
    for _, x_np in val_clips:
        start = max(0, (len(x_np) - seg_len) // 2)
        seg = torch.from_numpy(x_np[start : start + seg_len]).to(device).unsqueeze(0)
        deg = degrade_pair(seg)
        _, lsd_b = hf_mr_stft_loss(deg.unsqueeze(1), seg.unsqueeze(1))
        base_lsds.append(float(lsd_b.item()))
        base_hf_ratios.append(compute_hf_band_ratio_db(deg.squeeze(0).cpu().numpy(), BWE_SAMPLE_RATE))
        gt_hf_ratios.append(compute_hf_band_ratio_db(seg.squeeze(0).cpu().numpy(), BWE_SAMPLE_RATE))
baseline_hf_lsd = float(np.mean(base_lsds))
print(f"[Colab] Baseline (sinc 32k->48k) HF-LSD={baseline_hf_lsd:.4f}, hf_ratio_db={np.mean(base_hf_ratios):.2f} vs GT={np.mean(gt_hf_ratios):.2f}", flush=True)

best_val_lsd = 999.0
best_state = None
last_beat = time.time()

for ep in range(1, epochs + 1):
    model.train()
    ep_losses = []
    for _ in range(steps_per_epoch):
        batch_segs = []
        for _ in range(batch_size):
            _, clip = train_clips[int(rng.integers(0, len(train_clips)))]
            if len(clip) <= seg_len:
                pad_c = np.pad(clip, (0, seg_len - len(clip)))
                batch_segs.append(pad_c)
            else:
                st = int(rng.integers(0, len(clip) - seg_len))
                batch_segs.append(clip[st : st + seg_len])
        clean = torch.from_numpy(np.stack(batch_segs)).to(device)
        with torch.no_grad():
            deg = degrade_pair(clean)
        pred = model(deg.unsqueeze(1))
        loss_stft, loss_lsd = hf_mr_stft_loss(pred, clean.unsqueeze(1))
        low_diff = F.l1_loss(pred, deg.unsqueeze(1))
        loss = loss_stft + 0.05 * low_diff

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ep_losses.append(float(loss.item()))

    scheduler.step()
    model.eval()
    val_lsds = []
    val_hf_ratios = []
    low_deltas = []
    with torch.no_grad():
        for _, x_np in val_clips:
            start = max(0, (len(x_np) - seg_len) // 2)
            seg = torch.from_numpy(x_np[start : start + seg_len]).to(device).unsqueeze(0)
            deg = degrade_pair(seg).unsqueeze(1)
            pred = model(deg)
            _, v_lsd = hf_mr_stft_loss(pred, seg.unsqueeze(1))
            val_lsds.append(float(v_lsd.item()))
            pred_np = pred.squeeze().cpu().numpy()
            deg_np = deg.squeeze().cpu().numpy()
            val_hf_ratios.append(compute_hf_band_ratio_db(pred_np, BWE_SAMPLE_RATE))
            f_p = np.fft.rfft(pred_np)
            f_d = np.fft.rfft(deg_np)
            freqs = np.fft.rfftfreq(len(deg_np), d=1.0 / BWE_SAMPLE_RATE)
            mask_lo = freqs <= 14000.0
            rel_err = np.linalg.norm(f_p[mask_lo] - f_d[mask_lo]) / (np.linalg.norm(f_d[mask_lo]) + 1e-9)
            low_deltas.append(float(rel_err))

    mean_val_lsd = float(np.mean(val_lsds))
    if mean_val_lsd < best_val_lsd:
        best_val_lsd = mean_val_lsd
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if ep == 1 or ep % 5 == 0 or (time.time() - last_beat >= 18):
        print(
            f"[Epoch {ep:02d}/{epochs}] train_loss={np.mean(ep_losses):.4f} "
            f"val_hf_lsd={mean_val_lsd:.4f} (best={best_val_lsd:.4f}, base={baseline_hf_lsd:.4f}) "
            f"pred_hf_db={np.mean(val_hf_ratios):.2f} low_band_drift={np.max(low_deltas):.2e}",
            flush=True,
        )
        last_beat = time.time()

out_dir = Path("/content/v6_bwe_out")
out_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = out_dir / "yuko_bwe_48k.pt"
torch.save(
    {
        "version": "v6_astral_symphony",
        "model_config": {
            "channels": 48,
            "num_blocks": 6,
            "cutoff_hz": BWE_BAND_CUTOFF_HZ,
            "hp_taps": 385,
            "res_scale": 0.35,
        },
        "state_dict": best_state,
    },
    str(ckpt_path),
)
summary = {
    "train_clips": len(train_clips),
    "val_clips": len(val_clips),
    "epochs": epochs,
    "params": param_count,
    "baseline_hf_lsd": round(baseline_hf_lsd, 4),
    "best_val_hf_lsd": round(best_val_lsd, 4),
    "hf_lsd_reduction_pct": round((baseline_hf_lsd - best_val_lsd) / max(baseline_hf_lsd, 1e-6) * 100.0, 2),
    "baseline_hf_ratio_db": round(float(np.mean(base_hf_ratios)), 2),
    "gt_hf_ratio_db": round(float(np.mean(gt_hf_ratios)), 2),
}
(out_dir / "bwe_train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("SUMMARY_JSON:" + json.dumps(summary, ensure_ascii=False), flush=True)
'''


def _upload_chunked(sess: str, local_file: Path, remote_dir: str, chunk_mb: int = 18) -> None:
    """将大体积压缩包按 18MB 分卷上传至 Colab 并合并，避免单次大请求连接重置 (WinError 10054)。"""
    chunk_bytes = chunk_mb * 1024 * 1024
    data = local_file.read_bytes()
    total_parts = (len(data) + chunk_bytes - 1) // chunk_bytes
    part_dir = local_file.parent / "tmp_bwe_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    remote_parts: list[str] = []
    try:
        for i in range(total_parts):
            pfile = part_dir / f"part_{i:02d}"
            pfile.write_bytes(data[i * chunk_bytes : (i + 1) * chunk_bytes])
            rpath = f"{remote_dir}/part_{i:02d}"
            remote_parts.append(rpath)
            ok = False
            last_err = ""
            for attempt in range(1, 4):
                up = _run_cmd(["colab", "upload", "-s", sess, str(pfile), rpath], timeout=180)
                if up.returncode == 0:
                    ok = True
                    break
                last_err = (up.stderr or up.stdout).strip()
                time.sleep(3 * attempt)
            if not ok:
                raise RuntimeError(f"分卷 {i+1}/{total_parts} 上传失败: {last_err}")
            print(f"[Colab] 分卷上传 {i+1}/{total_parts} ({round(pfile.stat().st_size / 1048576, 1)} MB) 完成", flush=True)
    finally:
        for pf in part_dir.glob("part_*"):
            pf.unlink(missing_ok=True)
        try:
            part_dir.rmdir()
        except OSError:
            pass


def main() -> None:
    bundle = V6_ROOT / "tmp_bwe_bundle.tar.gz"
    pack_info = _pack_dataset_and_code(bundle)
    print("[Local] 打包 Elite-320 原片完成:", json.dumps(pack_info, ensure_ascii=False), flush=True)

    V6_WEIGHTS.mkdir(parents=True, exist_ok=True)
    sess = _acquire_l4_session()
    print(f"[Colab] 已拿到 L4 会话: {sess}", flush=True)

    remote_py_local = V6_ROOT / "tmp_train_bwe_remote.py"
    remote_py_local.write_text(REMOTE_TRAIN_SCRIPT, encoding="utf-8")

    try:
        _upload_chunked(sess, bundle, "/content", chunk_mb=18)
        print("[Colab] 数据包上传并合并成功，启动 L4 训练脚本（实时心跳监控）...", flush=True)

        proc = subprocess.Popen(
            ["colab", "exec", "-s", sess, "-f", str(remote_py_local), "--timeout", "240"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
        rc = proc.wait(timeout=900)
        if rc != 0:
            raise RuntimeError(f"Colab BWE 训练异常退出 rc={rc}")

        dl1 = _run_cmd(
            ["colab", "download", "-s", sess, "/content/v6_bwe_out/yuko_bwe_48k.pt", str(V6_WEIGHTS / "yuko_bwe_48k.pt")],
            timeout=120,
        )
        dl2 = _run_cmd(
            [
                "colab",
                "download",
                "-s",
                sess,
                "/content/v6_bwe_out/bwe_train_summary.json",
                str(V6_ROOT / "artifacts" / "bwe_train_summary.json"),
            ],
            timeout=60,
        )
        if dl1.returncode != 0 or dl2.returncode != 0:
            raise RuntimeError(f"回传 BWE 产物失败: {dl1.stderr or dl1.stdout} / {dl2.stderr or dl2.stdout}")
        print("[Local] 已回传 yuko_bwe_48k.pt 与训练报告！", flush=True)
    finally:
        _stop_all_colab_sessions()
        bundle.unlink(missing_ok=True)
        remote_py_local.unlink(missing_ok=True)
        print("[Colab] 已确保回收所有活跃 GPU 会话。", flush=True)


if __name__ == "__main__":
    main()
