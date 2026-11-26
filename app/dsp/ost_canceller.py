"""无损 OST/OP/ED 曲库扫描、两级自适应物理抵消与整集 ost_clean 底盘生成器。"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..media.episode_assets import ensure_peaks_pyramid, episode_asset_paths
from ..media.ffmpeg import check_cancel, ffmpeg_base, safe_output, temp_sibling

SEARCH_SR = 8000
VOCAL_OST_KEYWORDS = ("teddy", "alice in computer room", "あすなろ", "カワルミライ", "99 neets")


def is_vocal_track(title: str) -> bool:
    low = title.lower()
    if "(inst" in low or "off vocal" in low or "karaoke" in low:
        return False
    return any(k in low for k in VOCAL_OST_KEYWORDS)


def parse_cue_tracks(cue_path: Path) -> list[dict[str, Any]]:
    """解析 CUE 文件曲目起始时间（MM:SS:FF，75 帧/秒）。"""
    if not cue_path.is_file():
        return []
    raw_bytes = cue_path.read_bytes()
    text = ""
    for enc in ("utf-8-sig", "utf-8", "cp932", "gbk"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text:
        text = raw_bytes.decode("utf-8", errors="replace")

    tracks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in text.splitlines():
        s = line.strip()
        m_trk = re.match(r"^TRACK\s+(\d+)\s+AUDIO", s, re.I)
        if m_trk:
            if cur is not None:
                tracks.append(cur)
            cur = {"track": int(m_trk.group(1)), "title": f"Track {m_trk.group(1)}", "start_sec": 0.0}
            continue
        if cur is None:
            continue
        m_title = re.match(r'^TITLE\s+"(.+)"', s, re.I)
        if m_title:
            cur["title"] = m_title.group(1)
            continue
        m_idx = re.match(r"^INDEX\s+01\s+(\d+):(\d+):(\d+)", s, re.I)
        if m_idx:
            mm, ss, ff = int(m_idx.group(1)), int(m_idx.group(2)), int(m_idx.group(3))
            cur["start_sec"] = mm * 60.0 + ss + ff / 75.0
    if cur is not None:
        tracks.append(cur)
    return tracks


def load_ost_catalog(ost_dir: Path) -> dict[str, dict[str, Any]]:
    """扫描目录下所有无损 FLAC / WAV 参考曲库及 CUE 曲目表。"""
    root = Path(ost_dir)
    if not root.is_dir():
        return {}
    catalog: dict[str, dict[str, Any]] = {}
    files = sorted([*root.glob("*.flac"), *root.glob("*.wav")])
    for media_file in files:
        tracks = parse_cue_tracks(media_file.with_suffix(".cue"))
        catalog[media_file.name] = {
            "path": media_file,
            "tracks": tracks or [{"track": 1, "title": media_file.stem, "start_sec": 0.0}],
        }
    return catalog


def scan_ost_library(ost_dir: Path) -> dict[str, Any]:
    """返回前端展示用的 OST 曲库专辑与曲目清单。"""
    catalog = load_ost_catalog(ost_dir)
    albums: list[dict[str, Any]] = []
    total_tracks = 0
    vocal_tracks = 0
    for album_name, info in catalog.items():
        trks = []
        for t in info["tracks"]:
            title = f"{t['track']:02d}. {t['title']}"
            is_v = is_vocal_track(t["title"])
            total_tracks += 1
            if is_v:
                vocal_tracks += 1
            trks.append({
                "track": t["track"],
                "title": t["title"],
                "display_title": title,
                "start_sec": round(float(t["start_sec"]), 2),
                "is_vocal_bgm": is_v,
            })
        albums.append({
            "album": album_name,
            "path": str(info["path"]),
            "track_count": len(trks),
            "tracks": trks,
        })
    return {
        "ost_dir": str(ost_dir),
        "ready": len(albums) > 0,
        "album_count": len(albums),
        "track_count": total_tracks,
        "vocal_track_count": vocal_tracks,
        "albums": albums,
    }


def _decode_ffmpeg_f32(
    path: Path,
    sr: int = 48000,
    channels: int = 2,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> np.ndarray:
    cmd = [*ffmpeg_base()]
    if start_sec is not None:
        cmd.extend(["-ss", f"{max(0.0, start_sec):.6f}"])
    cmd.extend(["-i", str(path)])
    if duration_sec is not None:
        cmd.extend(["-t", f"{duration_sec:.6f}"])
    cmd.extend(["-af", f"aresample=resampler=soxr:precision=28:osf=flt,aresample={sr}"])
    cmd.extend(["-ac", str(channels), "-ar", str(sr), "-f", "f32le", "pipe:1"])
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run(cmd, capture_output=True, check=True, creationflags=flags)
    arr = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if channels > 1:
        arr = arr.reshape(-1, channels)
    return arr


def _downsample_to_8k(mono: np.ndarray, src_sr: int) -> np.ndarray:
    """分块低通抗混叠降采样至 8kHz（恒定内存 < 60MB，杜绝长整集单次 FFT MemoryError）。"""
    factor = max(1, round(src_sr / SEARCH_SR))
    n = (len(mono) // factor) * factor
    if n <= 0:
        return np.zeros(0, dtype=np.float32)

    chunk_n = max(factor, ((120 * src_sr) // factor) * factor)
    pad = 2048 * factor
    out_parts: list[np.ndarray] = []
    for pos in range(0, n, chunk_n):
        end = min(n, pos + chunk_n)
        a = max(0, pos - pad)
        b = min(n, end + pad)
        blk = np.asarray(mono[a:b], dtype=np.float32)
        m = len(blk)
        spec = np.fft.rfft(blk)
        freqs = np.fft.rfftfreq(m, d=1.0 / float(src_sr))
        spec[freqs > 3600.0] = 0.0
        filtered = np.fft.irfft(spec, n=m)
        rel_s = pos - a
        rel_e = end - a
        out_parts.append(filtered[rel_s:rel_e:factor].astype(np.float32))
    return np.ascontiguousarray(np.concatenate(out_parts), dtype=np.float32)


def _gcc_phat_lag(ref_mono: np.ndarray, tgt_mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    n_fft = 1 << (len(ref_mono) + len(tgt_mono) - 1).bit_length()
    spec_r = np.fft.rfft(ref_mono.astype(np.float64), n=n_fft)
    spec_t = np.fft.rfft(tgt_mono.astype(np.float64), n=n_fft)
    cross = spec_r * np.conj(spec_t)
    mag = np.abs(cross)
    eps = 1e-8 * (float(np.mean(mag)) + 1e-12)
    cc = np.fft.irfft(cross / (mag + eps), n=n_fft)
    valid_len = max(1, len(ref_mono) - len(tgt_mono) + 1)
    valid = cc[:valid_len]
    idx = int(np.argmax(valid))
    peak = float(valid[idx])
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med))) + 1e-12
    snr_mad = (peak - med) / mad

    frac = 0.0
    if 0 < idx < valid_len - 1:
        y0, y1, y2 = float(valid[idx - 1]), float(valid[idx]), float(valid[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    return (idx + frac) / float(sr), peak, snr_mad


def _atomic_replace(src: Path, dst: Path, retries: int = 15, delay: float = 0.2) -> None:
    """在 Windows 读取并发场景下带短重试的原子替换，防止瞬时读取锁误报。"""
    last_err: OSError | None = None
    for i in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            if i + 1 < retries:
                time.sleep(delay)
    if last_err is not None:
        raise last_err


def _fractional_align_48k(ref_48k: np.ndarray, tgt_48k: np.ndarray, sr: int = 48000) -> tuple[np.ndarray, float, float]:
    ref_m = ref_48k.mean(axis=1) if ref_48k.ndim == 2 else ref_48k
    tgt_m = tgt_48k.mean(axis=1) if tgt_48k.ndim == 2 else tgt_48k

    head_n = 25 * sr
    if len(tgt_m) > head_n:
        tgt_probe = tgt_m[:head_n]
        ref_probe = ref_m[: min(len(ref_m), head_n + 8 * sr)]
        off_sec, _, snr_48k = _gcc_phat_lag(ref_probe, tgt_probe, sr)
        if snr_48k < 25.0:
            mid_t = (len(tgt_m) - head_n) // 2
            ref_lo = max(0, mid_t - 2 * sr)
            ref_hi = min(len(ref_m), mid_t + head_n + 8 * sr)
            if ref_hi - ref_lo > head_n:
                loc_off, _, snr_mid = _gcc_phat_lag(ref_m[ref_lo:ref_hi], tgt_m[mid_t : mid_t + head_n], sr)
                off_mid = (ref_lo / float(sr) + loc_off) - (mid_t / float(sr))
                if snr_mid > snr_48k and off_mid >= 0.0:
                    off_sec, snr_48k = off_mid, snr_mid
    else:
        off_sec, _, snr_48k = _gcc_phat_lag(ref_m, tgt_m, sr)

    exact_start = max(0.0, off_sec * float(sr))
    int_shift = int(np.floor(exact_start))
    frac = exact_start - float(int_shift)

    sub_end = min(len(ref_48k), int_shift + len(tgt_48k) + 256)
    sub_ref = ref_48k[int_shift:sub_end]
    aligned = np.zeros_like(tgt_48k, dtype=np.float32)
    if len(sub_ref) == 0:
        return aligned, off_sec, snr_48k

    n_shift_fft = 1 << len(sub_ref).bit_length()
    freqs = np.fft.rfftfreq(n_shift_fft, d=1.0)
    phase = np.exp(1j * 2.0 * np.pi * freqs * frac)
    ch_count = tgt_48k.shape[1] if tgt_48k.ndim == 2 else 1
    copy_n = min(len(tgt_48k), len(sub_ref))
    for ch in range(ch_count):
        col = sub_ref[:, ch] if sub_ref.ndim == 2 else sub_ref
        spec = np.fft.rfft(col.astype(np.float64), n=n_shift_fft)
        shifted = np.fft.irfft(spec * phase, n=n_shift_fft)
        if aligned.ndim == 2:
            aligned[:copy_n, ch] = shifted[:copy_n].astype(np.float32)
        else:
            aligned[:copy_n] = shifted[:copy_n].astype(np.float32)
    return aligned, off_sec, snr_48k


def _stft_matrix(sig: np.ndarray, n_fft: int = 4096, hop: int = 512) -> tuple[np.ndarray, int]:
    n_orig, ch = sig.shape
    pad = n_fft
    padded = np.pad(np.asarray(sig, dtype=np.float32), ((pad, pad), (0, 0)))
    win = np.hanning(n_fft).astype(np.float32)[None, :]
    n_frames = 1 + (len(padded) - n_fft) // hop
    out = np.empty((n_frames, n_fft // 2 + 1, ch), dtype=np.complex64)
    block = 1024
    for c in range(ch):
        frames = np.lib.stride_tricks.sliding_window_view(padded[:, c], n_fft)[::hop]
        for i in range(0, n_frames, block):
            j = min(n_frames, i + block)
            out[i:j, :, c] = np.fft.rfft(frames[i:j] * win, axis=1).astype(np.complex64)
    return out, n_orig


def _istft_matrix(spec: np.ndarray, n_orig: int, n_fft: int = 4096, hop: int = 512) -> np.ndarray:
    n_frames, _, ch = spec.shape
    win = np.hanning(n_fft).astype(np.float32)
    win2 = win * win
    out_len = (n_frames - 1) * hop + n_fft
    out = np.zeros((out_len, ch), dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    for t in range(n_frames):
        s = t * hop
        norm[s : s + n_fft] += win2
    norm = np.maximum(norm, 1e-12)
    block = 1024
    for c in range(ch):
        for i in range(0, n_frames, block):
            j = min(n_frames, i + block)
            tf_blk = np.fft.irfft(spec[i:j, :, c], n=n_fft, axis=1).astype(np.float32) * win[None, :]
            for k in range(j - i):
                s = (i + k) * hop
                out[s : s + n_fft, c] += tf_blk[k]
        out[:, c] /= norm
    pad = n_fft
    return np.ascontiguousarray(out[pad : pad + n_orig, :], dtype=np.float32)


def _boxcar_time_smooth(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr
    n = arr.shape[0]
    padded = np.zeros((n + 1, *arr.shape[1:]), dtype=np.float64)
    np.cumsum(arr, axis=0, dtype=np.float64, out=padded[1:])
    idx = np.arange(n)
    lo = np.maximum(0, idx - radius)
    hi = np.minimum(n, idx + radius + 1)
    return padded[hi] - padded[lo]


def adaptive_ost_cancel_v2(
    tgt: np.ndarray,
    ref_aligned: np.ndarray,
    sr: int = 48000,
    n_fft: int = 4096,
    hop: int = 512,
) -> np.ndarray:
    """两级物理抵消：Stage1 全局 2x2 复数 EQ 矩阵(5 轮 IRLS) + Stage2 四频段 Ducking 包络追踪。"""
    Y, n_orig = _stft_matrix(tgt, n_fft=n_fft, hop=hop)
    X, _ = _stft_matrix(ref_aligned, n_fft=n_fft, hop=hop)
    n_frames, n_bins, _ = Y.shape
    block = 1024

    sum_xx = np.zeros(n_bins, dtype=np.float64)
    for i in range(0, n_frames, block):
        j = min(n_frames, i + block)
        xb0 = X[i:j, :, 0]
        xb1 = X[i:j, :, 1]
        sum_xx += np.sum(
            xb0.real * xb0.real + xb0.imag * xb0.imag + xb1.real * xb1.real + xb1.imag * xb1.imag,
            axis=0,
            dtype=np.float64,
        )
    reg = 1e-5 * (sum_xx / max(1, n_frames) + 1e-12)

    w = np.ones((n_frames, n_bins), dtype=np.float32)
    Z = np.zeros_like(Y)
    res1_pow = np.empty((n_frames, n_bins), dtype=np.float32)

    for irls_it in range(5):
        a00 = reg.copy()
        a11 = reg.copy()
        a01 = np.zeros(n_bins, dtype=np.complex128)
        b00 = np.zeros(n_bins, dtype=np.complex128)
        b10 = np.zeros(n_bins, dtype=np.complex128)
        b01 = np.zeros(n_bins, dtype=np.complex128)
        b11 = np.zeros(n_bins, dtype=np.complex128)

        for i in range(0, n_frames, block):
            j = min(n_frames, i + block)
            wb = w[i:j]
            xb0 = X[i:j, :, 0]
            xb1 = X[i:j, :, 1]
            yb0 = Y[i:j, :, 0]
            yb1 = Y[i:j, :, 1]
            c0 = np.conj(xb0)
            c1 = np.conj(xb1)

            a00 += np.sum(wb * (xb0.real * xb0.real + xb0.imag * xb0.imag), axis=0, dtype=np.float64)
            a11 += np.sum(wb * (xb1.real * xb1.real + xb1.imag * xb1.imag), axis=0, dtype=np.float64)
            a01 += np.sum(wb * (xb1 * c0), axis=0, dtype=np.complex128)
            b00 += np.sum(wb * (c0 * yb0), axis=0, dtype=np.complex128)
            b10 += np.sum(wb * (c1 * yb0), axis=0, dtype=np.complex128)
            b01 += np.sum(wb * (c0 * yb1), axis=0, dtype=np.complex128)
            b11 += np.sum(wb * (c1 * yb1), axis=0, dtype=np.complex128)

        a10 = np.conj(a01)
        det = a00 * a11 - a01 * a10
        safe_det = np.where(np.abs(det) > 1e-18, det, 1e-18)
        h00 = (a11 * b00 - a01 * b10) / safe_det
        h01 = (-a10 * b00 + a00 * b10) / safe_det
        h10 = (a11 * b01 - a01 * b11) / safe_det
        h11 = (-a10 * b01 + a00 * b11) / safe_det

        for h_ref in (h00, h01, h10, h11):
            mag = np.abs(h_ref)
            h_ref *= np.minimum(1.0, 2.5 / np.maximum(mag, 1e-12))

        h00_32 = h00.astype(np.complex64)[None, :]
        h01_32 = h01.astype(np.complex64)[None, :]
        h10_32 = h10.astype(np.complex64)[None, :]
        h11_32 = h11.astype(np.complex64)[None, :]

        for i in range(0, n_frames, block):
            j = min(n_frames, i + block)
            xb0 = X[i:j, :, 0]
            xb1 = X[i:j, :, 1]
            z0 = h00_32 * xb0 + h01_32 * xb1
            z1 = h10_32 * xb0 + h11_32 * xb1
            Z[i:j, :, 0] = z0
            Z[i:j, :, 1] = z1
            if irls_it < 4:
                r0 = Y[i:j, :, 0] - z0
                r1 = Y[i:j, :, 1] - z1
                res1_pow[i:j] = (r0.real * r0.real + r0.imag * r0.imag) + (r1.real * r1.real + r1.imag * r1.imag)

        if irls_it < 4:
            scale1 = np.median(res1_pow, axis=0, keepdims=True) + np.float32(1e-10)
            res1_pow /= np.float32(0.8) * scale1
            res1_pow += np.float32(1.0)
            np.divide(np.float32(1.0), res1_pow, out=w)

    del X, w, res1_pow

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band_edges = [(0.0, 300.0), (300.0, 1500.0), (1500.0, 5000.0), (5000.0, sr * 0.5 + 1.0)]
    duck_radius = max(3, round(0.15 * sr / hop))
    smooth_radius = max(2, round(0.06 * sr / hop))

    z_pow_tf = np.sum(Z.real * Z.real + Z.imag * Z.imag, axis=2)
    zy_real_tf = np.sum(Z.real * Y.real + Z.imag * Y.imag, axis=2)

    for lo_hz, hi_hz in band_edges:
        mask = (freqs >= lo_hz) & (freqs < hi_hz)
        if not np.any(mask):
            continue
        zb = Z[:, mask, :]
        yb = Y[:, mask, :]
        zp_b = z_pow_tf[:, mask]
        zy_b = zy_real_tf[:, mask]
        wb = np.ones_like(zp_b, dtype=np.float32)
        g_t = np.ones(Y.shape[0], dtype=np.float64)

        for _ in range(3):
            num_t = np.sum(wb * zy_b, axis=1, dtype=np.float64)
            den_t = np.sum(wb * zp_b, axis=1, dtype=np.float64)
            num_s = _boxcar_time_smooth(num_t, duck_radius)
            den_s = _boxcar_time_smooth(den_t, duck_radius) + 1e-8 * (float(np.mean(den_t)) + 1e-12)
            g_raw = np.clip(num_s / den_s, 0.0, 1.8)
            g_t = _boxcar_time_smooth(g_raw, smooth_radius) / np.maximum(
                _boxcar_time_smooth(np.ones_like(g_raw), smooth_radius), 1e-6
            )
            g_f32 = g_t.astype(np.float32)[:, None, None]
            res_b = yb - g_f32 * zb
            res_b_pow = np.sum(res_b.real * res_b.real + res_b.imag * res_b.imag, axis=2)
            del res_b
            ref_b = np.median(res_b_pow, axis=0, keepdims=True) + np.float32(1e-10)
            wb = (1.0 / (1.0 + (res_b_pow / (np.float32(0.8) * ref_b)))).astype(np.float32)
            del res_b_pow

        Y[:, mask, :] -= g_t.astype(np.float32)[:, None, None] * zb
        del zb, yb, zp_b, zy_b, wb

    del Z, z_pow_tf, zy_real_tf
    return _istft_matrix(Y, n_orig=n_orig, n_fft=n_fft, hop=hop)


def quiet_gap_db(sig: np.ndarray, sr: int = 48000) -> float:
    win = max(1, round(sr * 0.05))
    n = (len(sig) // win) * win
    if n <= 0:
        return -90.0
    mono = sig[:n].mean(axis=1) if sig.ndim == 2 else sig[:n]
    frame_pow = np.mean(mono.reshape(-1, win) ** 2, axis=1)
    q20 = float(np.mean(np.sort(frame_pow)[: max(1, len(frame_pow) // 5)]))
    return 10.0 * float(np.log10(q20 + 1e-12))


def _track_info_at(tracks: list[dict[str, Any]], album_name: str, abs_off: float) -> tuple[str, bool]:
    trk_name = album_name
    is_v = False
    for trk in tracks:
        if trk["start_sec"] <= abs_off:
            trk_name = f"{trk['track']:02d}. {trk['title']}"
            is_v = is_vocal_track(trk["title"])
        else:
            break
    return trk_name, is_v


def detect_ost_intervals(
    ep_8k: np.ndarray,
    catalog: dict[str, dict[str, Any]],
    win_sec: float = 5.0,
    step_sec: float = 2.5,
    min_snr: float = 28.0,
    cancel: threading.Event | None = None,
    ref_8k_cache: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """8kHz 批量 GCC-PHAT 分曲块恒定偏移轨道聚合扫描：支持强对白穿插连续追踪、循环跳切双轨分离与边界微扩。"""
    win_n = round(win_sec * SEARCH_SR)
    step_n = round(step_sec * SEARCH_SR)
    total_sec = len(ep_8k) / float(SEARCH_SR)
    if len(ep_8k) < win_n:
        windows = [(0.0, ep_8k)]
    else:
        windows = []
        pos = 0
        while pos + win_n <= len(ep_8k):
            windows.append((pos / float(SEARCH_SR), ep_8k[pos : pos + win_n]))
            pos += step_n
        if pos < len(ep_8k) - SEARCH_SR * 2:
            windows.append(((len(ep_8k) - win_n) / float(SEARCH_SR), ep_8k[-win_n:]))

    if not windows:
        return []

    weak_snr = min(15.0, min_snr * 0.6)
    cont_min_snr = min(22.0, min_snr)
    single_min_snr = max(48.0, min_snr * 1.6)
    max_gap_sec = max(5.5, win_sec + 0.5)

    try:
        import torch  # type: ignore

        use_torch = torch.cuda.is_available()
        device = torch.device("cuda") if use_torch else None
    except Exception:
        torch = None
        use_torch = False
        device = None

    batch_size = 32 if use_torch else 16
    w_lens = [len(arr) for _, arr in windows]
    max_w_len = max(w_lens)
    w_compact = np.zeros((len(windows), max_w_len), dtype=np.float32)
    for wi, (_, arr) in enumerate(windows):
        w_compact[wi, : len(arr)] = arr

    all_w_t = None
    if use_torch and torch is not None and device is not None:
        all_w_t = torch.from_numpy(w_compact).to(device)

    all_track_lines: list[dict[str, Any]] = []
    album_durs: dict[str, float] = {}

    try:
        for album_name, info in catalog.items():
            check_cancel(cancel)
            if ref_8k_cache is not None and album_name in ref_8k_cache:
                ref_8k = ref_8k_cache[album_name]
            else:
                ref_8k = _decode_ffmpeg_f32(info["path"], sr=SEARCH_SR, channels=1)
                if ref_8k_cache is not None:
                    ref_8k_cache[album_name] = ref_8k

            tracks = info["tracks"]
            ref_dur = len(ref_8k) / float(SEARCH_SR)
            album_durs[album_name] = ref_dur
            chunks: list[tuple[float, np.ndarray]] = []
            for i, trk in enumerate(tracks):
                s0 = float(trk["start_sec"])
                e0 = float(tracks[i + 1]["start_sec"]) if i + 1 < len(tracks) else ref_dur
                p = s0
                while p < e0 - 1.0:
                    ce = min(e0, p + 240.0)
                    i0 = max(0, round(p * SEARCH_SR))
                    i1 = min(len(ref_8k), round((ce + 12.0) * SEARCH_SR))
                    if i1 - i0 > win_n + 8:
                        chunks.append((i0 / float(SEARCH_SR), ref_8k[i0:i1]))
                    if ce >= e0:
                        break
                    p = ce

            for c_start, seg in chunks:
                check_cancel(cancel)
                n_fft = 1 << len(seg).bit_length()
                valid_len = len(seg) - max_w_len + 1
                if valid_len <= 0:
                    continue

                chunk_hits: list[tuple[float, float, float, float]] = []
                if use_torch and torch is not None and device is not None and all_w_t is not None:
                    spec_r_t = torch.fft.rfft(torch.from_numpy(seg.astype(np.float32)).to(device), n=n_fft)
                    for b0 in range(0, len(windows), batch_size):
                        check_cancel(cancel)
                        b1 = min(len(windows), b0 + batch_size)
                        w_t = all_w_t[b0:b1]
                        spec_t_t = torch.fft.rfft(w_t, n=n_fft, dim=1)
                        cross_t = spec_r_t.unsqueeze(0) * torch.conj(spec_t_t)
                        mag_t = torch.abs(cross_t)
                        eps_t = 1e-8 * (torch.mean(mag_t, dim=1, keepdim=True) + 1e-12)
                        cc_valid = torch.fft.irfft(cross_t / (mag_t + eps_t), n=n_fft, dim=1)[:, :valid_len]
                        peaks_t, idxs_t = torch.max(cc_valid, dim=1)
                        sub = cc_valid[:, ::8].contiguous() if valid_len >= 64 else cc_valid
                        med_t = torch.median(sub, dim=1).values
                        mad_t = torch.median(torch.abs(sub - med_t.unsqueeze(1)), dim=1).values + 1e-12
                        snr_t = (peaks_t - med_t) / mad_t

                        idxs_np = idxs_t.cpu().numpy()
                        snrs_np = snr_t.cpu().numpy()
                        for r_i in range(b1 - b0):
                            snr = float(snrs_np[r_i])
                            if snr >= weak_snr:
                                wi = b0 + r_i
                                w_sec = windows[wi][0]
                                w_end = min(total_sec, w_sec + w_lens[wi] / float(SEARCH_SR))
                                abs_off = c_start + int(idxs_np[r_i]) / float(SEARCH_SR)
                                chunk_hits.append((w_sec, w_end, abs_off, snr))
                else:
                    spec_r = np.fft.rfft(seg.astype(np.float32), n=n_fft).astype(np.complex64)
                    for b0 in range(0, len(windows), batch_size):
                        check_cancel(cancel)
                        b1 = min(len(windows), b0 + batch_size)
                        w_batch = w_compact[b0:b1]
                        spec_t = np.fft.rfft(w_batch, n=n_fft, axis=1).astype(np.complex64)
                        cross = spec_r[None, :] * np.conj(spec_t)
                        mag = np.abs(cross)
                        eps = 1e-8 * (np.mean(mag, axis=1, keepdims=True) + 1e-12)
                        cc_full = np.fft.irfft(cross / (mag + eps), n=n_fft, axis=1)

                        for r_i in range(b1 - b0):
                            wi = b0 + r_i
                            vlen = len(seg) - w_lens[wi] + 1
                            if vlen <= 0:
                                continue
                            valid = cc_full[r_i, :vlen]
                            idx = int(np.argmax(valid))
                            pk = float(valid[idx])
                            sub = valid[::8] if vlen >= 64 else valid
                            med = float(np.median(sub))
                            mad = float(np.median(np.abs(sub - med))) + 1e-12
                            snr = (pk - med) / mad
                            if snr >= weak_snr:
                                w_sec = windows[wi][0]
                                w_end = min(total_sec, w_sec + w_lens[wi] / float(SEARCH_SR))
                                abs_off = c_start + idx / float(SEARCH_SR)
                                chunk_hits.append((w_sec, w_end, abs_off, snr))

                if not chunk_hits:
                    continue

                # 曲块内恒定偏移轨道聚类（允许强对白暂时遮蔽导致中间跳过 1 个低分窗口）
                chunk_hits.sort(key=lambda x: x[0])
                chunk_lines: list[dict[str, Any]] = []
                for w_sec, w_end, abs_off, snr in chunk_hits:
                    delta = w_sec - abs_off
                    best_tr: dict[str, Any] | None = None
                    best_diff = 1e9
                    for tr in chunk_lines:
                        diff = abs(delta - tr["delta"])
                        if diff <= 0.25 and w_sec <= tr["end_sec"] + max_gap_sec and diff < best_diff:
                            best_tr = tr
                            best_diff = diff
                    if best_tr is not None:
                        best_tr["end_sec"] = max(best_tr["end_sec"], w_end)
                        best_tr["hit_count"] += 1
                        if snr > best_tr["max_snr"]:
                            best_tr["max_snr"] = snr
                            best_tr["delta"] = delta
                    else:
                        chunk_lines.append({
                            "album": album_name,
                            "start_sec": w_sec,
                            "end_sec": w_end,
                            "delta": delta,
                            "hit_count": 1,
                            "max_snr": snr,
                        })

                for tr in chunk_lines:
                    ok = (
                        (tr["hit_count"] >= 3 and tr["max_snr"] >= cont_min_snr)
                        or (tr["hit_count"] == 2 and tr["max_snr"] >= max(34.0, min_snr * 1.2))
                        or (tr["hit_count"] == 1 and tr["max_snr"] >= single_min_snr)
                    )
                    if not ok:
                        continue
                    mid_off = ((tr["start_sec"] + tr["end_sec"]) * 0.5) - tr["delta"]
                    trk_name, is_v = _track_info_at(tracks, album_name, mid_off)
                    tr["track"] = trk_name
                    tr["is_vocal_bgm"] = is_v
                    tr["score"] = tr["hit_count"] * 25.0 + tr["max_snr"]
                    all_track_lines.append(tr)
    finally:
        if all_w_t is not None:
            del all_w_t
        if use_torch and torch is not None:
            torch.cuda.empty_cache()

    if not all_track_lines:
        return []

    # 跨 chunk 合并同一专辑下同偏移的连续轨道
    all_track_lines.sort(key=lambda x: (x["album"], x["start_sec"]))
    coalesced: list[dict[str, Any]] = []
    for tr in all_track_lines:
        matched_prev: dict[str, Any] | None = None
        for prev in reversed(coalesced):
            if prev["album"] != tr["album"]:
                break
            if abs(prev["delta"] - tr["delta"]) <= 0.25 and tr["start_sec"] <= prev["end_sec"] + max_gap_sec:
                matched_prev = prev
                break
        if matched_prev is not None:
            matched_prev["end_sec"] = max(matched_prev["end_sec"], tr["end_sec"])
            matched_prev["hit_count"] += tr["hit_count"]
            if tr["max_snr"] > matched_prev["max_snr"]:
                matched_prev["max_snr"] = tr["max_snr"]
                matched_prev["delta"] = tr["delta"]
                matched_prev["track"] = tr["track"]
                matched_prev["is_vocal_bgm"] = tr["is_vocal_bgm"]
            matched_prev["score"] = matched_prev["hit_count"] * 25.0 + matched_prev["max_snr"]
        else:
            coalesced.append(dict(tr))

    # 按评分降序解决竞争曲目重叠（重叠率 >50% 为竞争版丢弃低分者，<=50% 如循环交界共存保留）
    coalesced.sort(key=lambda x: x["score"], reverse=True)
    selected: list[dict[str, Any]] = []
    for cand in coalesced:
        cand_dur = max(0.1, cand["end_sec"] - cand["start_sec"])
        conflict = False
        for sel in selected:
            ov = min(cand["end_sec"], sel["end_sec"]) - max(cand["start_sec"], sel["start_sec"])
            if ov > 0.0:
                sel_dur = max(0.1, sel["end_sec"] - sel["start_sec"])
                if ov / min(cand_dur, sel_dur) > 0.50:
                    conflict = True
                    break
        if not conflict:
            selected.append(cand)

    selected.sort(key=lambda x: x["start_sec"])

    # 对连续命中轨道做 ±1.5s 边缘保护扩展（配合 Stage 2 Ducking 包络收放自如、绝不漏尾）
    results: list[dict[str, Any]] = []
    for tr in selected:
        pad = 1.5 if tr["hit_count"] >= 2 else 0.0
        delta = tr["delta"]
        new_start = max(0.0, delta, tr["start_sec"] - pad)
        new_end = min(total_sec, delta + album_durs.get(tr["album"], total_sec), tr["end_sec"] + pad)
        results.append({
            "start_sec": new_start,
            "end_sec": new_end,
            "album": tr["album"],
            "track": tr["track"],
            "is_vocal_bgm": tr["is_vocal_bgm"],
            "album_offset_start": max(0.0, new_start - delta),
            "max_snr": tr["max_snr"],
        })
    return results


def cancel_episode_ost(
    raw_wav: Path,
    ost_dir: Path,
    out_cancelled_wav: Path,
    min_snr: float = 28.0,
    fade_ms: float = 150.0,
    cancel: threading.Event | None = None,
    ref_8k_cache: dict[str, np.ndarray] | None = None,
    precomputed_intervals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """对整集 raw.wav 执行 OST 扫描与串行局部物理抵消，无 OST 区间 100% 比特级透传原声。"""
    catalog = load_ost_catalog(ost_dir)
    if not catalog:
        raise RuntimeError(f"OST 曲库目录中未找到无损 FLAC/WAV 参考曲目：{ost_dir}")

    with sf.SoundFile(str(raw_wav), "r") as f:
        sr = int(f.samplerate)
        ch = int(f.channels)
        ep_pcm = f.read(dtype="float32", always_2d=True)

    total_frames = len(ep_pcm)
    if ch == 1:
        ep_stereo = np.repeat(ep_pcm, 2, axis=1)
    elif ch > 2:
        ep_stereo = ep_pcm[:, :2]
    else:
        ep_stereo = ep_pcm

    if precomputed_intervals is not None:
        intervals = precomputed_intervals
    else:
        ep_8k = _downsample_to_8k(ep_stereo.mean(axis=1), sr)
        intervals = detect_ost_intervals(ep_8k, catalog, min_snr=min_snr, cancel=cancel, ref_8k_cache=ref_8k_cache)
        del ep_8k

    out_pcm = ep_stereo.copy()
    del ep_pcm, ep_stereo
    fade_n = round(fade_ms * 0.001 * sr)
    applied_regions: list[dict[str, Any]] = []

    for iv in intervals:
        check_cancel(cancel)
        s_idx = max(0, round(iv["start_sec"] * sr))
        e_idx = min(total_frames, round(iv["end_sec"] * sr))
        if e_idx - s_idx < sr:
            continue

        pad_n = round(4.0 * sr)
        ctx_s = max(0, s_idx - pad_n)
        ctx_e = min(total_frames, e_idx + pad_n)
        # 基于当前残差工作帧执行串行抵消，确保循环跳切交界重叠处实现双轨叠消
        ctx_seg = out_pcm[ctx_s:ctx_e]
        left_pad_sec = (s_idx - ctx_s) / float(sr)

        flac_path = catalog[iv["album"]]["path"]
        ref_start = max(0.0, iv["album_offset_start"] - left_pad_sec - 2.0)
        ref_dur = (ctx_e - ctx_s) / float(sr) + 4.0
        ref_seg = _decode_ffmpeg_f32(flac_path, sr=sr, channels=2, start_sec=ref_start, duration_sec=ref_dur)
        if len(ref_seg) <= len(ctx_seg) + 16:
            continue

        ref_aligned, _, snr_exact = _fractional_align_48k(ref_seg, ctx_seg, sr=sr)
        if snr_exact < 18.0:
            continue

        cleaned_ctx = adaptive_ost_cancel_v2(ctx_seg, ref_aligned, sr=sr)
        rel_s = s_idx - ctx_s
        rel_e = e_idx - ctx_s
        orig_seg = ctx_seg[rel_s:rel_e]
        clean_seg = cleaned_ctx[rel_s:rel_e]

        supp_db = quiet_gap_db(orig_seg, sr) - quiet_gap_db(clean_seg, sr)
        rms_orig = float(np.sqrt(np.mean(orig_seg ** 2))) + 1e-12
        rms_clean = float(np.sqrt(np.mean(clean_seg ** 2)))
        if supp_db < 1.5 or rms_clean > rms_orig * 1.03:
            continue

        # 150ms 边界余弦交叉淡化接回原声
        blend = clean_seg.copy()
        f_len = min(fade_n, len(blend) // 4)
        if f_len > 0:
            ramp_in = (0.5 * (1.0 - np.cos(np.pi * np.arange(f_len) / f_len))).astype(np.float32)[:, None]
            ramp_out = (0.5 * (1.0 + np.cos(np.pi * np.arange(f_len) / f_len))).astype(np.float32)[:, None]
            blend[:f_len] = orig_seg[:f_len] * (1.0 - ramp_in) + blend[:f_len] * ramp_in
            blend[-f_len:] = orig_seg[-f_len:] * (1.0 - ramp_out) + blend[-f_len:] * ramp_out
        out_pcm[s_idx:e_idx] = blend
        del ref_seg, ref_aligned, cleaned_ctx, orig_seg, clean_seg, blend

        applied_regions.append({
            "start_sample": int(s_idx),
            "end_sample": int(e_idx),
            "start_sec": round(s_idx / float(sr), 3),
            "end_sec": round(e_idx / float(sr), 3),
            "album_name": iv["album"],
            "track_title": iv["track"],
            "is_vocal_bgm": bool(iv["is_vocal_bgm"]),
            "snr_mad": round(float(snr_exact), 2),
            "suppression_db": round(float(supp_db), 2),
        })

    out_wav = safe_output(out_cancelled_wav, [raw_wav])
    tmp = temp_sibling(out_wav, ".wav")
    try:
        write_pcm = out_pcm[:, :ch] if ch == 1 else out_pcm
        sf.write(str(tmp), write_pcm, sr, subtype="PCM_24", format="WAV")
        _atomic_replace(tmp, out_wav)
    finally:
        tmp.unlink(missing_ok=True)

    return {
        "sample_rate": sr,
        "channels": ch,
        "sample_count": total_frames,
        "detected_intervals": len(intervals),
        "regions": applied_regions,
    }


def build_episode_ost_clean_layer(
    fingerprint: str,
    episodes_root: Path,
    ost_dir: Path,
    purifier: Any,
    min_snr: float = 28.0,
    cancel: threading.Event | None = None,
    on_progress: Any = None,
    ref_8k_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """生成严格 1:1 采样点对齐的第 3 层底盘：ost_clean.wav + peaks_ost_clean.bin + ost_map.json。"""
    from ..media.ffmpeg import run_cmd

    paths = episode_asset_paths(episodes_root, fingerprint)
    raw_wav = paths["raw"]
    if not raw_wav.is_file():
        raise FileNotFoundError(f"未找到整集 raw.wav 母版：{raw_wav}")

    ost_clean_wav = safe_output(paths["ost_clean"], [raw_wav])
    ost_map_json = safe_output(paths["ost_map"], [raw_wav])
    peaks_bin = paths["peaks_ost_clean"]

    if on_progress:
        on_progress(0.10, "正在扫描整集命中的无损 OST/OP/ED 区间并执行两级物理抵消…")

    tmp_cancelled = temp_sibling(ost_clean_wav, ".cancelled.wav")
    tmp_44k = temp_sibling(ost_clean_wav, ".44k.wav")
    tmp_sbr = temp_sibling(ost_clean_wav, ".sbr.json")
    tmp_aligned = temp_sibling(ost_clean_wav, ".aligned.wav")
    tmp_map = temp_sibling(ost_map_json, ".json")

    try:
        cancel_report = cancel_episode_ost(
            raw_wav,
            ost_dir,
            tmp_cancelled,
            min_snr=min_snr,
            cancel=cancel,
            ref_8k_cache=ref_8k_cache,
        )
        check_cancel(cancel)

        if on_progress:
            on_progress(0.45, f"已完成 OST 抵消（命中 {len(cancel_report['regions'])} 处），正在运行 RoFormer 深度提纯…")

        purifier.separate_episode(tmp_cancelled, tmp_44k, tmp_sbr, cancel=cancel)
        check_cancel(cancel)

        sr = int(cancel_report["sample_rate"])
        ch = int(cancel_report["channels"])
        frames = int(cancel_report["sample_count"])

        if on_progress:
            on_progress(0.85, "正在执行 1:1 采样点对齐与波形金字塔构建…")

        run_cmd(
            [
                *ffmpeg_base(),
                "-i",
                str(tmp_44k),
                "-af",
                f"aresample={sr}:resampler=soxr:precision=28,apad=whole_len={frames},atrim=start_sample=0:end_sample={frames}",
                "-ac",
                str(ch),
                "-c:a",
                "pcm_s24le",
                "-rf64",
                "auto",
                "-f",
                "wav",
                str(tmp_aligned),
            ],
            cancel=cancel,
        )
        check_cancel(cancel)
        _atomic_replace(tmp_aligned, ost_clean_wav)

        ensure_peaks_pyramid(ost_clean_wav, peaks_bin, cancel=cancel)

        tmp_map.write_text(json.dumps(cancel_report, ensure_ascii=False, indent=2), encoding="utf-8")
        _atomic_replace(tmp_map, ost_map_json)
        return {
            "ost_clean_wav": str(ost_clean_wav),
            "peaks_bin": str(peaks_bin),
            "ost_map_json": str(ost_map_json),
            **cancel_report,
        }
    finally:
        tmp_cancelled.unlink(missing_ok=True)
        tmp_44k.unlink(missing_ok=True)
        tmp_sbr.unlink(missing_ok=True)
        tmp_aligned.unlink(missing_ok=True)
        tmp_map.unlink(missing_ok=True)
