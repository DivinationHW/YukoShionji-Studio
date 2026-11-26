from __future__ import annotations

import os
import struct
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .ffmpeg import (
    MediaCancelled,
    MediaError,
    check_cancel,
    ffmpeg_base,
    run_cmd,
    safe_output,
    temp_sibling,
)

PEAKS_MAGIC = b"YKPK"
PEAKS_HEADER_STRUCT = struct.Struct("<4sIII")  # magic(4), version(4), pts_per_sec(4), total_pts(4)
PEAKS_PTS_PER_SEC = 200

_EP_LOCKS: dict[str, threading.Lock] = {}
_EP_LOCKS_GUARD = threading.Lock()


def _ep_lock(key: str) -> threading.Lock:
    with _EP_LOCKS_GUARD:
        if key not in _EP_LOCKS:
            _EP_LOCKS[key] = threading.Lock()
        return _EP_LOCKS[key]


def episode_dir(episodes_root: Path, fingerprint: str) -> Path:
    return (episodes_root / fingerprint).resolve()


def episode_asset_paths(episodes_root: Path, fingerprint: str) -> dict[str, Path]:
    base = episode_dir(episodes_root, fingerprint)
    return {
        "dir": base,
        "raw": base / "raw.wav",
        "vocal": base / "vocal.wav",
        "sbr": base / "vocal.sbr.json",
        "ost_clean": base / "ost_clean.wav",
        "ost_map": base / "ost_map.json",
        "proxy": base / "proxy.mp4",
        "peaks_raw": base / "peaks_raw.bin",
        "peaks_vocal": base / "peaks_vocal.bin",
        "peaks_ost_clean": base / "peaks_ost_clean.bin",
        "analysis_raw": base / "analysis_raw_16k.wav",
        "analysis_vocal": base / "analysis_vocal_16k.wav",
        "analysis_ost_clean": base / "analysis_ost_clean_16k.wav",
        "overrides": base / "overrides",
    }


def episode_assets_status(episodes_root: Path, fingerprint: str) -> dict[str, bool]:
    paths = episode_asset_paths(episodes_root, fingerprint)
    return {
        "has_raw": paths["raw"].is_file(),
        "has_vocal": paths["vocal"].is_file() and paths["sbr"].is_file(),
        "has_ost_clean": paths["ost_clean"].is_file(),
        "has_proxy": paths["proxy"].is_file(),
        "has_peaks_raw": paths["peaks_raw"].is_file(),
        "has_peaks_vocal": paths["peaks_vocal"].is_file(),
        "has_peaks_ost_clean": paths["peaks_ost_clean"].is_file(),
    }


def resolve_layer_path(episodes_root: Path, fingerprint: str, layer: str) -> Path:
    paths = episode_asset_paths(episodes_root, fingerprint)
    if layer == "raw":
        return paths["raw"]
    if layer == "vocal":
        return paths["vocal"]
    if layer == "ost_clean":
        return paths["ost_clean"]
    raise MediaError(f"不支持读取整集图层：{layer}")


def ensure_raw_master(
    source_path: str | Path,
    fingerprint: str,
    track_index: int,
    episodes_root: Path,
    cancel: threading.Event | None = None,
) -> Path:
    """将选定音轨无损解码为整集 48kHz 浮点主母版 raw.wav。"""
    paths = episode_asset_paths(episodes_root, fingerprint)
    out = safe_output(paths["raw"], [source_path])
    if out.is_file():
        return out
    with _ep_lock(f"raw:{fingerprint}:{track_index}"):
        if out.is_file():
            return out
        tmp = temp_sibling(out, ".wav")
        try:
            run_cmd(
                [
                    *ffmpeg_base(),
                    "-i",
                    str(Path(source_path).resolve()),
                    "-map",
                    f"0:{track_index}",
                    "-vn",
                    "-sn",
                    "-dn",
                    "-c:a",
                    "pcm_f32le",
                    "-rf64",
                    "auto",
                    "-f",
                    "wav",
                    str(tmp),
                ],
                cancel=cancel,
            )
            os.replace(tmp, out)
            return out
        finally:
            tmp.unlink(missing_ok=True)


def ensure_vocal_master(
    raw_master: Path,
    fingerprint: str,
    episodes_root: Path,
    purifier: Any,
    cancel: threading.Event | None = None,
) -> tuple[Path, Path]:
    """整集连续人声分离，经 soxr + apad/atrim 确保与 raw.wav 严格 1:1 采样点对齐。"""
    paths = episode_asset_paths(episodes_root, fingerprint)
    vocal_wav = safe_output(paths["vocal"], [raw_master])
    env_json = safe_output(paths["sbr"], [raw_master])
    if vocal_wav.is_file() and env_json.is_file():
        return vocal_wav, env_json

    with _ep_lock(f"vocal:{fingerprint}"):
        if vocal_wav.is_file() and env_json.is_file():
            return vocal_wav, env_json
        info = sf.info(str(raw_master))
        sr = int(info.samplerate)
        ch = int(info.channels)
        frames = int(info.frames)

        tmp_44k = temp_sibling(vocal_wav, ".44k.wav")
        tmp_aligned = temp_sibling(vocal_wav, ".aligned.wav")
        tmp_env = temp_sibling(env_json, ".sbr.json")
        try:
            purifier.separate_episode(raw_master, tmp_44k, tmp_env, cancel=cancel)
            check_cancel(cancel)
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
            os.replace(tmp_aligned, vocal_wav)
            os.replace(tmp_env, env_json)
            return vocal_wav, env_json
        finally:
            tmp_44k.unlink(missing_ok=True)
            tmp_aligned.unlink(missing_ok=True)
            tmp_env.unlink(missing_ok=True)


def ensure_analysis_track(
    master_wav: Path,
    fingerprint: str,
    layer: str,
    episodes_root: Path,
    cancel: threading.Event | None = None,
) -> Path:
    """从整集母版提取 16 kHz 单声道 WAV，供 Silero VAD 整集扫描使用。"""
    paths = episode_asset_paths(episodes_root, fingerprint)
    key = "analysis_ost_clean" if layer == "ost_clean" else ("analysis_vocal" if layer == "vocal" else "analysis_raw")
    out = paths[key]
    out = safe_output(out, [master_wav])
    if out.is_file():
        return out
    with _ep_lock(f"analysis:{fingerprint}:{layer}"):
        if out.is_file():
            return out
        tmp = temp_sibling(out, ".wav")
        try:
            run_cmd(
                [
                    *ffmpeg_base(),
                    "-i",
                    str(master_wav),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    "-f",
                    "wav",
                    str(tmp),
                ],
                cancel=cancel,
            )
            os.replace(tmp, out)
            return out
        finally:
            tmp.unlink(missing_ok=True)


def ensure_proxy_video(
    source_path: str | Path,
    fingerprint: str,
    episodes_root: Path,
    height: int = 540,
    prefer_gpu: bool = True,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """为整集生成无音轨、每 0.5 秒关键帧的 540p H.264 代理视频，实现全季毫秒级精准口型跳播。"""
    paths = episode_asset_paths(episodes_root, fingerprint)
    out_mp4 = safe_output(paths["proxy"], [source_path])
    if out_mp4.is_file():
        return {"path": str(out_mp4), "encoder": "cache", "cached": True}

    with _ep_lock(f"proxy:{fingerprint}"):
        if out_mp4.is_file():
            return {"path": str(out_mp4), "encoder": "cache", "cached": True}

        tmp_mp4 = temp_sibling(out_mp4, ".mp4")
        profiles = (
            [
                ("h264_nvenc", ["-hwaccel", "cuda"], ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "26", "-b:v", "0"]),
                ("h264_nvenc", [], ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "26", "-b:v", "0"]),
                ("libx264", [], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"]),
            ]
            if prefer_gpu
            else [("libx264", [], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"])]
        )
        vf = f"scale=-2:{int(height)}:flags=bilinear,setsar=1,fps=30,format=yuv420p"
        used_encoder = "libx264"
        last_err: Exception | None = None
        try:
            for enc, hw_in, enc_args in profiles:
                try:
                    run_cmd(
                        [
                            *ffmpeg_base(),
                            *hw_in,
                            "-i",
                            str(Path(source_path).resolve()),
                            "-map",
                            "0:v:0",
                            "-an",
                            "-sn",
                            "-dn",
                            "-vf",
                            vf,
                            *enc_args,
                            "-g",
                            "15",
                            "-keyint_min",
                            "15",
                            "-bf",
                            "0",
                            "-movflags",
                            "+faststart",
                            "-f",
                            "mp4",
                            str(tmp_mp4),
                        ],
                        cancel=cancel,
                    )
                    used_encoder = enc
                    last_err = None
                    break
                except MediaCancelled:
                    raise
                except MediaError as exc:
                    last_err = exc
                    continue
            if last_err is not None:
                raise last_err
            check_cancel(cancel)
            os.replace(tmp_mp4, out_mp4)
            return {
                "path": str(out_mp4),
                "encoder": used_encoder,
                "device": "cuda" if used_encoder == "h264_nvenc" else "cpu",
                "cached": False,
            }
        finally:
            tmp_mp4.unlink(missing_ok=True)


def ensure_peaks_pyramid(
    wav_path: Path,
    peaks_bin_path: Path,
    pts_per_sec: int = PEAKS_PTS_PER_SEC,
    cancel: threading.Event | None = None,
) -> Path:
    """流式计算整集二进制波形金字塔 (200 点/秒, int16 min/max)，约 1.2 MB/集，支持 O(1) 毫秒视口切片。"""
    out = safe_output(peaks_bin_path, [wav_path])
    if out.is_file() and out.stat().st_size >= PEAKS_HEADER_STRUCT.size:
        return out

    with _ep_lock(f"peaks:{out}"):
        if out.is_file() and out.stat().st_size >= PEAKS_HEADER_STRUCT.size:
            return out
        tmp = temp_sibling(out, ".bin")
        try:
            with sf.SoundFile(str(wav_path), "r") as f:
                sr = int(f.samplerate)
                bin_frames = max(1, round(sr / float(pts_per_sec)))
                # 按固定 chunk_bins 批读，精确对齐每个 bin 边界
                bins_per_read = 4096
                read_frames = bin_frames * bins_per_read
                chunks_i16: list[np.ndarray] = []

                while True:
                    check_cancel(cancel)
                    blk = f.read(read_frames, dtype="float32", always_2d=True)
                    if len(blk) == 0:
                        break
                    mono = blk.mean(axis=1) if blk.shape[1] > 1 else blk[:, 0]
                    full_bins = len(mono) // bin_frames
                    if full_bins > 0:
                        reshaped = mono[: full_bins * bin_frames].reshape(full_bins, bin_frames)
                        mn = np.clip(reshaped.min(axis=1), -1.0, 1.0)
                        mx = np.clip(reshaped.max(axis=1), -1.0, 1.0)
                        pair = np.stack([mn, mx], axis=1)
                        chunks_i16.append((pair * 32767.0).astype("<i2"))
                    rem = len(mono) - full_bins * bin_frames
                    if rem > 0:
                        tail = mono[full_bins * bin_frames :]
                        mn_t = float(np.clip(tail.min(), -1.0, 1.0))
                        mx_t = float(np.clip(tail.max(), -1.0, 1.0))
                        chunks_i16.append((np.array([[mn_t, mx_t]], dtype=np.float32) * 32767.0).astype("<i2"))

            all_pts = np.concatenate(chunks_i16, axis=0) if chunks_i16 else np.zeros((0, 2), dtype="<i2")
            header = PEAKS_HEADER_STRUCT.pack(PEAKS_MAGIC, 1, int(pts_per_sec), int(len(all_pts)))
            with tmp.open("wb") as fp:
                fp.write(header)
                fp.write(all_pts.tobytes())
            os.replace(tmp, out)
            return out
        finally:
            tmp.unlink(missing_ok=True)


def read_peaks_window(
    peaks_bin_path: Path,
    start_sec: float,
    end_sec: float,
    bins: int = 1200,
) -> dict[str, Any]:
    """O(1) 字节 seek 读取指定时间窗的波形包络并降采样到目标像素点数。"""
    if not peaks_bin_path.is_file():
        raise MediaError(f"波形金字塔文件不存在：{peaks_bin_path.name}")
    with peaks_bin_path.open("rb") as fp:
        hdr_bytes = fp.read(PEAKS_HEADER_STRUCT.size)
        if len(hdr_bytes) < PEAKS_HEADER_STRUCT.size:
            raise MediaError("波形金字塔文件头损坏")
        magic, ver, pts_per_sec, total_pts = PEAKS_HEADER_STRUCT.unpack(hdr_bytes)
        if magic != PEAKS_MAGIC or ver != 1:
            raise MediaError("波形金字塔格式版本不匹配")

        total_dur = total_pts / float(pts_per_sec)
        s_sec = max(0.0, float(start_sec))
        e_sec = max(s_sec + 0.01, min(total_dur, float(end_sec))) if total_dur > 0 else s_sec
        i0 = max(0, min(total_pts, int(round(s_sec * pts_per_sec))))
        i1 = max(i0, min(total_pts, int(round(e_sec * pts_per_sec))))
        count = i1 - i0
        if count <= 0:
            return {"start_sec": s_sec, "end_sec": e_sec, "total_duration": total_dur, "bins": 0, "peaks": []}

        fp.seek(PEAKS_HEADER_STRUCT.size + i0 * 4)
        raw = fp.read(count * 4)

    arr = np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32767.0
    target_bins = max(16, min(int(bins), len(arr)))
    if len(arr) <= target_bins:
        out_peaks = [[round(float(lo), 4), round(float(hi), 4)] for lo, hi in arr]
    else:
        edges = np.linspace(0, len(arr), target_bins + 1, dtype=np.int64)
        out_peaks = [
            [round(float(arr[a:b, 0].min()), 4), round(float(arr[a:b, 1].max()), 4)]
            for a, b in zip(edges[:-1], edges[1:])
        ]
    return {
        "start_sec": round(i0 / float(pts_per_sec), 4),
        "end_sec": round(i1 / float(pts_per_sec), 4),
        "total_duration": round(total_dur, 4),
        "bins": len(out_peaks),
        "peaks": out_peaks,
    }
