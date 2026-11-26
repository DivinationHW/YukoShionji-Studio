from __future__ import annotations

import hashlib
import io
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .ffmpeg import MAX_WINDOW_SECONDS, MediaError, check_cancel, ffmpeg_base, run_cmd, safe_output, sha256_file, temp_sibling


def read_window_wav_bytes(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    subtype: str = "PCM_16",
) -> bytes:
    """毫秒级帧级 seek 截取整集时间窗并打包为内存 WAV 字节流（零落盘）。"""
    if not wav_path.is_file():
        raise MediaError(f"母版音频不存在：{wav_path.name}")
    if end_sec <= start_sec:
        raise MediaError("结束时间必须大于开始时间")
    if (end_sec - start_sec) > MAX_WINDOW_SECONDS:
        raise MediaError(f"单次实时波形窗口最长支持 {MAX_WINDOW_SECONDS:g} 秒")

    with sf.SoundFile(str(wav_path), "r") as src:
        sr = int(src.samplerate)
        ch = int(src.channels)
        max_frames = int(src.frames)
        s0 = max(0, min(max_frames, round(start_sec * sr)))
        s1 = max(s0, min(max_frames, round(end_sec * sr)))
        need = s1 - s0
        if need <= 0:
            raise MediaError("请求窗口超出音频总时长范围")
        src.seek(s0)
        data = src.read(need, dtype="float32", always_2d=True)

    buf = io.BytesIO()
    with sf.SoundFile(buf, "w", samplerate=sr, channels=ch, subtype=subtype, format="WAV") as dst:
        dst.write(data)
    return buf.getvalue()


def load_edl_pcm(
    master_path: Path,
    spans: list[list[int]],
    crossfade_ms: float = 5.0,
    cancel: threading.Event | None = None,
) -> tuple[np.ndarray, int]:
    """按 EDL 绝对采样点区间从整集母版内存拼接悬浮点 PCM，并在段间施加短时余弦交叉淡化。"""
    check_cancel(cancel)
    if not master_path.is_file():
        raise MediaError(f"母版文件不存在：{master_path}")
    segments: list[np.ndarray] = []
    with sf.SoundFile(str(master_path), "r") as src:
        sr = int(src.samplerate)
        max_frames = int(src.frames)
        for a, b in spans:
            check_cancel(cancel)
            s0 = max(0, min(int(a), max_frames))
            s1 = max(s0, min(int(b), max_frames))
            if s1 > s0:
                src.seek(s0)
                blk = src.read(s1 - s0, dtype="float32", always_2d=True)
                if len(blk) > 0:
                    segments.append(blk)

    if not segments:
        raise MediaError("EDL 区间对应的有效采样帧数为 0")
    if len(segments) == 1:
        return segments[0], sr

    fade_n = max(0, round(crossfade_ms * 0.001 * sr))
    out = segments[0].copy()
    for seg in segments[1:]:
        f = min(fade_n, len(out) // 3, len(seg) // 3)
        if f > 0:
            t = np.linspace(0.0, np.pi * 0.5, f, dtype=np.float32)[:, None]
            w_in = np.sin(t)
            w_out = np.cos(t)
            out[-f:] = out[-f:] * w_out + seg[:f] * w_in
            if len(seg) > f:
                out = np.concatenate([out, seg[f:]], axis=0)
        else:
            out = np.concatenate([out, seg], axis=0)
    return out, sr


def resample_to_16k_mono(pcm: np.ndarray, src_sr: int, cancel: threading.Event | None = None) -> np.ndarray:
    """将浮点 PCM 内存数组抗混叠重采样为 16 kHz 单声道 float32 数组。"""
    check_cancel(cancel)
    if len(pcm) == 0:
        raise MediaError("输入音频为空")
    mono = pcm.mean(axis=1).astype(np.float32, copy=False) if pcm.ndim == 2 and pcm.shape[1] > 1 else (
        pcm[:, 0] if pcm.ndim == 2 else np.asarray(pcm, dtype=np.float32)
    )
    if src_sr == 16000:
        return np.ascontiguousarray(mono, dtype=np.float32)

    try:
        import av

        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(mono[None, :]), format="flt", layout="mono")
        frame.sample_rate = int(src_sr)
        packets = resampler.resample(frame) + resampler.resample(None)
        if packets:
            out = np.concatenate([p.to_ndarray().reshape(-1) for p in packets]).astype(np.float32, copy=False)
            if len(out) > 0 and np.isfinite(out).all():
                return out
    except Exception:
        pass

    # 仅在 av 不可用时通过内存管道重采样
    buf = io.BytesIO()
    sf.write(buf, mono, int(src_sr), subtype="FLOAT", format="WAV")
    import subprocess

    flags = 0x08000000 if os.name == "nt" else 0
    proc = subprocess.run(
        [*ffmpeg_base(), "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        input=buf.getvalue(),
        capture_output=True,
        check=True,
        creationflags=flags,
    )
    out = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if len(out) == 0 or not np.isfinite(out).all():
        raise MediaError("重采样输出为空或无效")
    return out


def load_16k_mono_from_file(audio_path: str | Path, cancel: threading.Event | None = None) -> np.ndarray:
    """将完整音频文件读取为 16 kHz 单声道 float32 数组（用于参考音频等独立文件）。"""
    check_cancel(cancel)
    try:
        with sf.SoundFile(str(audio_path), "r") as f:
            sr = int(f.samplerate)
            data = f.read(dtype="float32", always_2d=True)
        if len(data) > 0 and np.isfinite(data).all():
            return resample_to_16k_mono(data, sr, cancel=cancel)
    except Exception:
        pass

    raw = run_cmd(
        [*ffmpeg_base(), "-i", str(Path(audio_path).resolve()), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        cancel=cancel,
    )
    data = np.frombuffer(raw, dtype="<f4").copy()
    if len(data) == 0 or not np.isfinite(data).all():
        raise MediaError("解码后的模型输入音频为空或包含无效采样值")
    return data


def load_edl_16k_mono(
    master_path: Path,
    spans: list[list[int]] | None,
    crossfade_ms: float = 5.0,
    cancel: threading.Event | None = None,
) -> np.ndarray:
    """零落盘：按 EDL spans 从整集母版读取拼接并转为 16 kHz float32 数组直供模型推理。"""
    if spans is None:
        return load_16k_mono_from_file(master_path, cancel=cancel)
    pcm, sr = load_edl_pcm(master_path, spans, crossfade_ms=crossfade_ms, cancel=cancel)
    return resample_to_16k_mono(pcm, sr, cancel=cancel)


def render_export_wav(
    master_path: Path,
    spans: list[list[int]] | None,
    output_path: Path,
    target_rate: int | str,
    target_channels: int | str,
    bit_depth: int = 16,
    crossfade_ms: float = 5.0,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """最终导出阶段按 EDL 坐标一次性从整集母版无损渲染目标 WAV（含跨段淡化与 PCM SHA-256 指纹）。"""
    check_cancel(cancel)
    out = safe_output(output_path, [master_path])

    if spans is None:
        with sf.SoundFile(str(master_path), "r") as src:
            src_sr = int(src.samplerate)
            pcm = src.read(dtype="float32", always_2d=True)
    else:
        pcm, src_sr = load_edl_pcm(master_path, spans, crossfade_ms=crossfade_ms, cancel=cancel)

    src_ch = pcm.shape[1]
    final_rate = src_sr if target_rate == "original" else int(target_rate)
    final_channels = src_ch if target_channels == "original" else int(target_channels)
    subtype = f"PCM_{bit_depth}"

    if final_rate == src_sr and final_channels in (src_ch, 1):
        arr = pcm.mean(axis=1, keepdims=True) if (final_channels == 1 and src_ch > 1) else pcm
        tmp = temp_sibling(out, ".wav")
        try:
            sf.write(str(tmp), arr, final_rate, subtype=subtype, format="WAV")
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        tmp_src = temp_sibling(out, ".src.wav")
        tmp_dst = temp_sibling(out, ".wav")
        try:
            sf.write(str(tmp_src), pcm, src_sr, subtype="FLOAT", format="WAV")
            expected_out = max(1, round(len(pcm) * final_rate / src_sr))
            af = f"aresample={final_rate}:resampler=soxr:precision=28,apad=whole_len={expected_out},atrim=end_sample={expected_out}"
            run_cmd(
                [
                    *ffmpeg_base(),
                    "-i",
                    str(tmp_src),
                    "-af",
                    af,
                    "-ar",
                    str(final_rate),
                    "-ac",
                    str(final_channels),
                    "-c:a",
                    f"pcm_s{bit_depth}le",
                    "-f",
                    "wav",
                    str(tmp_dst),
                ],
                cancel=cancel,
            )
            os.replace(tmp_dst, out)
        finally:
            tmp_src.unlink(missing_ok=True)
            tmp_dst.unlink(missing_ok=True)

    pcm_hasher = hashlib.sha256()
    with sf.SoundFile(str(out), "r") as audio:
        sample_count = int(audio.frames)
        pcm_hasher.update(f"{audio.samplerate}:{audio.channels}:{sample_count}:".encode())
        for block in audio.blocks(blocksize=65536, dtype="int32", always_2d=True):
            pcm_hasher.update(block.astype("<i4", copy=False).tobytes())

    return {
        "checksum": sha256_file(out),
        "pcm_sha256": pcm_hasher.hexdigest(),
        "sample_rate": final_rate,
        "channels": final_channels,
        "bit_depth": bit_depth,
        "sample_count": sample_count,
        "duration": sample_count / float(final_rate),
    }
