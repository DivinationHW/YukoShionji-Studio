"""运行于独立隔离环境 (.venv-purify) 的常驻 Mel-Band-RoFormer 提纯子进程。"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

# 将第三方库的普通 print 重定向到 stderr，确保协议管道纯 JSON 输出
PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from audio_separator.separator import Separator  # noqa: E402

CKPTS = {
    "bgm": "vocals_mel_band_roformer.ckpt",
    "denoise": "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
    "dereverb": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
}

MODE_STEPS = {
    "bgm_only": ["bgm"],
    "denoise_only": ["denoise"],
    "bgm_dereverb": ["bgm", "dereverb"],
}


def pick_clean_stem(step: str, files: list[str], work_dir: Path) -> Path:
    paths = [work_dir / Path(f).name for f in files if (work_dir / Path(f).name).is_file()]
    if not paths:
        paths = [Path(f) for f in files if Path(f).is_file()]
    if not paths:
        raise RuntimeError(f"分离模型未生成有效音频文件 ({step})")
    if len(paths) == 1:
        return paths[0]

    if step == "bgm":
        for p in paths:
            if "(vocals)" in p.name.lower():
                return p
    elif step == "denoise":
        for p in paths:
            low = p.name.lower()
            if "(dry)" in low or "(denoised)" in low:
                return p
        for p in paths:
            low = p.name.lower()
            if "(noise)" not in low and "(noisy)" not in low:
                return p
    elif step == "dereverb":
        for p in paths:
            low = p.name.lower()
            if "(no reverb)" in low or "(noreverb)" in low or "(dry)" in low:
                return p
        for p in paths:
            if "(reverb)" not in p.name.lower():
                return p
    return paths[0]


def pick_instrumental_stem(files: list[str], work_dir: Path, vocal_path: Path) -> Path:
    paths = [work_dir / Path(f).name for f in files if (work_dir / Path(f).name).is_file()]
    if not paths:
        paths = [Path(f) for f in files if Path(f).is_file()]
    for p in paths:
        if p != vocal_path and "(instrumental)" in p.name.lower():
            return p
    for p in paths:
        if p != vocal_path:
            return p
    raise RuntimeError("分离模型未生成伴奏轨文件")


def _channel_power(block: np.ndarray) -> np.ndarray:
    """计算逐采样点通道平均瞬时功率 (L^2+R^2)/2，避免反相宽立体声伴奏混缩成单声道时相消低估。"""
    return np.mean(block * block, axis=1)


def _write_sbr_envelope_json(
    vocal_rms: list[float],
    bgm_rms: list[float],
    sr: int,
    env_out: Path,
    frame_sec: float = 0.1,
) -> None:
    env_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = env_out.with_suffix(".tmp.json")
    try:
        tmp_json.write_text(
            json.dumps(
                {
                    "frame_sec": frame_sec,
                    "sample_rate": sr,
                    "vocal_rms": vocal_rms,
                    "bgm_rms": bgm_rms,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        os.replace(tmp_json, env_out)
    finally:
        tmp_json.unlink(missing_ok=True)


def _write_sbr_envelope(vocal_wav: Path, inst_wav: Path, env_out: Path, frame_sec: float = 0.1) -> int:
    """流式同步读取人声与伴奏两轨，输出每 100ms 帧真功率 RMS 能量序列供精确物理 SBR 判定。"""
    vocal_rms: list[float] = []
    bgm_rms: list[float] = []
    with sf.SoundFile(str(vocal_wav), "r") as fv, sf.SoundFile(str(inst_wav), "r") as fb:
        sr = fv.samplerate
        win = max(1, round(sr * frame_sec))
        chunk_frames = win * 100  # 每次读取 10 秒，低内存占用
        while True:
            v_blk = fv.read(chunk_frames, dtype="float32", always_2d=True)
            b_blk = fb.read(chunk_frames, dtype="float32", always_2d=True)
            n = min(len(v_blk), len(b_blk))
            if n == 0:
                break
            v_pow = _channel_power(v_blk[:n])
            b_pow = _channel_power(b_blk[:n])
            full = (n // win) * win
            if full > 0:
                v_r = np.sqrt(np.mean(v_pow[:full].reshape(-1, win), axis=1))
                b_r = np.sqrt(np.mean(b_pow[:full].reshape(-1, win), axis=1))
                vocal_rms.extend(round(float(x), 6) for x in v_r)
                bgm_rms.extend(round(float(x), 6) for x in b_r)
            if n > full and (n - full) >= max(1, win // 4):
                vocal_rms.append(round(float(np.sqrt(np.mean(v_pow[full:]))), 6))
                bgm_rms.append(round(float(np.sqrt(np.mean(b_pow[full:]))), 6))

    _write_sbr_envelope_json(vocal_rms, bgm_rms, sr, env_out, frame_sec=frame_sec)
    return sr


def _separate_episode_chunked(
    in_path: Path,
    vocal_out: Path,
    env_out: Path,
    model_dir: Path,
    work_dir: Path,
    overlap: int,
    use_cuda: bool,
    chunk_sec: float = 720.0,
    pad_sec: float = 10.0,
    fade_sec: float = 0.05,
    frame_sec: float = 0.1,
) -> int:
    """长音频分段无缝分离（默认 12 分钟/段 + 10 秒上下文缓冲 + 50ms 边界交叉淡化），大幅压低峰值内存/显存。"""
    info = sf.info(str(in_path))
    in_sr = int(info.samplerate)
    in_ch = int(info.channels)
    in_frames = int(info.frames)
    chunk_frames = max(1, round(chunk_sec * in_sr))
    pad_frames = max(0, round(pad_sec * in_sr))

    def _build_sep(autocast: bool) -> Separator:
        s = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(work_dir),
            output_format="WAV",
            sample_rate=44100,
            use_soundfile=True,
            use_autocast=autocast,
            normalization_threshold=1.0,
            amplification_threshold=0.0,
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": 1,
                "overlap": overlap,
                "pitch_shift": 0,
            },
            log_level=40,
        )
        s.load_model(model_filename=CKPTS["bgm"])
        return s

    autocast_flag = use_cuda
    ep_sep: Separator | None = None
    tmp_vocal = vocal_out.with_suffix(".tmp.wav")

    try:
        ep_sep = _build_sep(autocast=autocast_flag)
        out_sr = 44100
        win = max(1, round(out_sr * frame_sec))
        fade_n = max(1, round(fade_sec * out_sr))
        vocal_rms: list[float] = []
        bgm_rms: list[float] = []
        v_pow_rem = np.empty((0,), dtype=np.float32)
        b_pow_rem = np.empty((0,), dtype=np.float32)
        v_tail: np.ndarray | None = None
        b_tail: np.ndarray | None = None

        with sf.SoundFile(str(in_path), "r") as fin, sf.SoundFile(
            str(tmp_vocal), "w", samplerate=out_sr, channels=in_ch, subtype="FLOAT", format="WAV"
        ) as fout:
            c_idx = 0
            for core_start in range(0, in_frames, chunk_frames):
                core_end = min(in_frames, core_start + chunk_frames)
                read_start = max(0, core_start - pad_frames)
                read_end = min(in_frames, core_end + pad_frames)

                _clean_dir(work_dir)
                chunk_in = work_dir / f"chunk_in_{c_idx}.wav"
                fin.seek(read_start)
                blk = fin.read(read_end - read_start, dtype="float32", always_2d=True)
                sf.write(str(chunk_in), blk, in_sr, subtype="FLOAT", format="WAV")
                del blk

                try:
                    out_files = ep_sep.separate(str(chunk_in))
                except Exception:
                    if not autocast_flag:
                        raise
                    del ep_sep
                    gc.collect()
                    if use_cuda:
                        torch.cuda.empty_cache()
                    _clean_dir(work_dir, keep=chunk_in)
                    autocast_flag = False
                    ep_sep = _build_sep(autocast=False)
                    out_files = ep_sep.separate(str(chunk_in))

                v_src = pick_clean_stem("bgm", out_files, work_dir)
                b_src = pick_instrumental_stem(out_files, work_dir, v_src)
                v_arr, cur_sr = sf.read(str(v_src), dtype="float32", always_2d=True)
                b_arr, _ = sf.read(str(b_src), dtype="float32", always_2d=True)
                if cur_sr != out_sr:
                    raise RuntimeError(f"分段分离采样率不一致: expected {out_sr}, got {cur_sr}")

                out_core_start = round(core_start * out_sr / in_sr)
                out_core_end = round(core_end * out_sr / in_sr)
                out_read_start = round(read_start * out_sr / in_sr)
                target_len = max(0, out_core_end - out_core_start)
                trim_left = max(0, out_core_start - out_read_start)
                avail = min(len(v_arr), len(b_arr))

                v_core = v_arr[trim_left : min(avail, trim_left + target_len)].copy()
                b_core = b_arr[trim_left : min(avail, trim_left + target_len)].copy()
                if len(v_core) < target_len:
                    pad_short = target_len - len(v_core)
                    v_core = np.pad(v_core, ((0, pad_short), (0, 0)))
                    b_core = np.pad(b_core, ((0, pad_short), (0, 0)))

                if v_tail is not None and b_tail is not None and len(v_core) > 0:
                    xf = min(len(v_tail), len(b_tail), len(v_core))
                    if xf > 0:
                        alpha = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
                        v_core[:xf] = v_tail[:xf] * (1.0 - alpha) + v_core[:xf] * alpha
                        b_core[:xf] = b_tail[:xf] * (1.0 - alpha) + b_core[:xf] * alpha

                next_start = trim_left + target_len
                if core_end < in_frames and next_start < avail:
                    v_tail = v_arr[next_start : min(avail, next_start + fade_n)].copy()
                    b_tail = b_arr[next_start : min(avail, next_start + fade_n)].copy()
                else:
                    v_tail = None
                    b_tail = None

                fout.write(v_core)

                v_pow = np.concatenate([v_pow_rem, _channel_power(v_core)])
                b_pow = np.concatenate([b_pow_rem, _channel_power(b_core)])
                full = (len(v_pow) // win) * win
                if full > 0:
                    vocal_rms.extend(round(float(x), 6) for x in np.sqrt(np.mean(v_pow[:full].reshape(-1, win), axis=1)))
                    bgm_rms.extend(round(float(x), 6) for x in np.sqrt(np.mean(b_pow[:full].reshape(-1, win), axis=1)))
                v_pow_rem = v_pow[full:]
                b_pow_rem = b_pow[full:]

                del v_arr, b_arr, v_core, b_core, v_pow, b_pow
                _clean_dir(work_dir)
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
                c_idx += 1

        if len(v_pow_rem) >= max(1, win // 4):
            vocal_rms.append(round(float(np.sqrt(np.mean(v_pow_rem))), 6))
            bgm_rms.append(round(float(np.sqrt(np.mean(b_pow_rem))), 6))

        _write_sbr_envelope_json(vocal_rms, bgm_rms, out_sr, env_out, frame_sec=frame_sec)
        os.replace(tmp_vocal, vocal_out)
        return out_sr
    finally:
        if ep_sep is not None:
            del ep_sep
        tmp_vocal.unlink(missing_ok=True)
        _clean_dir(work_dir)
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()


def _clean_dir(directory: Path, keep: Path | None = None) -> None:
    for item in directory.iterdir():
        if keep is not None and item == keep:
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


def main() -> None:
    model_dir = Path(sys.argv[1]).resolve()
    current_ckpt: str | None = None
    sep: Separator | None = None
    use_cuda = torch.cuda.is_available()

    with tempfile.TemporaryDirectory(prefix="yuko-roformer-worker-") as work_str:
        work_dir = Path(work_str)

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            if req.get("cmd") == "ping":
                PROTO_OUT.write(json.dumps({"ok": True, "cuda": use_cuda}) + "\n")
                PROTO_OUT.flush()
                continue
            if req.get("cmd") == "quit":
                break

            req_id = req.get("id", "")
            cmd = req.get("cmd", "purify")
            try:
                if cmd == "separate_episode":
                    in_path = Path(req["input"]).resolve()
                    vocal_out = Path(req["vocal_output"]).resolve()
                    env_out = Path(req["envelope_output"]).resolve()
                    overlap = int(req.get("overlap", 2))

                    # 避免与单句模型同时占用显存
                    if sep is not None:
                        sep = None
                        current_ckpt = None
                        gc.collect()
                        if use_cuda:
                            torch.cuda.empty_cache()

                    _clean_dir(work_dir)
                    vocal_out.parent.mkdir(parents=True, exist_ok=True)

                    ep_info = sf.info(str(in_path))
                    if ep_info.duration > 780.0:
                        ep_sr = _separate_episode_chunked(
                            in_path=in_path,
                            vocal_out=vocal_out,
                            env_out=env_out,
                            model_dir=model_dir,
                            work_dir=work_dir,
                            overlap=overlap,
                            use_cuda=use_cuda,
                        )
                    else:
                        def _run_ep(autocast: bool) -> list[str]:
                            ep_sep = Separator(
                                model_file_dir=str(model_dir),
                                output_dir=str(work_dir),
                                output_format="WAV",
                                sample_rate=44100,
                                use_soundfile=True,
                                use_autocast=autocast,
                                normalization_threshold=1.0,
                                amplification_threshold=0.0,
                                mdxc_params={
                                    "segment_size": 256,
                                    "override_model_segment_size": False,
                                    "batch_size": 1,
                                    "overlap": overlap,
                                    "pitch_shift": 0,
                                },
                                log_level=40,
                            )
                            try:
                                ep_sep.load_model(model_filename=CKPTS["bgm"])
                                return ep_sep.separate(str(in_path))
                            finally:
                                del ep_sep
                                gc.collect()
                                if use_cuda:
                                    torch.cuda.empty_cache()

                        try:
                            out_files = _run_ep(autocast=use_cuda)
                        except Exception:
                            if not use_cuda:
                                raise
                            _clean_dir(work_dir)
                            out_files = _run_ep(autocast=False)

                        vocal_src = pick_clean_stem("bgm", out_files, work_dir)
                        inst_src = pick_instrumental_stem(out_files, work_dir, vocal_src)
                        ep_sr = _write_sbr_envelope(vocal_src, inst_src, env_out, frame_sec=0.1)

                        tmp_vocal = vocal_out.with_suffix(".tmp.wav")
                        try:
                            shutil.move(str(vocal_src), str(tmp_vocal))
                            os.replace(tmp_vocal, vocal_out)
                        finally:
                            tmp_vocal.unlink(missing_ok=True)
                        _clean_dir(work_dir)

                    PROTO_OUT.write(
                        json.dumps({
                            "id": req_id,
                            "ok": True,
                            "device": "cuda" if use_cuda else "cpu",
                            "sample_rate": ep_sr,
                        })
                        + "\n"
                    )
                    PROTO_OUT.flush()
                    continue

                in_path = Path(req["input"]).resolve()
                out_path = Path(req["output"]).resolve()
                mode = req.get("mode", "bgm_only")
                steps = MODE_STEPS.get(mode)
                if not steps:
                    raise ValueError(f"不支持的提纯模式: {mode}")

                out_path.parent.mkdir(parents=True, exist_ok=True)
                _clean_dir(work_dir)
                stage_input = in_path

                if sep is None:
                    sep = Separator(
                        model_file_dir=str(model_dir),
                        output_dir=str(work_dir),
                        output_format="WAV",
                        use_soundfile=True,
                        normalization_threshold=1.0,
                        amplification_threshold=0.0,
                        log_level=40,
                    )

                for idx, step in enumerate(steps):
                    ckpt = CKPTS[step]
                    if current_ckpt != ckpt:
                        sep.load_model(model_filename=ckpt)
                        current_ckpt = ckpt
                    out_files = sep.separate(str(stage_input))
                    picked = pick_clean_stem(step, out_files, work_dir)
                    next_stage = work_dir / f"stage_{idx}.wav"
                    os.replace(picked, next_stage)
                    _clean_dir(work_dir, keep=next_stage)
                    stage_input = next_stage

                # 统一写出标准 24-bit PCM WAV，避免特殊扩展头兼容问题
                data, sr = sf.read(str(stage_input), dtype="float32", always_2d=True)
                tmp_final = out_path.with_suffix(".tmp.wav")
                sf.write(str(tmp_final), data, sr, subtype="PCM_24", format="WAV")
                os.replace(tmp_final, out_path)
                _clean_dir(work_dir)

                if use_cuda:
                    torch.cuda.empty_cache()

                PROTO_OUT.write(
                    json.dumps({
                        "id": req_id,
                        "ok": True,
                        "device": "cuda" if use_cuda else "cpu",
                        "sample_rate": sr,
                        "channels": int(data.shape[1]),
                        "sample_count": int(data.shape[0]),
                    })
                    + "\n"
                )
                PROTO_OUT.flush()
            except (Exception, SystemExit) as exc:
                _clean_dir(work_dir)
                PROTO_OUT.write(
                    json.dumps({
                        "id": req_id,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "trace": traceback.format_exc()[-2000:],
                    })
                    + "\n"
                )
                PROTO_OUT.flush()


if __name__ == "__main__":
    main()
