from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

_SBR_ENV_CACHE: dict[str, tuple[int, dict[str, Any]]] = {}
_SBR_CACHE_LOCK = threading.Lock()


def compute_span_sbr(envelope_path: Path | None, spans: list[list[int]], sample_rate: int) -> dict[str, Any] | None:
    """根据整集 100ms 物理 SBR 包络，计算目标区间内真实人声/伴奏信干比与推荐音轨层。"""
    if not envelope_path or not envelope_path.is_file() or not spans:
        return None
    resolved = str(envelope_path.resolve())
    mtime_ns = envelope_path.stat().st_mtime_ns
    with _SBR_CACHE_LOCK:
        cached = _SBR_ENV_CACHE.get(resolved)
        if cached and cached[0] == mtime_ns:
            env = cached[1]
        else:
            env = json.loads(envelope_path.read_text(encoding="utf-8"))
            if len(_SBR_ENV_CACHE) > 24:
                _SBR_ENV_CACHE.clear()
            _SBR_ENV_CACHE[resolved] = (mtime_ns, env)

    frame_sec = float(env.get("frame_sec") or 0.1)
    v_arr = env.get("vocal_rms") or []
    b_arr = env.get("bgm_rms") or []
    n_frames = min(len(v_arr), len(b_arr))
    if n_frames == 0:
        return None

    sr = float(sample_rate or 48000)
    v_vals: list[float] = []
    b_vals: list[float] = []
    for a, b in spans:
        t0 = float(a) / sr
        t1 = float(b) / sr
        i0 = max(0, min(n_frames - 1, int(math.floor(t0 / frame_sec))))
        i1 = max(i0 + 1, min(n_frames, int(math.ceil(t1 / frame_sec))))
        v_vals.extend(v_arr[i0:i1])
        b_vals.extend(b_arr[i0:i1])

    if not v_vals:
        return None
    vs = np.asarray(v_vals, dtype=np.float64)
    bs = np.asarray(b_vals, dtype=np.float64)
    thresh = max(0.008, 0.25 * float(np.percentile(vs, 85)))
    mask = vs >= thresh
    if not np.any(mask):
        mask = np.ones_like(vs, dtype=bool)
    v_pow = float(np.mean(vs[mask] ** 2))
    b_pow = float(np.mean(bs[mask] ** 2))
    sbr_db = round(max(-20.0, min(60.0, 10.0 * math.log10(max(v_pow, 1e-12) / max(b_pow, 1e-12)))), 1)
    raw_grade = "clean" if sbr_db >= 22.0 else "mild" if sbr_db >= 12.0 else "bgm"
    return {
        "sbr_db": sbr_db,
        "raw_grade": raw_grade,
        "recommended_layer": "raw" if raw_grade == "clean" else "vocal",
    }


def compute_purity_from_pcm(
    pcm: np.ndarray,
    sample_rate: int,
    layer: str = "raw",
    sbr_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """基于内存浮点音频数组与物理 SBR 计算实时声学纯净度指标。"""
    is_purified = layer in ("vocal", "ost_clean", "override")
    ch = pcm.shape[1] if pcm.ndim == 2 else 1
    n = len(pcm)
    if n == 0:
        out: dict[str, Any] = {
            "grade": sbr_info["raw_grade"] if (sbr_info and not is_purified) else "clean",
            "side_mid_db": -60.0,
            "floor_db": -96.0,
            "snr_db": 40.0,
            "peak_dbfs": -96.0,
            "clipping": False,
            "speech_ratio": 0.0,
            "is_purified": is_purified,
            "layer": layer,
        }
        if sbr_info:
            out["sbr_db"] = sbr_info["sbr_db"]
            out["raw_grade"] = sbr_info["raw_grade"]
        return out

    if ch >= 2:
        mid = 0.5 * (pcm[:, 0] + pcm[:, 1])
        side = 0.5 * (pcm[:, 0] - pcm[:, 1])
        rms_mid = math.sqrt(float(np.mean(mid * mid, dtype=np.float64)))
        rms_side = math.sqrt(float(np.mean(side * side, dtype=np.float64)))
        side_mid_db = round(max(-60.0, 20.0 * math.log10(max(rms_side, 1e-7) / max(rms_mid, 1e-6))), 1)
        mono = mid
    else:
        side_mid_db = -60.0
        mono = pcm[:, 0] if pcm.ndim == 2 else pcm

    peak = float(np.max(np.abs(mono)))
    peak_dbfs = round(max(-96.0, 20.0 * math.log10(max(peak, 1.5e-5))), 1)
    clipping = bool(peak_dbfs >= -0.3)

    win = max(1, int(sample_rate * 0.04))
    if n >= win * 4:
        frames = mono[: (n // win) * win].reshape(-1, win)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-14)
        p90 = float(np.percentile(frame_rms, 90))
        p08 = float(np.percentile(frame_rms, 8))
        speech_ratio = round(float(np.mean(frame_rms > 0.01)), 3)
    else:
        p90 = float(np.sqrt(np.mean(mono * mono) + 1e-14))
        p08 = p90 * 0.05
        speech_ratio = 1.0 if peak > 0.01 else 0.0

    floor_db = round(max(-96.0, 20.0 * math.log10(max(p08, 1.5e-5))), 1)
    speech_db = 20.0 * math.log10(max(p90, 1.5e-5))
    snr_db = round(max(0.0, speech_db - floor_db), 1)

    if is_purified:
        grade = "clean" if (floor_db <= -41.0 and (ch < 2 or side_mid_db <= -16.0)) else "mild"
    elif sbr_info is not None:
        grade = sbr_info["raw_grade"]
    elif (ch >= 2 and side_mid_db > -13.5) or (floor_db > -34.0 and snr_db < 16.0):
        grade = "bgm"
    elif (ch >= 2 and side_mid_db > -21.0) or (floor_db > -43.0 and snr_db < 22.0):
        grade = "mild"
    else:
        grade = "clean"

    result: dict[str, Any] = {
        "grade": grade,
        "side_mid_db": side_mid_db,
        "floor_db": floor_db,
        "snr_db": snr_db,
        "peak_dbfs": peak_dbfs,
        "clipping": clipping,
        "speech_ratio": speech_ratio,
        "is_purified": is_purified,
        "layer": layer,
    }
    if sbr_info is not None:
        result["sbr_db"] = sbr_info["sbr_db"]
        result["raw_grade"] = sbr_info["raw_grade"]
    return result
