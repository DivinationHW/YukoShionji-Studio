from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from ..media.edl_stream import load_16k_mono_from_file as load_16k_mono

SPEAKER_PREPROCESSING = "kaldi-fbank:16k-hamming25ms-10ms-80mel-cmn"
_DLL_HANDLES: list[Any] = []
_DLL_CONFIGURED = False


class ModelError(RuntimeError):
    pass


class ModelCancelled(ModelError):
    pass


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise ModelCancelled("模型推理已取消")


def configure_cuda_dlls() -> bool:
    """将当前虚拟环境中的 CUDA 12 / cuDNN 9 动态库注册到本进程，不污染系统 PATH。"""
    global _DLL_CONFIGURED
    if _DLL_CONFIGURED:
        return True
    if sys.platform != "win32":
        _DLL_CONFIGURED = True
        return True

    site_nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not site_nvidia.is_dir():
        return False

    bin_dirs = [p for p in site_nvidia.glob("*/bin") if p.is_dir()]
    for folder in bin_dirs:
        _DLL_HANDLES.append(os.add_dll_directory(str(folder)))

    required = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll", "cudnn64_9.dll")
    for dll_name in required:
        match = next((d / dll_name for d in bin_dirs if (d / dll_name).is_file()), None)
        if match is None:
            return False
        try:
            _DLL_HANDLES.append(ctypes.WinDLL(str(match)))
        except OSError:
            return False

    for extra in site_nvidia.glob("cudnn/bin/cudnn_*.dll"):
        try:
            _DLL_HANDLES.append(ctypes.WinDLL(str(extra)))
        except OSError:
            pass

    _DLL_CONFIGURED = True
    return True


def gpu_memory_info() -> dict[str, Any]:
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                timeout=3,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            parts = proc.stdout.decode("utf-8", "replace").splitlines()[0].rsplit(",", 3)
            return {
                "available": True,
                "name": parts[0].strip(),
                "total_mb": int(parts[1]),
                "free_mb": int(parts[2]),
                "used_mb": int(parts[3]),
            }
        except Exception:
            pass
    return {"available": False}


def compute_fbank(samples: np.ndarray) -> np.ndarray:
    """WeSpeaker 官方 ONNX 推理标准预处理：PCM x32768 + 80 维 Hamming Kaldi FBank + 均值归一化 (CMN)。"""
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20
    opts.mel_opts.high_freq = 0
    opts.use_energy = False

    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, (np.asarray(samples, dtype=np.float32) * 32768.0).tolist())
    fbank.input_finished()
    if fbank.num_frames_ready == 0:
        raise ValueError("音频过短，无法提取声纹特征（至少需要 25ms）")
    feats = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)]).astype(np.float32)
    return feats - feats.mean(axis=0, keepdims=True)


def extract_speech_segments(probs: list[float], sample_count: int, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Silero VAD v5 后处理：在 16kHz (512 采样/帧) 上切分语音段，超长段优先在短停顿处断开。"""
    threshold = float(params.get("threshold", 0.5))
    neg_threshold = max(0.05, threshold - 0.15)
    min_speech = 16.0 * float(params.get("min_speech_ms", 250))
    min_silence = 16.0 * float(params.get("min_silence_ms", 400))
    pad = 16.0 * float(params.get("pad_ms", 200))
    max_samples = 16000.0 * float(params.get("max_speech_seconds", 15.0)) - 512 - 2 * pad

    triggered = False
    speeches: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    temp_end = prev_end = next_start = 0

    for i, prob in enumerate(probs):
        pos = i * 512
        if prob >= threshold and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = pos
        if prob >= threshold and not triggered:
            triggered = True
            current = {"start": pos, "forced_boundary": False}
            continue
        if triggered and (pos - current["start"]) > max_samples:
            if prev_end:
                current["end"] = prev_end
                speeches.append(current)
                if next_start < prev_end:
                    current = {}
                    triggered = False
                else:
                    current = {"start": next_start, "forced_boundary": False}
                prev_end = next_start = temp_end = 0
            else:
                current.update(end=pos, forced_boundary=True)
                speeches.append(current)
                current = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue
        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = pos
            if (pos - temp_end) > 16 * 98:
                prev_end = temp_end
            if (pos - temp_end) < min_silence:
                continue
            current["end"] = temp_end
            if (current["end"] - current["start"]) > min_speech:
                speeches.append(current)
            current = {}
            prev_end = next_start = temp_end = 0
            triggered = False

    if current and (sample_count - current["start"]) > min_speech:
        current["end"] = sample_count
        speeches.append(current)

    for i, seg in enumerate(speeches):
        if i == 0:
            seg["start"] = int(max(0, seg["start"] - pad))
        if i < len(speeches) - 1:
            gap = speeches[i + 1]["start"] - seg["end"]
            if gap < 2 * pad:
                seg["end"] += int(gap // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - gap // 2))
            else:
                seg["end"] = int(min(sample_count, seg["end"] + pad))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - pad))
        else:
            seg["end"] = int(min(sample_count, seg["end"] + pad))

    return [{"start": s["start"] / 16000.0, "end": s["end"] / 16000.0, "forced_boundary": s["forced_boundary"]} for s in speeches]


def extract_atomic_segments(probs: list[float], sample_count: int, params: dict[str, Any]) -> list[dict[str, Any]]:
    """阶段一：从人声干声概率序列切出紧致原子语块（不在 VAD 阶段做粗暴折半填充，避免跨角色粘连）。"""
    threshold = float(params.get("threshold", 0.40))
    neg_threshold = max(0.10, threshold - 0.15)
    min_speech = 16.0 * float(params.get("min_speech_ms", 250))
    min_silence = 16.0 * float(params.get("min_silence_ms", 350))
    max_samples = 16000.0 * max(1.0, float(params.get("max_speech_seconds", 10.5)))

    triggered = False
    speeches: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    temp_end = 0

    for i, prob in enumerate(probs):
        pos = i * 512
        if prob >= threshold and temp_end:
            temp_end = 0
        if prob >= threshold and not triggered:
            triggered = True
            current = {"start": max(0, pos - 512), "forced_boundary": False}
            continue
        if triggered and (pos - current["start"]) >= max_samples:
            current.update(end=min(sample_count, pos), forced_boundary=True)
            speeches.append(current)
            current = {}
            temp_end = 0
            triggered = False
            continue
        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = pos
            if (pos - temp_end) < min_silence:
                continue
            end_pos = min(sample_count, temp_end + 512)
            if (end_pos - current["start"]) >= min_speech:
                current["end"] = end_pos
                speeches.append(current)
            current = {}
            temp_end = 0
            triggered = False

    if current and (sample_count - current["start"]) >= min_speech:
        current["end"] = sample_count
        speeches.append(current)

    return [
        {"start": round(s["start"] / 16000.0, 6), "end": round(s["end"] / 16000.0, 6), "forced_boundary": s["forced_boundary"]}
        for s in speeches
    ]


def _ref_similarity(vec: np.ndarray, ref_matrix: np.ndarray | None) -> float | None:
    if ref_matrix is None or len(ref_matrix) == 0:
        return None
    top_k = min(5, len(ref_matrix))
    sims = np.clip(ref_matrix @ vec, -1.0, 1.0)
    return float(np.sort(sims)[-top_k:].mean())


def coalesce_speaker_segments(
    atoms: list[dict[str, Any]],
    embeddings: list[np.ndarray],
    ref_matrix: np.ndarray | None,
    samples_16k: np.ndarray,
    params: dict[str, Any],
    embed_fn: Any = None,
) -> list[dict[str, Any]]:
    """阶段二：声纹感知同角色连贯聚合（相邻同角色短停顿合为完整长句，异角色切换点严格断开）。"""
    if not atoms:
        return []
    max_gap = float(params.get("merge_gap_ms", 1500)) / 1000.0
    max_dur = float(params.get("max_speech_seconds", 10.5))

    clusters: list[dict[str, Any]] = []
    cur = {
        "start": float(atoms[0]["start"]),
        "end": float(atoms[0]["end"]),
        "forced_boundary": bool(atoms[0].get("forced_boundary")),
        "merged_atoms": 1,
    }
    cur_vec = np.asarray(embeddings[0], dtype=np.float32)
    cur_weight = max(0.25, cur["end"] - cur["start"])

    for idx in range(1, len(atoms)):
        nxt = atoms[idx]
        nxt_start = float(nxt["start"])
        nxt_end = float(nxt["end"])
        nxt_dur = max(0.1, nxt_end - nxt_start)
        cur_dur = max(0.1, cur["end"] - cur["start"])
        gap = nxt_start - cur["end"]
        merged_dur = nxt_end - cur["start"]

        nxt_vec = np.asarray(embeddings[idx], dtype=np.float32)
        should_merge = False

        if -0.05 <= gap <= max_gap and merged_dur <= max_dur:
            cur_score = _ref_similarity(cur_vec, ref_matrix)
            nxt_score = _ref_similarity(nxt_vec, ref_matrix)
            sim_pair = float(np.clip(np.dot(cur_vec, nxt_vec), -1.0, 1.0))

            # 换人隔离墙：两段时长足够可靠且明确分属目标角色与非目标角色时严禁粘连
            isolated = (
                cur_score is not None
                and nxt_score is not None
                and cur_dur >= 0.9
                and nxt_dur >= 0.9
                and ((cur_score >= 0.62 and nxt_score < 0.42) or (nxt_score >= 0.62 and cur_score < 0.42))
            )

            if not isolated:
                if cur_score is not None and nxt_score is not None and cur_score >= 0.55 and nxt_score >= 0.55:
                    should_merge = True
                elif sim_pair >= 0.72 and (cur_score is None or nxt_score is None or abs(cur_score - nxt_score) < 0.25):
                    should_merge = True
                elif (cur_dur < 1.0 or nxt_dur < 1.0) and gap <= 0.70:
                    if ref_matrix is not None and cur_score is not None and nxt_score is not None:
                        best_side = max(cur_score, nxt_score)
                        if best_side >= 0.52:
                            if embed_fn is not None and len(samples_16k) > 0:
                                s0 = max(0, round(cur["start"] * 16000))
                                s1 = min(len(samples_16k), round(nxt_end * 16000))
                                if s1 - s0 >= 400:
                                    comb_vec = np.asarray(embed_fn(samples_16k[s0:s1]), dtype=np.float32)
                                    comb_score = _ref_similarity(comb_vec, ref_matrix)
                                    if comb_score is not None and comb_score >= best_side - 0.10:
                                        should_merge = True
                            elif sim_pair >= 0.58:
                                should_merge = True
                    elif sim_pair >= 0.58:
                        should_merge = True

        if should_merge:
            cur["end"] = nxt_end
            cur["forced_boundary"] = cur["forced_boundary"] or bool(nxt.get("forced_boundary"))
            cur["merged_atoms"] += 1
            blended = cur_vec * cur_weight + nxt_vec * nxt_dur
            norm = float(np.linalg.norm(blended))
            cur_vec = (blended / max(norm, 1e-12)).astype(np.float32, copy=False)
            cur_weight += nxt_dur
        else:
            clusters.append(cur)
            cur = {
                "start": nxt_start,
                "end": nxt_end,
                "forced_boundary": bool(nxt.get("forced_boundary")),
                "merged_atoms": 1,
            }
            cur_vec = nxt_vec
            cur_weight = nxt_dur

    clusters.append(cur)
    return clusters


def refine_segment_boundaries(
    segments: list[dict[str, Any]],
    samples_16k: np.ndarray,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """阶段三：在人声干声上沿短时 RMS 能量包络向首尾追踪至真正静音底噪，完整守护起音与轻声尾音。"""
    if not segments:
        return []
    n = len(samples_16k)
    total_dur = n / 16000.0
    pad_sec = float(params.get("pad_ms", 200)) / 1000.0
    lead_pad = min(0.25, max(0.08, pad_sec * 0.75))
    tail_pad = min(0.35, max(0.18, pad_sec))
    noise_rms = 0.008  # 约 -42 dBFS
    hop = 160  # 10ms
    win = 320  # 20ms

    if n >= win:
        frames = np.lib.stride_tricks.sliding_window_view(samples_16k, win)[::hop]
        rms_env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-14)
    else:
        rms_env = np.array([float(np.sqrt(np.mean(samples_16k * samples_16k))) if n > 0 else 0.0], dtype=np.float32)

    n_env = len(rms_env)
    max_lead_frames = 35   # 向前扫描最多 0.35s 轻声起音
    max_tail_frames = 55   # 向后扫描最多 0.55s 清辅音/气声尾音

    provisional: list[dict[str, Any]] = []
    for seg in segments:
        core_s = max(0.0, float(seg["start"]))
        core_e = min(total_dur, float(seg["end"]))
        f0 = max(0, min(n_env - 1, int(core_s * 100)))
        f1 = max(f0, min(n_env - 1, int(core_e * 100)))

        min_f0 = max(0, f0 - max_lead_frames)
        scan_s = f0
        while scan_s > min_f0 and (
            rms_env[scan_s - 1] >= noise_rms or (scan_s - 2 >= min_f0 and rms_env[scan_s - 2] >= noise_rms * 1.2)
        ):
            scan_s -= 1

        max_f1 = min(n_env - 1, f1 + max_tail_frames)
        scan_e = f1
        while scan_e < max_f1 and (
            rms_env[scan_e + 1] >= noise_rms or (scan_e + 2 <= max_f1 and rms_env[scan_e + 2] >= noise_rms * 1.2)
        ):
            scan_e += 1

        env_s = min(core_s, scan_s * 0.01)
        env_e = max(core_e, min(total_dur, (scan_e + 2) * 0.01))
        provisional.append({
            **seg,
            "core_start": core_s,
            "core_end": core_e,
            "env_start": env_s,
            "env_end": env_e,
            "start": round(max(0.0, env_s - lead_pad), 6),
            "end": round(min(total_dur, env_e + tail_pad), 6),
        })

    # 防邻段侵入校验：保持相邻包络间安全缝隙，绝不切进前/后句的核心与已追踪包络
    safety_gap = 0.03
    for i in range(len(provisional) - 1):
        a = provisional[i]
        b = provisional[i + 1]
        if a["end"] + safety_gap > b["start"]:
            left_bound = max(a["core_end"], min(a["env_end"], b["core_start"]))
            right_bound = min(b["core_start"], max(b["env_start"], a["core_end"]))
            if left_bound + safety_gap <= right_bound:
                mid = 0.5 * (left_bound + right_bound)
                a["end"] = round(mid - safety_gap * 0.5, 6)
                b["start"] = round(mid + safety_gap * 0.5, 6)
            else:
                mid = 0.5 * (a["core_end"] + b["core_start"])
                a["end"] = round(max(a["core_end"], mid - 0.005), 6)
                b["start"] = round(min(b["core_start"], mid + 0.005), 6)

    return [
        {
            "start": max(0.0, s["start"]),
            "end": min(total_dur, s["end"]),
            "forced_boundary": bool(s.get("forced_boundary")),
            "merged_atoms": int(s.get("merged_atoms", 1)),
        }
        for s in provisional
        if s["end"] > s["start"]
    ]


def detect_speaker_drop(windows: list[dict[str, Any]], best_score: float) -> bool:
    """识别片段内部滑动窗口出现明显角色切换（极可能前后半句混入他人声音）。"""
    if len(windows) < 2 or best_score < 0.65:
        return False
    min_sc = min(float(w["score"]) for w in windows)
    return min_sc < 0.42 and (best_score - min_sc) >= 0.25


def _sliding_windows(length: int, window: int = 32000, stride: int = 16000) -> list[tuple[int, int]]:
    if length <= window:
        return [(0, length)]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return [(s, s + window) for s in starts]


def build_text_checks(
    text: str,
    segments: list[dict],
    forced_boundary: bool = False,
    speaker_drop: bool = False,
    clipping: bool = False,
    speech_ratio: float | None = None,
) -> list[str]:
    checks: list[str] = []
    if forced_boundary:
        checks.append("长句在上限处被强制切分，请试听首尾是否截断发音")
    if speaker_drop:
        checks.append("滑窗声纹检测到片内可能混入其他角色声音，请核对起止边界")
    if clipping:
        checks.append("检测到波形峰值接近 0 dBFS 削波失真，建议切换音轨或检查爆音")
    if speech_ratio is not None and speech_ratio < 0.25 and text.strip():
        checks.append("有效语音占比较低（静音留白偏多），建议适当收紧首尾边界")
    if not text.strip():
        checks.append("未识别出日语台词文本，请试听确认是否为纯气息或环境音")
        return checks
    if any(isinstance(s.get("avg_logprob"), (int, float)) and s["avg_logprob"] < -1.0 for s in segments):
        checks.append("识别置信度较低 (avg_logprob < -1)，建议重点复听校对")
    if any(isinstance(s.get("no_speech_prob"), (int, float)) and s["no_speech_prob"] > 0.6 for s in segments):
        checks.append("静音/非人声概率较高，请确认是否为有效角色对白")
    norm = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text), flags=re.UNICODE)
    if any(isinstance(s.get("compression_ratio"), (int, float)) and s["compression_ratio"] > 2.4 for s in segments) or bool(
        re.search(r"(.{4,60}?)\1{2,}", norm)
    ):
        checks.append("检测到疑似重复复读文本，请核对原声")
    if not any("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" for c in text):
        checks.append("未包含日语假名或汉字，请核对台词内容")
    return checks


class ModelEngine:
    """进程内单例模型管理器：惰性加载、快速校验、支持 GPU 优先与显存安全回收。"""

    def __init__(self, model_dir: Path, cache_dir: Path):
        self.model_dir = model_dir.resolve()
        self.emb_cache_dir = (cache_dir / "embeddings").resolve()
        self._lock = threading.RLock()
        self._vad_session = None
        self._speaker_session = None
        self._speaker_device = "cpu"
        self._whisper_model = None
        self._whisper_device: str | None = None
        self._mem_embeddings: dict[str, np.ndarray] = {}
        self._ref_vectors: dict[str, np.ndarray] = {}

    def _require_model_files(self, key: str) -> dict[str, Any]:
        manifest_file = self.model_dir / "manifest.json"
        if not manifest_file.is_file():
            raise ModelError("本地模型尚未安装，请先运行: .\\.venv\\Scripts\\python.exe scripts\\setup_models.py --models all")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        entry = manifest.get("models", {}).get(key)
        if not entry or not entry.get("files"):
            raise ModelError(f"缺少模型 {key}，请运行 scripts/setup_models.py 安装")
        for f in entry["files"]:
            target = (self.model_dir / f["path"]).resolve()
            if not target.is_file() or target.stat().st_size != f["size"]:
                raise ModelError(f"模型文件缺失或大小不符 ({f['path']})，请重新运行 scripts/setup_models.py")
        return entry

    def clear_caches(self) -> None:
        with self._lock:
            self._mem_embeddings.clear()
            self._ref_vectors.clear()

    def unload_whisper(self) -> None:
        with self._lock:
            if self._whisper_model is not None:
                self._whisper_model = None
                self._whisper_device = None
                gc.collect()

    def unload_speaker(self) -> None:
        with self._lock:
            if self._speaker_session is not None:
                self._speaker_session = None
                self._speaker_device = "cpu"
                gc.collect()

    @staticmethod
    def _is_cuda_oom_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            kw in msg
            for kw in ("bfc_arena", "available memory", "allocateraw", "out of memory", "cuda_error_out_of_memory")
        )

    @staticmethod
    def _make_shrink_run_options():
        try:
            import onnxruntime as ort

            ro = ort.RunOptions()
            ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
            return ro
        except Exception:
            return None

    def _get_vad_session(self):
        if self._vad_session is None:
            self._require_model_files("silero")
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 2
            self._vad_session = ort.InferenceSession(
                str(self.model_dir / "silero" / "silero_vad.onnx"),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )
        return self._vad_session

    def _get_speaker_session(self, device_mode: str = "auto"):
        want_cuda = device_mode != "cpu"
        target_dev = "cuda" if want_cuda else "cpu"
        if self._speaker_session is not None and self._speaker_device == target_dev:
            return self._speaker_session, self._speaker_device
        if self._speaker_session is not None:
            self._speaker_session = None
            self._speaker_device = "cpu"
            gc.collect()

        self._require_model_files("speaker")
        import onnxruntime as ort

        ort.set_default_logger_severity(4)
        opts = ort.SessionOptions()
        opts.log_severity_level = 4
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        # 变长语音输入下必须关闭 mem_pattern，防止 CUDA BFC Arena 按形状持续累积占满 2 GiB 上限
        opts.enable_mem_pattern = False
        model_path = str(self.model_dir / "speaker" / "voxblink2_samresnet34.onnx")

        if want_cuda and configure_cuda_dlls() and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                providers = [
                    (
                        "CUDAExecutionProvider",
                        {
                            "use_tf32": "0",
                            "gpu_mem_limit": str(2 * 1024**3),
                            "cudnn_conv_algo_search": "DEFAULT",
                        },
                    ),
                    "CPUExecutionProvider",
                ]
                sess = ort.InferenceSession(model_path, providers=providers, sess_options=opts)
                if "CUDAExecutionProvider" in sess.get_providers():
                    self._speaker_session = sess
                    self._speaker_device = "cuda"
                    return sess, "cuda"
            except Exception:
                if device_mode == "cuda":
                    raise

        if device_mode == "cuda":
            raise ModelError("无法在 CUDA 上初始化声纹模型")
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=opts)
        self._speaker_session = sess
        self._speaker_device = "cpu"
        return sess, "cpu"

    def run_vad_probs(
        self,
        samples_16k: np.ndarray,
        cancel: threading.Event | None = None,
    ) -> list[float]:
        with self._lock:
            session = self._get_vad_session()
            state = np.zeros((2, 1, 128), dtype=np.float32)
            context = np.zeros((1, 64), dtype=np.float32)
            sr = np.array(16000, dtype=np.int64)
            probs: list[float] = []

            for start in range(0, len(samples_16k), 512):
                if (start // 512) % 64 == 0:
                    _check_cancel(cancel)
                chunk = samples_16k[start : start + 512]
                if len(chunk) < 512:
                    chunk = np.pad(chunk, (0, 512 - len(chunk)))
                frame = np.concatenate([context, chunk[None, :]], axis=1)
                out, state = session.run(None, {"input": frame, "state": state, "sr": sr})
                context = frame[:, -64:]
                probs.append(float(out.reshape(-1)[0]))
        return probs

    def run_vad(
        self,
        audio_path: Path,
        params: dict[str, Any],
        cancel: threading.Event | None = None,
    ) -> tuple[list[dict[str, Any]], str]:
        _check_cancel(cancel)
        samples = load_16k_mono(audio_path, cancel=cancel)
        probs = self.run_vad_probs(samples, cancel=cancel)
        return extract_speech_segments(probs, len(samples), params), "cpu"

    def _ensure_ref_matrix_locked(
        self,
        references: list[dict[str, Any]],
        device_mode: str = "auto",
        batch_size: int = 8,
        cancel: threading.Event | None = None,
    ) -> np.ndarray:
        missing_refs: list[tuple[str, np.ndarray]] = []
        for ref in references:
            fp = ref["fingerprint"]
            if fp not in self._ref_vectors:
                missing_refs.append((fp, load_16k_mono(ref["path"], cancel=cancel)))
        if missing_refs:
            vecs, _ = self._embed_batch([s for _, s in missing_refs], device_mode, batch_size, cancel)
            for (fp, _), vec in zip(missing_refs, vecs):
                self._ref_vectors[fp] = vec
        return np.stack([self._ref_vectors[r["fingerprint"]] for r in references])

    def embed_16k_segments(
        self,
        samples_16k: np.ndarray,
        segments: list[dict[str, Any]],
        references: list[dict[str, Any]] | None = None,
        device_mode: str = "auto",
        batch_size: int = 8,
        cancel: threading.Event | None = None,
    ) -> tuple[list[np.ndarray], np.ndarray | None, str]:
        """直接从内存 16kHz 数组切片批量提取声纹向量与参考矩阵，供声纹感知整句聚合使用。"""
        if not segments:
            return [], None, "cpu"
        slices: list[np.ndarray] = []
        n = len(samples_16k)
        for seg in segments:
            s0 = max(0, min(n, round(float(seg["start"]) * 16000)))
            s1 = max(s0 + 400, min(n, round(float(seg["end"]) * 16000)))
            slices.append(samples_16k[s0:s1])
        with self._lock:
            ref_matrix = (
                self._ensure_ref_matrix_locked(references, device_mode, batch_size, cancel)
                if references
                else None
            )
            vectors, actual_dev = self._embed_batch(slices, device_mode, batch_size, cancel)
        return vectors, ref_matrix, actual_dev

    def embed_single_slice(
        self,
        samples_slice: np.ndarray,
        device_mode: str = "auto",
        batch_size: int = 8,
        cancel: threading.Event | None = None,
    ) -> np.ndarray:
        with self._lock:
            vecs, _ = self._embed_batch([samples_slice], device_mode, batch_size, cancel)
        return vecs[0]

    def _run_speaker_batch(
        self,
        stacked: np.ndarray,
        device_mode: str,
        shrink_arena: bool = False,
    ) -> tuple[np.ndarray, str]:
        session, actual_dev = self._get_speaker_session(device_mode)
        input_name = session.get_inputs()[0].name
        run_opts = self._make_shrink_run_options() if (shrink_arena and actual_dev == "cuda") else None

        def _invoke(sess, in_name: str, arr: np.ndarray, ro) -> np.ndarray:
            if ro is not None:
                out = sess.run(None, {in_name: arr}, run_options=ro)[0]
            else:
                out = sess.run(None, {in_name: arr})[0]
            return np.asarray(out, dtype=np.float32).reshape(len(arr), -1)

        try:
            return _invoke(session, input_name, stacked, run_opts), actual_dev
        except Exception as exc:
            if actual_dev != "cuda" or not self._is_cuda_oom_error(exc):
                raise
            # 重建 CUDA 会话清空碎片化 Arena 并拆分为 batch=1 重试；auto 模式仍不足则平滑回退 CPU
            self.unload_speaker()
            try:
                session, actual_dev = self._get_speaker_session(device_mode)
                input_name = session.get_inputs()[0].name
                ro_retry = self._make_shrink_run_options() if actual_dev == "cuda" else None
                if len(stacked) > 1:
                    parts = [_invoke(session, input_name, stacked[i : i + 1], ro_retry) for i in range(len(stacked))]
                    return np.concatenate(parts, axis=0), actual_dev
                return _invoke(session, input_name, stacked, ro_retry), actual_dev
            except Exception as retry_exc:
                if device_mode == "cuda" or not self._is_cuda_oom_error(retry_exc):
                    raise
                self.unload_speaker()
                session, actual_dev = self._get_speaker_session("cpu")
                input_name = session.get_inputs()[0].name
                return _invoke(session, input_name, stacked, None), actual_dev

    def _embed_batch(
        self,
        sample_list: list[np.ndarray],
        device_mode: str = "auto",
        batch_size: int = 8,
        cancel: threading.Event | None = None,
    ) -> tuple[list[np.ndarray], str]:
        vectors: list[np.ndarray | None] = [None] * len(sample_list)
        pending_indices: dict[str, list[int]] = {}
        shape_groups: dict[tuple[int, ...], list[tuple[str, np.ndarray]]] = {}

        self.emb_cache_dir.mkdir(parents=True, exist_ok=True)
        for idx, samples in enumerate(sample_list):
            _check_cancel(cancel)
            if len(samples) < 400:
                samples = np.pad(samples, (0, 400 - len(samples)))
            key = hashlib.sha256(SPEAKER_PREPROCESSING.encode() + np.asarray(samples, dtype="<f4").tobytes()).hexdigest()

            if key in self._mem_embeddings:
                vectors[idx] = self._mem_embeddings[key]
                continue
            disk_file = self.emb_cache_dir / f"{key}.npy"
            if disk_file.is_file():
                try:
                    vec = np.load(disk_file, allow_pickle=False)
                    if vec.dtype == np.float32 and vec.ndim == 1 and vec.size > 0:
                        self._mem_embeddings[key] = vec
                        vectors[idx] = vec
                        continue
                except Exception:
                    pass

            if key in pending_indices:
                pending_indices[key].append(idx)
            else:
                pending_indices[key] = [idx]
                feats = compute_fbank(samples)
                shape_groups.setdefault(feats.shape, []).append((key, feats))

        if not shape_groups:
            return [v for v in vectors if v is not None], "cache"

        actual_dev = "cpu"
        step = max(1, batch_size)
        batches: list[list[tuple[str, np.ndarray]]] = [
            group[offset : offset + step]
            for group in shape_groups.values()
            for offset in range(0, len(group), step)
        ]
        total_batches = len(batches)
        shrink_tail = len(shape_groups) > 8

        for b_idx, batch in enumerate(batches):
            _check_cancel(cancel)
            stacked = np.stack([f for _, f in batch])
            want_shrink = (b_idx + 1) % 32 == 0 or (shrink_tail and b_idx == total_batches - 1)
            arr, actual_dev = self._run_speaker_batch(stacked, device_mode, shrink_arena=want_shrink)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            normed = arr / np.maximum(norms, 1e-12)

            for (key, _), vec in zip(batch, normed):
                self._mem_embeddings[key] = vec
                if len(self._mem_embeddings) > 8192:
                    self._mem_embeddings.pop(next(iter(self._mem_embeddings)))
                tmp_npy = self.emb_cache_dir / f".{key}.tmp.npy"
                try:
                    with tmp_npy.open("wb") as fp:
                        np.save(fp, vec, allow_pickle=False)
                    os.replace(tmp_npy, self.emb_cache_dir / f"{key}.npy")
                finally:
                    tmp_npy.unlink(missing_ok=True)
                for target_i in pending_indices[key]:
                    vectors[target_i] = vec

        return [v for v in vectors if v is not None], actual_dev

    def run_score(
        self,
        audio_or_samples: Path | np.ndarray,
        references: list[dict[str, Any]],
        device_mode: str = "auto",
        batch_size: int = 8,
        cancel: threading.Event | None = None,
    ) -> tuple[float, list[dict[str, float]], str]:
        if not references:
            raise ModelError("当前没有已启用的角色参考样本")
        _check_cancel(cancel)
        samples = audio_or_samples if isinstance(audio_or_samples, np.ndarray) else load_16k_mono(audio_or_samples, cancel=cancel)
        ranges = _sliding_windows(len(samples))

        with self._lock:
            ref_matrix = self._ensure_ref_matrix_locked(references, device_mode, batch_size, cancel)
            win_vectors, actual_dev = self._embed_batch(
                [samples[a:b] for a, b in ranges], device_mode, batch_size, cancel
            )

        top_k = min(5, len(references))
        windows: list[dict[str, float]] = []
        for (a, b), vec in zip(ranges, win_vectors):
            sims = np.clip(ref_matrix @ vec, -1.0, 1.0)
            best_k = np.sort(sims)[-top_k:]
            windows.append({"start": a / 16000.0, "end": b / 16000.0, "score": float(best_k.mean())})

        best_score = max(w["score"] for w in windows)
        return best_score, windows, actual_dev

    def _get_whisper(self, target_device: str):
        if self._whisper_model is not None and self._whisper_device == target_device:
            return self._whisper_model
        self._whisper_model = None
        gc.collect()
        self._require_model_files("whisper")
        if target_device == "cuda" and not configure_cuda_dlls():
            raise ModelError("当前环境缺少 CUDA 12 / cuDNN 9 动态库，可改用 CPU 重试")

        from faster_whisper import WhisperModel

        model = WhisperModel(
            str(self.model_dir / "whisper-large-v3"),
            device=target_device,
            compute_type="int8_float16" if target_device == "cuda" else "int8",
            local_files_only=True,
            num_workers=1,
            cpu_threads=4,
        )
        self._whisper_model = model
        self._whisper_device = target_device
        return model

    def run_transcribe(
        self,
        audio_or_samples: Path | np.ndarray,
        device_mode: str = "auto",
        force_cpu: bool = False,
        forced_boundary: bool = False,
        speaker_drop: bool = False,
        clipping: bool = False,
        speech_ratio: float | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        _check_cancel(cancel)
        samples = audio_or_samples if isinstance(audio_or_samples, np.ndarray) else load_16k_mono(audio_or_samples, cancel=cancel)
        want_dev = "cpu" if (force_cpu or device_mode == "cpu") else "cuda"
        ja_punct_prompt = "こんにちは。はい、そうですか？なるほど、分かりました！"
        prompt_frags = ("はい、そうですか", "なるほど、分かりました")

        def _decode(model_obj, prompt_text: str | None) -> tuple[str, list[dict[str, Any]]]:
            segments_iter, _ = model_obj.transcribe(
                samples,
                language="ja",
                task="transcribe",
                beam_size=5,
                initial_prompt=prompt_text,
                condition_on_previous_text=False,
                vad_filter=False,
                word_timestamps=False,
            )
            segs: list[dict[str, Any]] = []
            for seg in segments_iter:
                _check_cancel(cancel)
                segs.append({
                    "start": float(seg.start) if math.isfinite(seg.start) else 0.0,
                    "end": float(seg.end) if math.isfinite(seg.end) else 0.0,
                    "text": seg.text,
                    "avg_logprob": float(seg.avg_logprob) if math.isfinite(seg.avg_logprob) else None,
                    "no_speech_prob": float(seg.no_speech_prob) if math.isfinite(seg.no_speech_prob) else None,
                    "compression_ratio": float(seg.compression_ratio) if math.isfinite(seg.compression_ratio) else None,
                })
            return "".join(s["text"] for s in segs).strip(), segs

        with self._lock:
            try:
                model = self._get_whisper(want_dev)
                actual_dev = want_dev
            except Exception:
                if device_mode == "cuda" or want_dev == "cpu":
                    raise
                model = self._get_whisper("cpu")
                actual_dev = "cpu"

            _check_cancel(cancel)
            text, segments = _decode(model, ja_punct_prompt)
            suspicious = any(frag in text for frag in prompt_frags) or (
                segments and all((s.get("no_speech_prob") or 0.0) > 0.85 for s in segments)
            )
            if suspicious:
                text, segments = _decode(model, None)

        checks = build_text_checks(
            text,
            segments,
            forced_boundary=forced_boundary,
            speaker_drop=speaker_drop,
            clipping=clipping,
            speech_ratio=speech_ratio,
        )
        return {"text": text, "segments": segments, "checks": checks, "device": actual_dev}

    def diagnostics(self) -> dict[str, Any]:
        pkgs = {}
        for name in ("numpy", "soundfile", "onnxruntime-gpu", "onnxruntime", "kaldi-native-fbank", "faster-whisper", "ctranslate2"):
            try:
                pkgs[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pkgs[name] = None

        manifest_file = self.model_dir / "manifest.json"
        models_status: dict[str, Any] = {}
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            for name, meta in manifest.get("models", {}).items():
                files = meta.get("files", [])
                ok = bool(files) and all(
                    (self.model_dir / f["path"]).is_file() and (self.model_dir / f["path"]).stat().st_size == f["size"]
                    for f in files
                )
                models_status[name] = {"ready": ok, "revision": meta.get("revision"), "file_count": len(files)}
        else:
            models_status = {"silero": {"ready": False}, "speaker": {"ready": False}, "whisper": {"ready": False}}

        return {
            "model_dir": str(self.model_dir),
            "cuda_dlls_ready": configure_cuda_dlls(),
            "gpu": gpu_memory_info(),
            "packages": pkgs,
            "models": models_status,
        }
