"""运行于独立隔离环境 (.venv-gsv) 的常驻 GPT-SoVITS v2ProPlus 推理子进程。"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _avail_commit_gb() -> float:
    """查询 Windows 当前可用虚拟提交内存上限 (GB)，用于自适应决定是否开启 CUDAGraph。"""
    if os.name != "nt":
        return 16.0
    try:
        class _MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        stat = _MEMSTAT()
        stat.dwLength = ctypes.sizeof(_MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullAvailPageFile / (1024 ** 3)
    except Exception:
        pass
    return 16.0


# 重定向第三方库普通打印至 stderr，保证协议管道纯 JSON 通信
PROTO_OUT = sys.stdout
sys.stdout = sys.stderr
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
if "CUDAGraph" not in os.environ:
    os.environ["CUDAGraph"] = "1" if _avail_commit_gb() >= 8.0 else "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")


def _setup_runtime_paths(gsv_repo_dir: Path) -> None:
    os.chdir(gsv_repo_dir)
    # 移除 app/engines 自身目录，避免 tools.audio_sr 中的 `from models.model` 撞上本项目的 app/engines/models.py
    self_dir = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(self_dir)]
    for p in (str(gsv_repo_dir / "tools"), str(gsv_repo_dir / "GPT_SoVITS"), str(gsv_repo_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _load_refs(refs_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    refs_json = refs_dir / "refs.json"
    rows: list[dict[str, Any]] = json.loads(refs_json.read_text(encoding="utf-8"))
    by_hint: dict[str, dict[str, Any]] = {}
    by_file: dict[str, dict[str, Any]] = {}
    valid_rows: list[dict[str, Any]] = []
    for r in rows:
        rf = str(r.get("ref_file") or "")
        if not rf or not (refs_dir / rf).is_file():
            continue
        valid_rows.append(r)
        hint = str(r.get("style_hint") or "")
        if hint:
            by_hint[hint] = r
        by_file[rf] = r
    return valid_rows, by_hint, by_file


def _route_reference(
    text: str,
    style: str,
    default_ref: str,
    refs_dir: Path,
    rag_director: Any = None,
    explicit_ref_wav: str | None = None,
) -> tuple[str, str, list[str], dict[str, Any] | None]:
    valid_rows, by_hint, by_file = _load_refs(refs_dir)
    if not valid_rows:
        raise FileNotFoundError(f"参考音目录缺少有效音频: {refs_dir}")

    all_golden_paths = [str((refs_dir / r["ref_file"]).resolve()) for r in valid_rows]

    # 1) 优先处理 V6.0 178 条全景真声 RAG 检索或显式指定参考录音
    if rag_director is not None and rag_director.is_ready and (
        explicit_ref_wav or style == "Astral_RAG_Local"
    ):
        sel = rag_director.select_local(
            text=text,
            style=style,
            explicit_ref_wav=explicit_ref_wav,
        )
        if sel is not None and sel.wav_path.is_file():
            main_path = str(sel.wav_path.resolve())
            aux_paths = [p for p in all_golden_paths if p != main_path][:5]
            return main_path, sel.ref_text, aux_paths, sel.to_meta()

    # 2) 若在常规模式中传入 explicit_ref_wav（如 refs_dir 下黄金锚点或文件路径）
    if explicit_ref_wav:
        key = Path(explicit_ref_wav).name
        if key in by_file:
            chosen_exp = by_file[key]
            main_path = str((refs_dir / chosen_exp["ref_file"]).resolve())
            prompt_text = str(chosen_exp.get("text") or "").strip()
            aux_paths = [p for p in all_golden_paths if p != main_path]
            return main_path, prompt_text, aux_paths, {
                "wav": chosen_exp.get("wav", key),
                "ref_text": prompt_text,
                "emotion": chosen_exp.get("style_hint", ""),
                "style_zh": "指定参考",
                "duration": chosen_exp.get("duration", 5.0),
                "match_score": 1.0,
                "director_mode": "explicit_ref",
            }

    # 3) 回退 V5.0 黄金 6 参考与 Auto_Director 路由
    chosen: dict[str, Any] | None = None
    if style == "Auto_Director":
        if any(k in text for k in ("！", "!", "ふざけ", "馬鹿", "だめ")):
            hint = "scold_tsukkomi"
        elif any(k in text for k in ("？", "?", "なぜ", "質問")):
            hint = "reasoning_deploy"
        elif any(k in text for k in ("…", "……", "静か", "眠")):
            hint = "deep_monologue"
        elif any(k in text for k in ("アイス", "ペッパー", "お願い", "くれ")):
            hint = "casual_request"
        elif any(k in text for k in ("探偵", "死者", "真実", "僕")):
            hint = "firm_creed"
        else:
            hint = "command_calm"
        chosen = by_hint.get(hint)
    elif style in ("Fusion_Default", "", "Neutral") or style not in by_hint:
        chosen = by_file.get(default_ref)
    else:
        chosen = by_hint.get(style)

    if chosen is None:
        chosen = by_file.get(default_ref) or valid_rows[0]

    main_path = str((refs_dir / chosen["ref_file"]).resolve())
    prompt_text = str(chosen.get("text") or "").strip()
    aux_paths = [p for p in all_golden_paths if p != main_path]
    return main_path, prompt_text, aux_paths, {
        "wav": chosen.get("wav", chosen.get("ref_file", "")),
        "ref_text": prompt_text,
        "emotion": chosen.get("style_hint", ""),
        "style_zh": chosen.get("style_hint", "黄金参考"),
        "duration": chosen.get("duration", 5.0),
        "match_score": chosen.get("score", 0.9),
        "director_mode": style or "Fusion_Default",
    }


def _install_jp_lightweight_stubs() -> None:
    """阻止 chinese2 顶层无条件初始化 G2PWPinyin(onnxruntime CUDA)，纯日语推理全程不经过 g2pw。"""
    stub = types.ModuleType("text.g2pw")
    stub.G2PWPinyin = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    stub.correct_pronunciation = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    sys.modules.setdefault("text.g2pw", stub)
    sys.modules.setdefault("GPT_SoVITS.text.g2pw", stub)


def main() -> None:
    gsv_repo_dir = Path(sys.argv[1]).resolve()
    _setup_runtime_paths(gsv_repo_dir)
    _install_jp_lightweight_stubs()

    import numpy as np
    import soundfile as sf
    import torch
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    # 1) 本工坊纯日语(all_ja)推理从不调用 RoBERTa，跳过加载 1.3 GB 权重以大幅降低内存提交峰值与启动耗时
    # 2) CNHuBERT 与模型加载禁用 meta 分片映射并在步间及时 gc，避免 Windows Commit Limit 触发 bad_alloc
    def _skip_bert_load(self: Any, base_path: str) -> None:
        self.bert_tokenizer = None
        self.bert_model = None

    TTS.init_bert_weights = _skip_bert_load

    import GPT_SoVITS.feature_extractor.cnhubert as _cnhubert_mod
    _orig_hubert_load = _cnhubert_mod.HubertModel.from_pretrained
    def _safe_hubert_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("low_cpu_mem_usage", False)
        if use_cuda and "torch_dtype" not in kwargs and "dtype" not in kwargs:
            kwargs["torch_dtype"] = torch.float16
        return _orig_hubert_load(*args, **kwargs)
    _cnhubert_mod.HubertModel.from_pretrained = _safe_hubert_load

    for _method_name in ("init_t2s_weights", "init_vits_weights", "init_cnhuhbert_weights"):
        _orig_fn = getattr(TTS, _method_name)
        def _wrapped(self: Any, *args: Any, __fn: Any = _orig_fn, **kwargs: Any) -> Any:
            try:
                return __fn(self, *args, **kwargs)
            finally:
                gc.collect()
        setattr(TTS, _method_name, _wrapped)

    current_key: tuple[str, str, str] | None = None
    tts_pipeline: TTS | None = None
    rag_cache: dict[str, Any] = {}
    bwe_cache: dict[str, Any] = {}

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "ping":
            PROTO_OUT.write(
                json.dumps({"ok": True, "device": device, "gpu": gpu_name, "cuda_graph": os.environ.get("CUDAGraph") == "1"})
                + "\n"
            )
            PROTO_OUT.flush()
            continue
        if cmd == "quit":
            break

        req_id = req.get("id", "")
        try:
            s1_ckpt = str(Path(req["s1_ckpt"]).resolve())
            s2_ckpt = str(Path(req["s2_ckpt"]).resolve())
            version = str(req.get("version") or "v2ProPlus")
            refs_dir = Path(req["refs_dir"]).resolve()
            out_path = Path(req["output_wav"]).resolve()

            model_key = (version, s1_ckpt, s2_ckpt)
            if tts_pipeline is None or current_key != model_key:
                if tts_pipeline is not None:
                    if getattr(tts_pipeline, "t2s_accel", None) is not None:
                        try:
                            tts_pipeline.t2s_accel.close()
                        except Exception:
                            pass
                    del tts_pipeline
                    gc.collect()
                    if use_cuda:
                        torch.cuda.empty_cache()
                tts_cfg = TTS_Config({
                    "custom": {
                        "device": device,
                        "is_half": bool(use_cuda),
                        "version": version,
                        "t2s_weights_path": s1_ckpt,
                        "vits_weights_path": s2_ckpt,
                        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
                        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
                    }
                })
                tts_pipeline = TTS(tts_cfg)
                current_key = model_key

            text = str(req["text"]).strip()
            style = str(req.get("style") or "Auto_Director")
            default_ref = str(req.get("default_ref") or "ref_05_scold_tsukkomi.wav")
            explicit_ref_wav = req.get("explicit_ref_wav")

            rag_director = None
            rag_dir_raw = req.get("rag_dir")
            if rag_dir_raw:
                rag_key = str(Path(rag_dir_raw).resolve())
                if rag_key not in rag_cache and (Path(rag_key) / "rag_catalog.json").is_file():
                    from app.engines.rag_director import AstralRagDirector
                    rag_cache[rag_key] = AstralRagDirector(rag_key)
                rag_director = rag_cache.get(rag_key)

            main_ref_path, prompt_text, aux_paths, matched_ref_meta = _route_reference(
                text=text,
                style=style,
                default_ref=default_ref,
                refs_dir=refs_dir,
                rag_director=rag_director,
                explicit_ref_wav=str(explicit_ref_wav) if explicit_ref_wav else None,
            )

            t0 = time.perf_counter()
            gen = tts_pipeline.run({
                "text": text,
                "text_lang": "all_ja",
                "ref_audio_path": main_ref_path,
                "aux_ref_audio_paths": aux_paths,
                "prompt_text": prompt_text,
                "prompt_lang": "all_ja",
                "top_k": int(req.get("top_k", 15)),
                "top_p": float(req.get("top_p", 1.0)),
                "temperature": float(req.get("temperature", 0.85)),
                "text_split_method": "cut5",
                "batch_size": 1,
                "speed_factor": float(req.get("speed", 1.0)),
                "fragment_interval": float(req.get("fragment_interval", 0.28)),
                "seed": int(req.get("seed", 42)),
                "parallel_infer": True,
                "repetition_penalty": float(req.get("repetition_penalty", 1.35)),
            })
            sr: int | None = None
            audio: Any = None
            for sr, audio in gen:
                pass
            if sr is None or audio is None:
                raise RuntimeError("GPT-SoVITS 推理未产生音频数据")
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.squeeze()
            if arr.size and float(np.max(np.abs(arr))) > 1.5:
                arr = arr / 32768.0

            bwe_used = False
            bwe_ms = 0.0
            bwe_ckpt_raw = req.get("bwe_ckpt")
            if bwe_ckpt_raw and int(sr) == 32000:
                bwe_path = Path(str(bwe_ckpt_raw)).resolve()
                if bwe_path.is_file():
                    tb0 = time.perf_counter()
                    bkey = str(bwe_path)
                    if bkey not in bwe_cache:
                        from app.dsp.hifi_bwe import load_bwe_model
                        bwe_cache[bkey] = load_bwe_model(bwe_path, device=device)
                    bwe_model = bwe_cache[bkey]
                    arr = bwe_model.enhance_32k_numpy(arr)
                    sr = 48000
                    bwe_used = True
                    bwe_ms = round((time.perf_counter() - tb0) * 1000.0, 1)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_path.with_suffix(".tmp.wav")
            sf.write(str(tmp_out), arr, int(sr), subtype="PCM_16", format="WAV")
            os.replace(tmp_out, out_path)

            PROTO_OUT.write(
                json.dumps({
                    "id": req_id,
                    "ok": True,
                    "device": device,
                    "gpu": gpu_name,
                    "cuda_graph": os.environ.get("CUDAGraph") == "1",
                    "sample_rate": int(sr),
                    "duration_sec": round(len(arr) / float(sr), 3) if sr else 0.0,
                    "infer_ms": infer_ms,
                    "bwe_enabled": bwe_used,
                    "bwe_ms": bwe_ms,
                    "matched_ref": matched_ref_meta,
                })
                + "\n"
            )
            PROTO_OUT.flush()
        except Exception as exc:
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
