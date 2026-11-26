"""隔离式 Style-Bert-VITS2 与 GPT-SoVITS 双引擎本机推理管理器。"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4


class TtsError(RuntimeError):
    pass


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _resolve_bundle_path(base_dir: Path, raw_path: Any) -> Path | None:
    if not raw_path:
        return None
    p = Path(str(raw_path))
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


_GSV_DEFAULT_STYLES = [
    "Astral_RAG_Local",
    "Auto_Director",
    "Fusion_Default",
    "command_calm",
    "reasoning_deploy",
    "casual_request",
    "firm_creed",
    "scold_tsukkomi",
    "deep_monologue",
]


class TtsEngine:
    """管理独立 .venv-sbv2 / .venv-gsv 常驻合成子进程，双引擎显存互斥且空闲 5 分钟自动卸载。"""

    def __init__(
        self,
        root_dir: Path,
        idle_timeout: float = 300.0,
        custom_runner: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
    ):
        self.root_dir = root_dir.resolve()
        self.runs_dir = self.root_dir / "runs"
        self.bert_dir = self.runs_dir / "sbv2_bert_cache" / "deberta-v2-large-japanese-char-wwm"
        self.outputs_dir = self.runs_dir / "tts_outputs"
        py_rel = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        self.venv_python = self.root_dir / ".venv-sbv2" / py_rel
        self.worker_script = Path(__file__).resolve().parent / "_tts_worker.py"
        self.gsv_venv_python = self.root_dir / ".venv-gsv" / py_rel
        self.gsv_repo_dir = self.runs_dir / "gsv_runtime" / "GPT-SoVITS"
        self.gsv_worker_script = Path(__file__).resolve().parent / "_gsv_worker.py"
        self.idle_timeout = idle_timeout
        self.custom_runner = custom_runner

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._active_engine: str | None = None
        self._worker_gpu: str | None = None
        self._last_used = 0.0
        self._score_engine: Any = None
        self._ref_cache: dict[str, tuple[list[dict[str, Any]], Any]] = {}
        self._reaper_stop = threading.Event()
        self._reaper = threading.Thread(target=self._reap_loop, name="yuko-tts-reaper", daemon=True)
        self._reaper.start()

    def _discover_gsv_models(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        for bundle_file in sorted(self.runs_dir.rglob("gsv_bundle.json"), key=_safe_mtime, reverse=True):
            try:
                raw = json.loads(bundle_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            entries = raw.get("bundles") if isinstance(raw, dict) and isinstance(raw.get("bundles"), list) else [raw]
            base_dir = bundle_file.parent
            rel_bundle = bundle_file.relative_to(self.runs_dir).as_posix()

            for idx, b in enumerate(entries):
                if not isinstance(b, dict):
                    continue
                s1 = _resolve_bundle_path(base_dir, b.get("s1_ckpt"))
                s2 = _resolve_bundle_path(base_dir, b.get("s2_ckpt"))
                refs_dir = _resolve_bundle_path(base_dir, b.get("refs_dir"))
                rag_dir = _resolve_bundle_path(base_dir, b.get("rag_dir"))
                bwe_ckpt = _resolve_bundle_path(base_dir, b.get("bwe_ckpt"))
                if not s1 or not s2 or not refs_dir:
                    continue
                if not (s1.is_file() and s2.is_file() and refs_dir.is_dir()):
                    continue

                bkey = str(b.get("id") or b.get("name") or idx)
                rel = f"{rel_bundle}#{bkey}"
                mid = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
                size_mb = round((s1.stat().st_size + s2.stat().st_size) / (1024 * 1024), 2)
                if bwe_ckpt and bwe_ckpt.is_file():
                    size_mb = round(size_mb + bwe_ckpt.stat().st_size / (1024 * 1024), 2)
                styles = b.get("styles") if isinstance(b.get("styles"), list) and b.get("styles") else list(_GSV_DEFAULT_STYLES)
                models.append({
                    "id": mid,
                    "name": str(b.get("name") or f"{base_dir.parent.name}_{s2.stem}"),
                    "speaker": str(b.get("speaker") or "YukoShionji (小倉唯)"),
                    "version": str(b.get("version") or "v2ProPlus"),
                    "engine": "gsv",
                    "sample_rate": int(b.get("sample_rate") or (48000 if (bwe_ckpt and bwe_ckpt.is_file()) else 32000)),
                    "has_rag": bool(rag_dir and (rag_dir / "rag_catalog.json").is_file()),
                    "has_bwe": bool(bwe_ckpt and bwe_ckpt.is_file()),
                    "priority": int(b.get("priority", 100)),
                    "styles": [str(s) for s in styles],
                    "size_mb": size_mb,
                    "rel_path": rel,
                    "_engine": "gsv",
                    "_mtime": max(_safe_mtime(bundle_file), _safe_mtime(s2)),
                    "_s1_ckpt": str(s1),
                    "_s2_ckpt": str(s2),
                    "_refs_dir": str(refs_dir),
                    "_rag_dir": str(rag_dir) if rag_dir and (rag_dir / "rag_catalog.json").is_file() else None,
                    "_bwe_ckpt": str(bwe_ckpt) if bwe_ckpt and bwe_ckpt.is_file() else None,
                    "_default_ref": str(b.get("default_ref") or "ref_05_scold_tsukkomi.wav"),
                    "_default_params": b.get("default_params") if isinstance(b.get("default_params"), dict) else {},
                })
        return models

    def discover_models(self) -> list[dict[str, Any]]:
        if not self.runs_dir.is_dir():
            return []
        models = self._discover_gsv_models()
        for ckpt in sorted(self.runs_dir.rglob("*.safetensors"), key=_safe_mtime, reverse=True):
            cfg_path = ckpt.parent / "config.json"
            style_path = ckpt.parent / "style_vectors.npy"
            if not cfg_path.is_file() or not style_path.is_file():
                continue
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                size_mb = round(ckpt.stat().st_size / (1024 * 1024), 2)
            except Exception:
                continue
            style2id = (cfg.get("data") or {}).get("style2id") or {"Neutral": 0}
            rel = ckpt.relative_to(self.runs_dir).as_posix()
            mid = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
            models.append({
                "id": mid,
                "name": ckpt.stem,
                "speaker": cfg.get("model_name") or ckpt.parent.name,
                "version": cfg.get("version") or "2.7.0-JP-Extra",
                "engine": "sbv2",
                "priority": 10,
                "styles": list(style2id.keys()),
                "size_mb": size_mb,
                "rel_path": rel,
                "_engine": "sbv2",
                "_mtime": _safe_mtime(ckpt),
                "_ckpt_path": str(ckpt.resolve()),
                "_cfg_path": str(cfg_path.resolve()),
                "_style_path": str(style_path.resolve()),
            })
        models.sort(key=lambda m: (m.get("priority", 0), m.get("_mtime", 0.0)), reverse=True)
        return models

    def list_baseline_samples(self) -> list[dict[str, Any]]:
        if not self.runs_dir.is_dir():
            return []
        results: list[dict[str, Any]] = []
        for pf in sorted(self.runs_dir.rglob("samples/prompts.json"), key=_safe_mtime, reverse=True):
            eval_file = pf.parent.parent / "objective_eval.json"
            eval_map: dict[str, dict[str, Any]] = {}
            if eval_file.is_file():
                try:
                    for row in json.loads(eval_file.read_text(encoding="utf-8")):
                        eval_map[row["file"]] = row
                except Exception:
                    pass
            try:
                items = json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for item in items:
                wav = pf.parent / item["file"]
                if not wav.is_file():
                    continue
                ev = eval_map.get(item["file"], {})
                rel = wav.relative_to(self.runs_dir).as_posix()
                results.append({
                    "file": item["file"],
                    "text": item["text"],
                    "duration_sec": item.get("duration_sec", 0.0),
                    "speaker_similarity": ev.get("yuko_speaker_similarity"),
                    "whisper_asr": ev.get("whisper_asr"),
                    "audio_url": f"/api/v1/tts/baseline-audio?rel={rel}",
                })
            if results:
                break
        return results

    def list_history(self) -> list[dict[str, Any]]:
        hist_file = self.outputs_dir / "history.json"
        if not hist_file.is_file():
            return []
        try:
            rows = json.loads(hist_file.read_text(encoding="utf-8"))
        except Exception:
            return []
        valid = [r for r in rows if isinstance(r, dict) and r.get("filename") and (self.outputs_dir / r["filename"]).is_file()]
        return valid

    def record_history(self, entry: dict[str, Any], max_items: int = 60) -> None:
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        hist_file = self.outputs_dir / "history.json"
        with self._lock:
            items = self.list_history()
            items = [x for x in items if x.get("id") != entry.get("id")]
            items.insert(0, entry)
            kept = items[:max_items]
            tmp = hist_file.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, hist_file)

    def delete_history_item(self, item_id: str) -> None:
        hist_file = self.outputs_dir / "history.json"
        with self._lock:
            items = self.list_history()
            target = next((x for x in items if x.get("id") == item_id), None)
            if target and target.get("filename"):
                (self.outputs_dir / target["filename"]).unlink(missing_ok=True)
            rem = [x for x in items if x.get("id") != item_id]
            if hist_file.parent.is_dir():
                tmp = hist_file.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(rem, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, hist_file)

    def clear_history(self) -> None:
        with self._lock:
            if self.outputs_dir.is_dir():
                for wav in self.outputs_dir.glob("*.wav"):
                    wav.unlink(missing_ok=True)
                (self.outputs_dir / "history.json").unlink(missing_ok=True)

    def status(self) -> dict[str, Any]:
        raw_models = self.discover_models()
        models = [
            {k: v for k, v in m.items() if not k.startswith("_")}
            for m in raw_models
        ]
        sbv2_venv = self.venv_python.is_file() or self.custom_runner is not None
        bert_ready = (self.bert_dir / "pytorch_model.bin").is_file() or self.custom_runner is not None
        sbv2_ready = sbv2_venv and bert_ready
        gsv_ready = (
            self.gsv_venv_python.is_file() and (self.gsv_repo_dir / "GPT_SoVITS").is_dir()
        ) or self.custom_runner is not None
        has_usable = any(
            (m.get("_engine") == "gsv" and gsv_ready) or (m.get("_engine", "sbv2") == "sbv2" and sbv2_ready)
            for m in raw_models
        )
        return {
            "ready": bool(has_usable),
            "venv_ready": bool(sbv2_venv or gsv_ready),
            "bert_ready": bool(bert_ready or gsv_ready),
            "gsv_ready": bool(gsv_ready),
            "active_engine": self._active_engine,
            "worker_alive": bool(self._proc and self._proc.poll() is None),
            "worker_gpu": self._worker_gpu,
            "models": models,
            "history": self.list_history(),
            "baseline_samples": self.list_baseline_samples(),
        }

    def _reap_loop(self) -> None:
        while not self._reaper_stop.wait(timeout=15.0):
            with self._lock:
                if self._proc and self._proc.poll() is None:
                    if time.monotonic() - self._last_used > self.idle_timeout:
                        self._kill_locked()

    def _kill_locked(self) -> None:
        if self._proc is None:
            self._active_engine = None
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
            self._proc.wait(timeout=3.0)
        except Exception:
            self._proc.kill()
        finally:
            self._proc = None
            self._active_engine = None
            self._worker_gpu = None

    def unload(self) -> None:
        with self._lock:
            self._kill_locked()

    def close(self) -> None:
        self._reaper_stop.set()
        self.unload()

    def _ensure_worker_locked(self, engine_kind: str = "sbv2") -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            if self._active_engine == engine_kind:
                return self._proc
            # 双引擎显存严格互斥：切换引擎时先彻底卸载旧子进程
            self._kill_locked()

        if engine_kind == "gsv":
            if not self.gsv_venv_python.is_file() or not (self.gsv_repo_dir / "GPT_SoVITS").is_dir():
                raise TtsError("本地 GPT-SoVITS 推理环境尚未就绪，请运行: .\\.venv\\Scripts\\python.exe scripts\\setup_gsv_local.py")
            cmd = [str(self.gsv_venv_python), "-u", str(self.gsv_worker_script), str(self.gsv_repo_dir)]
            label = "GPT-SoVITS"
        else:
            if not self.venv_python.is_file():
                raise TtsError("本地 SBV2 推理环境尚未就绪，请运行: .\\.venv\\Scripts\\python.exe scripts\\setup_sbv2_local.py")
            cmd = [str(self.venv_python), "-u", str(self.worker_script), str(self.bert_dir)]
            label = "Style-Bert-VITS2"

        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            creationflags=flags,
        )
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps({"cmd": "ping"}) + "\n")
        proc.stdin.flush()
        pong_line = proc.stdout.readline()
        if not pong_line:
            proc.kill()
            raise TtsError(f"{label} 推理子进程启动失败")
        pong = json.loads(pong_line)
        self._worker_gpu = pong.get("gpu")
        self._active_engine = engine_kind
        self._proc = proc
        return proc

    def _prune_outputs(self, max_files: int = 80) -> None:
        if not self.outputs_dir.is_dir():
            return
        wavs = sorted(self.outputs_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in wavs[max_files:]:
            stale.unlink(missing_ok=True)

    def _score_wav_against_refs(self, wav_path: Path, refs_dir: Path) -> float | None:
        """在主进程 CPU 上用 VoxBlink2 轻量评分（零显存竞争，约 20ms/句）支持在线 Best-of-N 优选。"""
        models_dir = self.root_dir / "data" / "models"
        if not models_dir.is_dir() or not any(models_dir.rglob("voxblink2*.onnx")):
            return None
        try:
            from ..media.edl_stream import load_16k_mono_from_file
            from .models import ModelEngine, _ref_similarity

            if self._score_engine is None:
                self._score_engine = ModelEngine(models_dir, self.root_dir / "data" / "workspace" / "cache")

            rkey = str(refs_dir.resolve())
            if rkey not in self._ref_cache:
                ref_files = sorted(refs_dir.glob("*.wav"))
                if not ref_files:
                    return None
                refs = [{"id": p.stem, "name": p.stem, "path": str(p), "fingerprint": p.stem} for p in ref_files]
                mat = self._score_engine._ensure_ref_matrix_locked(refs, device_mode="cpu", batch_size=6)
                self._ref_cache[rkey] = (refs, mat)

            _, ref_mat = self._ref_cache[rkey]
            pcm_16k = load_16k_mono_from_file(wav_path)
            vec = self._score_engine.embed_single_slice(pcm_16k, device_mode="cpu")
            sim = _ref_similarity(vec, ref_mat)
            return round(float(sim), 4) if sim is not None else None
        except Exception:
            return None

    def synthesize(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text") or "").strip()
        if not text:
            raise TtsError("请输入要合成的日语台词")
        if len(text) > 2000:
            raise TtsError("单次合成文本最长支持 2000 字符")

        models = self.discover_models()
        if not models:
            raise TtsError("未在 runs/ 目录下找到已训练的 TTS 模型权重")
        model_id = payload.get("model_id")
        picked = next((m for m in models if m["id"] == model_id), models[0])
        engine_kind = str(picked.get("_engine") or "sbv2")

        best_of = max(1, min(3, int(payload.get("best_of") or 1)))
        if engine_kind != "gsv" or self.custom_runner is not None:
            best_of = 1

        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        out_id = f"tts_{int(time.time())}_{uuid4().hex[:8]}"
        out_wav = self.outputs_dir / f"{out_id}.wav"
        bo3_scores: list[dict[str, Any]] = []

        if self.custom_runner is not None:
            res = self.custom_runner({**payload, "model": picked}, out_wav)
        else:
            with self._lock:
                proc = self._ensure_worker_locked(engine_kind)
                self._last_used = time.monotonic()

                def _send_once(req_dict: dict[str, Any]) -> dict[str, Any]:
                    assert proc.stdin and proc.stdout
                    try:
                        proc.stdin.write(json.dumps(req_dict, ensure_ascii=False) + "\n")
                        proc.stdin.flush()
                        resp_line = proc.stdout.readline()
                        if not resp_line:
                            self._kill_locked()
                            raise TtsError("TTS 推理子进程意外中断")
                        out_res = json.loads(resp_line)
                    except TtsError:
                        raise
                    except Exception as exc:
                        self._kill_locked()
                        raise TtsError(f"TTS 通信异常: {exc}") from exc
                    self._last_used = time.monotonic()
                    if not out_res.get("ok"):
                        raise TtsError(out_res.get("error") or "TTS 合成失败")
                    return out_res

                if engine_kind == "gsv":
                    dp = picked.get("_default_params") or {}
                    base_seed = int(dp.get("seed", 42))
                    seeds = [base_seed, base_seed + 735, base_seed + 1984][:best_of]
                    cand_records: list[tuple[float, Path, dict[str, Any], int]] = []
                    refs_dir_path = Path(picked["_refs_dir"])

                    for idx_c, sd in enumerate(seeds):
                        cand_wav = out_wav if best_of == 1 else self.outputs_dir / f"{out_id}_c{idx_c}.wav"
                        req: dict[str, Any] = {
                            "id": f"{out_id}_c{idx_c}",
                            "version": picked.get("version", "v2ProPlus"),
                            "s1_ckpt": picked["_s1_ckpt"],
                            "s2_ckpt": picked["_s2_ckpt"],
                            "refs_dir": picked["_refs_dir"],
                            "default_ref": picked.get("_default_ref", "ref_05_scold_tsukkomi.wav"),
                            "output_wav": str(cand_wav.resolve()),
                            "text": text,
                            "style": payload.get("style") or picked["styles"][0],
                            "speed": float(payload.get("speed", dp.get("speed", 1.0))),
                            "top_k": int(dp.get("top_k", 15)),
                            "top_p": float(dp.get("top_p", 1.0)),
                            "temperature": float(dp.get("temperature", 0.85)),
                            "repetition_penalty": float(dp.get("repetition_penalty", 1.35)),
                            "fragment_interval": float(dp.get("fragment_interval", 0.28)),
                            "seed": sd,
                        }
                        if picked.get("_rag_dir"):
                            req["rag_dir"] = picked["_rag_dir"]
                        if picked.get("_bwe_ckpt"):
                            req["bwe_ckpt"] = picked["_bwe_ckpt"]
                        if payload.get("explicit_ref_wav"):
                            req["explicit_ref_wav"] = str(payload["explicit_ref_wav"])

                        c_res = _send_once(req)
                        sim_score = self._score_wav_against_refs(cand_wav, refs_dir_path) if best_of > 1 else None
                        eff_score = float(sim_score) if sim_score is not None else (0.9 - idx_c * 0.01)
                        bo3_scores.append({
                            "seed": sd,
                            "speaker_sim": sim_score,
                            "infer_ms": c_res.get("infer_ms", 0.0),
                        })
                        cand_records.append((eff_score, cand_wav, c_res, sd))

                    if best_of == 1:
                        res = cand_records[0][2]
                    else:
                        cand_records.sort(key=lambda x: x[0], reverse=True)
                        best_score, best_wav, best_res, best_seed = cand_records[0]
                        os.replace(best_wav, out_wav)
                        for _, stale_wav, _, _ in cand_records[1:]:
                            stale_wav.unlink(missing_ok=True)
                        res = dict(best_res)
                        res["selected_seed"] = best_seed
                        res["best_sim_preview"] = best_score
                else:
                    req = {
                        "id": out_id,
                        "model_path": picked["_ckpt_path"],
                        "config_path": picked["_cfg_path"],
                        "style_vec_path": picked["_style_path"],
                        "output_wav": str(out_wav.resolve()),
                        "text": text,
                        "style": payload.get("style", "Neutral"),
                        "style_weight": float(payload.get("style_weight", 1.0)),
                        "sdp_ratio": float(payload.get("sdp_ratio", 0.2)),
                        "noise": float(payload.get("noise", 0.6)),
                        "noise_w": float(payload.get("noise_w", 0.8)),
                        "length": round(1.0 / max(0.5, min(2.0, float(payload.get("speed", 1.0)))), 4),
                        "assist_text": str(payload.get("assist_text") or ""),
                        "assist_text_weight": float(payload.get("assist_text_weight", 0.7)),
                        "pitch_scale": float(payload.get("pitch_scale", 1.0)),
                        "intonation_scale": float(payload.get("intonation_scale", 1.0)),
                    }
                    res = _send_once(req)

        self._prune_outputs()
        return {
            "id": out_id,
            "filename": out_wav.name,
            "audio_url": f"/api/v1/tts/outputs/{out_wav.name}",
            "wav_path": str(out_wav.resolve()),
            "model_name": picked["name"],
            "speaker": picked["speaker"],
            "text": text,
            "sample_rate": res.get("sample_rate", 44100),
            "duration_sec": res.get("duration_sec", 0.0),
            "infer_ms": res.get("infer_ms", 0.0),
            "device": res.get("device", "cuda"),
            "gpu": res.get("gpu"),
            "bwe_enabled": bool(res.get("bwe_enabled", False)),
            "bwe_ms": res.get("bwe_ms", 0.0),
            "matched_ref": res.get("matched_ref"),
            "best_of_used": len(bo3_scores) if bo3_scores else 1,
            "bo3_scores": bo3_scores,
        }
