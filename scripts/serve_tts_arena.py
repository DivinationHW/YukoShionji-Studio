# -*- coding: utf-8 -*-
"""紫苑寺有子（アリス）TTS 全版本极简试听擂台服务。

完全独立运行，只读读取 runs/tts_benchmark.json、黄金参考音与本地模型权重，
绝不改动 studio.db 或 data/* 任何资产。
"""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import quote, urlparse
import webbrowser

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.engines.rag_director import AstralRagDirector  # noqa: E402
from app.engines.tts import TtsEngine, TtsError  # noqa: E402

RUNS_DIR = (ROOT_DIR / "runs").resolve()
UI_FILE = (Path(__file__).resolve().parent / "arena_ui.html").resolve()
BENCH_JSON = RUNS_DIR / "tts_benchmark.json"
REFS_JSON = RUNS_DIR / "v5_gptsovits_crown" / "artifacts" / "refs" / "refs.json"


class SynthReq(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    model_id: str | None = None
    style: str | None = None
    speed: float = Field(default=1.0, ge=0.6, le=1.6)
    best_of: int = Field(default=1, ge=1, le=3)
    explicit_ref_wav: str | None = Field(default=None, max_length=160)


class GptDirectReq(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    style: str = Field(default="Neutral", max_length=64)


def _classify_candidate(name: str) -> tuple[str, str]:
    if name.startswith("v6_"):
        if name.endswith("_48k"):
            return "v6_astral", "V6.0 Astral · 48kHz BWE"
        return "v6_astral", "V6.0 Astral · 32kHz Soup"
    if name.startswith("crown_"):
        return "v5_crown", "V5.0 Crown · v2ProPlus 32kHz"
    if name == "apex_v5dev_48k":
        return "v5dev_48k", "GPT-SoVITS v5dev LoRA 48kHz"
    if name.startswith("apex_"):
        return "v45_apex", "V4.5 Apex · v2ProPlus 32kHz"
    if name.startswith("gsv_v4_"):
        return "v5dev_48k", "GPT-SoVITS v4 LoRA 48kHz"
    if name.startswith("gsv_v2ProPlus_"):
        return "v4_gsv", "V4.0 GSV · v2ProPlus 32kHz"
    return "sbv2", "Style-Bert-VITS2 44.1kHz"


def _to_runs_rel(path: Path) -> str | None:
    resolved = path.resolve()
    if not resolved.is_relative_to(RUNS_DIR) or not resolved.is_file():
        return None
    return resolved.relative_to(RUNS_DIR).as_posix()


def _audio_url(rel: str) -> str:
    return f"/api/audio?rel={quote(rel, safe='/')}"


def create_arena_app() -> FastAPI:
    tts_engine = TtsEngine(ROOT_DIR)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            tts_engine.close()

    app = FastAPI(title="紫苑寺有子（アリス）TTS 全版本快速试听擂台", lifespan=lifespan)

    @app.middleware("http")
    async def local_guard(request: Request, call_next):
        host = request.headers.get("host", "").split(":")[0].lower()
        if host not in ("127.0.0.1", "localhost", "testserver"):
            return JSONResponse({"detail": "仅允许本机 127.0.0.1 / localhost 访问"}, status_code=403)
        origin = request.headers.get("origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.netloc != request.headers.get("host"):
                return JSONResponse({"detail": "拒绝跨站请求"}, status_code=403)
        resp = await call_next(request)
        if request.url.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.get("/", response_class=HTMLResponse)
    def index():
        if not UI_FILE.is_file():
            raise HTTPException(404, "arena_ui.html 缺失")
        return HTMLResponse(UI_FILE.read_text(encoding="utf-8"))

    @app.get("/api/data")
    def get_arena_data():
        if not BENCH_JSON.is_file():
            raise HTTPException(404, "未找到 runs/tts_benchmark.json，请先运行客观评测")
        raw_reports: list[dict[str, Any]] = json.loads(BENCH_JSON.read_text(encoding="utf-8"))

        candidates: list[dict[str, Any]] = []
        prompt_scenes = {
            "sample_01_greeting.wav": "01 自我介绍",
            "sample_02_deduction.wav": "02 推理顿悟",
            "sample_03_tsukkomi.wav": "03 傲娇吐槽",
            "sample_04_drpepper.wav": "04 博士胡椒面",
            "sample_05_creed.wav": "05 侦探信条",
            "sample_06_long_logic.wav": "06 神的记事本长句",
            "sample_07_scold.wav": "07 毒舌训斥",
            "sample_08_whisper_calm.wav": "08 沉静觉悟",
        }
        prompts_meta: list[dict[str, str]] = []
        seen_files: set[str] = set()

        for rank, r in enumerate(raw_reports, 1):
            sdir = Path(r["sample_dir"])
            family, arch = _classify_candidate(r["candidate"])
            items_out: list[dict[str, Any]] = []
            for it in r.get("items", []):
                fname = it["file"]
                if fname not in seen_files and len(seen_files) < 8:
                    seen_files.add(fname)
                    prompts_meta.append({
                        "file": fname,
                        "scene": prompt_scenes.get(fname, fname),
                        "text": it["target_text"],
                    })
                rel = _to_runs_rel(sdir / fname)
                items_out.append({
                    "file": fname,
                    "target_text": it["target_text"],
                    "whisper_asr": it.get("whisper_asr", ""),
                    "speaker_sim": it.get("speaker_sim", 0.0),
                    "cer": it.get("cer", 0.0),
                    "kana_cer": it.get("kana_cer", it.get("cer", 0.0)),
                    "duration_sec": it.get("duration_sec", 0.0),
                    "peak_dbfs": it.get("peak_dbfs", 0.0),
                    "hf_ratio_db": it.get("hf_ratio_db", -90.0),
                    "clipping": bool(it.get("clipping", False)),
                    "bo3_source": it.get("bo3_source"),
                    "audio_url": _audio_url(rel) if rel else None,
                })
            candidates.append({
                "rank": rank,
                "candidate": r["candidate"],
                "family": family,
                "arch": arch,
                "count": r.get("count", len(items_out)),
                "sample_rate": r.get("sample_rate", 32000),
                "avg_speaker_sim": r.get("avg_speaker_sim", 0.0),
                "min_speaker_sim": r.get("min_speaker_sim", 0.0),
                "avg_cer": r.get("avg_cer", 0.0),
                "avg_kana_cer": r.get("avg_kana_cer", r.get("avg_cer", 0.0)),
                "avg_hf_ratio_db": r.get("avg_hf_ratio_db", -90.0),
                "zero_cer_count": r.get("zero_cer_count", 0),
                "zero_kana_cer_count": r.get("zero_kana_cer_count", 0),
                "clipping_count": r.get("clipping_count", 0),
                "items": items_out,
            })

        prompts_meta.sort(key=lambda x: x["file"])

        golden_refs: list[dict[str, Any]] = []
        if REFS_JSON.is_file():
            ref_rows = json.loads(REFS_JSON.read_text(encoding="utf-8"))
            ref_labels = {
                "command_calm": "冷静指令",
                "reasoning_deploy": "推理部署",
                "casual_request": "日常慵懒",
                "firm_creed": "坚定信念",
                "scold_tsukkomi": "毒舌傲娇",
                "deep_monologue": "深夜独白",
            }
            for row in ref_rows:
                rel = _to_runs_rel(REFS_JSON.parent / row["ref_file"])
                if not rel:
                    continue
                golden_refs.append({
                    "ref_file": row["ref_file"],
                    "style_hint": row.get("style_hint", ""),
                    "style_label": ref_labels.get(row.get("style_hint", ""), row.get("style_hint", "")),
                    "text": row.get("text", ""),
                    "duration": row.get("duration", 0.0),
                    "score": row.get("score", 0.0),
                    "snr_db": row.get("snr_db", 0.0),
                    "audio_url": _audio_url(rel),
                })

        tts_st = tts_engine.status()
        return {
            "prompts": prompts_meta,
            "candidates": candidates,
            "golden_refs": golden_refs,
            "tts_status": {
                "ready": tts_st["ready"],
                "gsv_ready": tts_st.get("gsv_ready", False),
                "worker_alive": tts_st["worker_alive"],
                "active_engine": tts_st.get("active_engine"),
                "worker_gpu": tts_st.get("worker_gpu"),
                "models": tts_st["models"],
            },
        }

    @app.get("/api/audio")
    def get_audio(rel: str = Query(..., min_length=1)):
        target = (RUNS_DIR / rel).resolve()
        if not target.is_relative_to(RUNS_DIR) or not target.is_file() or target.suffix.lower() != ".wav":
            raise HTTPException(404, "音频文件不存在")
        return FileResponse(target, media_type="audio/wav", filename=target.name)

    @app.post("/api/gpt-direct")
    def gpt_direct_line(body: GptDirectReq):
        director = AstralRagDirector()
        if not director.is_ready:
            raise HTTPException(503, "V6.0 RAG 参考库尚未构建")
        try:
            sel = director.direct_with_cloud_gpt(body.text, style=body.style)
        except Exception as exc:
            raise HTTPException(502, f"云端 GPT 气口导演调用失败: {exc}") from exc
        if sel is None:
            raise HTTPException(404, "未匹配到可用参考音")
        return {
            "directed_text": sel.directed_text,
            "selected_ref": sel.to_meta(),
        }

    @app.post("/api/synthesize")
    def synthesize_live(body: SynthReq):
        models = tts_engine.discover_models()
        picked = next((m for m in models if m["id"] == body.model_id), models[0] if models else None)
        style = body.style
        if not style and picked:
            style = picked["styles"][0]
        try:
            res = tts_engine.synthesize({
                "text": body.text,
                "model_id": body.model_id,
                "style": style or "Astral_RAG_Local",
                "speed": body.speed,
                "best_of": body.best_of,
                "explicit_ref_wav": body.explicit_ref_wav,
            })
        except TtsError as exc:
            raise HTTPException(422, str(exc)) from exc

        wav_path = Path(res.pop("wav_path"))
        rel = _to_runs_rel(wav_path)
        res["audio_url"] = _audio_url(rel) if rel else None
        res["style"] = style or "Astral_RAG_Local"
        return res

    @app.post("/api/unload")
    def unload_vram():
        tts_engine.unload()
        st = tts_engine.status()
        return {"ok": True, "worker_alive": st["worker_alive"], "active_engine": st.get("active_engine")}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="启动紫苑寺有子 TTS 全版本试听擂台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8778)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"[arena] 试听网页端就绪: {url}", flush=True)
    if args.open_browser:
        webbrowser.open(url)
    uvicorn.run(create_arena_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
