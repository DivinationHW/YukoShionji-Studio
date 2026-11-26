from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(prefix="/api/v1", tags=["tts"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TtsSynthesizeRequest(StrictModel):
    text: str = Field(min_length=1, max_length=2000)
    model_id: str | None = None
    style: str = "Neutral"
    style_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    speed: float = Field(default=1.0, ge=0.6, le=1.6)
    sdp_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    noise: float = Field(default=0.6, ge=0.0, le=1.5)
    noise_w: float = Field(default=0.8, ge=0.0, le=1.5)
    pitch_scale: float = Field(default=1.0, ge=0.8, le=1.2)
    intonation_scale: float = Field(default=1.0, ge=0.5, le=1.5)
    assist_text: str = Field(default="", max_length=120)
    assist_text_weight: float = Field(default=0.7, ge=0.0, le=2.0)
    evaluate_similarity: bool = True
    best_of: int = Field(default=1, ge=1, le=3)
    explicit_ref_wav: str | None = Field(default=None, max_length=160)


@router.get("/tts/status")
def get_tts_status(request: Request):
    return request.app.state.tts.status()


@router.post("/tts/synthesize")
def post_tts_synthesize(request: Request, body: TtsSynthesizeRequest):
    tts_engine = request.app.state.tts
    store = request.app.state.store
    models = request.app.state.models

    res = tts_engine.synthesize(body.model_dump())
    wav_path = Path(res.pop("wav_path"))
    similarity: float | None = None
    if body.evaluate_similarity and wav_path.is_file():
        _, refs = store.references.active_references()
        if refs:
            try:
                sc, _, _ = models.run_score(wav_path, refs, device_mode="auto", batch_size=8)
                similarity = round(float(sc), 4)
            except Exception:
                similarity = None
    res["speaker_similarity"] = similarity
    res["assist_text"] = body.assist_text.strip()
    res["created_at"] = datetime.now().strftime("%H:%M:%S")
    tts_engine.record_history(res)
    return res


@router.delete("/tts/history/{item_id}")
def delete_tts_history_item(request: Request, item_id: str):
    request.app.state.tts.delete_history_item(item_id)
    return {"ok": True}


@router.delete("/tts/history")
def clear_tts_history(request: Request):
    request.app.state.tts.clear_history()
    return {"ok": True}


@router.post("/tts/unload")
def post_tts_unload(request: Request):
    tts_engine = request.app.state.tts
    tts_engine.unload()
    return tts_engine.status()


@router.get("/tts/outputs/{filename}")
def serve_tts_output(request: Request, filename: str):
    root = request.app.state.tts.outputs_dir.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root) or not target.is_file() or target.suffix.lower() != ".wav":
        raise HTTPException(404, "合成音频不存在")
    return FileResponse(target, media_type="audio/wav", filename=target.name)


@router.get("/tts/baseline-audio")
def serve_tts_baseline_audio(request: Request, rel: str = Query(..., min_length=1)):
    root = request.app.state.tts.runs_dir.resolve()
    target = (root / rel).resolve()
    if not target.is_relative_to(root) or not target.is_file() or target.suffix.lower() != ".wav":
        raise HTTPException(404, "基线试听样本不存在")
    return FileResponse(target, media_type="audio/wav", filename=target.name)
