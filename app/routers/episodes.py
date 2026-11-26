from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from ..config import VAD_DEFAULTS
from ..core.errors import ValidationError
from ..dsp.ost_canceller import scan_ost_library
from ..media.edl_stream import read_window_wav_bytes
from ..media.episode_assets import (
    ensure_peaks_pyramid,
    episode_asset_paths,
    episode_assets_status,
    read_peaks_window,
    resolve_layer_path,
)
from ..services.subtitles import match_subtitles, parse_subtitles
from ..store.common import new_id

router = APIRouter(prefix="/api/v1", tags=["episodes"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathRequest(StrictModel):
    path: str = Field(min_length=1)


class TrackRequest(StrictModel):
    track_index: int = Field(ge=0)


class VadParams(StrictModel):
    threshold: float = Field(default=VAD_DEFAULTS["threshold"], gt=0.0, lt=1.0)
    min_speech_ms: int = Field(default=VAD_DEFAULTS["min_speech_ms"], ge=50, le=5000)
    min_silence_ms: int = Field(default=VAD_DEFAULTS["min_silence_ms"], ge=50, le=5000)
    pad_ms: int = Field(default=VAD_DEFAULTS["pad_ms"], ge=0, le=2000)
    max_speech_seconds: float = Field(default=VAD_DEFAULTS["max_speech_seconds"], ge=1.0, le=60.0)
    merge_gap_ms: int = Field(default=VAD_DEFAULTS["merge_gap_ms"], ge=0, le=5000)
    use_vocal_separation: bool = Field(default=VAD_DEFAULTS["use_vocal_separation"])


class AnalysisRequest(StrictModel):
    track_index: int = Field(ge=0)
    parameters: VadParams = Field(default_factory=VadParams)


class BatchAnalysisRequest(StrictModel):
    episode_ids: list[str] | None = None
    track_overrides: dict[str, int] = Field(default_factory=dict)
    parameters: VadParams = Field(default_factory=VadParams)


class BuildOstRequest(StrictModel):
    ost_dir: str | None = None
    auto_switch_pending: bool = True


class BatchBuildOstRequest(StrictModel):
    episode_ids: list[str] | None = None
    ost_dir: str | None = None
    auto_switch_pending: bool = True


class ManualClipRequest(StrictModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    layer: Literal["raw", "vocal", "ost_clean"] = "vocal"


class SubtitleImportRequest(StrictModel):
    path: str = Field(min_length=1)
    offset: float = 0.0
    encoding: Literal["utf-8-sig", "cp932"] = "utf-8-sig"


@router.get("/episodes")
def list_episodes(request: Request):
    store = request.app.state.store
    cfg = request.app.state.settings
    rows = store.episodes.list_episodes()
    for ep in rows:
        ep["assets"] = episode_assets_status(cfg.episodes_dir, ep["fingerprint"])
    return rows


@router.post("/episodes/import", status_code=202)
def import_episodes(request: Request, body: PathRequest):
    runner = request.app.state.runner
    return runner.enqueue("import", new_id(), {"path": body.path}, priority=20)


@router.put("/episodes/{episode_id}/track")
def confirm_episode_track(request: Request, episode_id: str, body: TrackRequest):
    return request.app.state.store.episodes.confirm_track(episode_id, body.track_index)


@router.post("/episodes/{episode_id}/prepare", status_code=202)
def prepare_episode_assets(request: Request, episode_id: str):
    store = request.app.state.store
    runner = request.app.state.runner
    store.episodes.get_episode(episode_id)
    return runner.enqueue("prepare_episode", episode_id, queue="cpu", priority=25, dedupe_key=f"prepare:{episode_id}")


@router.post("/episodes/{episode_id}/build-vocal", status_code=202)
def build_episode_vocal(request: Request, episode_id: str):
    store = request.app.state.store
    runner = request.app.state.runner
    store.episodes.get_episode(episode_id)
    return runner.enqueue("build_vocal_layer", episode_id, queue="gpu", priority=35, dedupe_key=f"vocal:{episode_id}")


@router.post("/episodes/{episode_id}/build-ost", status_code=202)
def build_episode_ost(request: Request, episode_id: str, body: BuildOstRequest = BuildOstRequest()):
    store = request.app.state.store
    runner = request.app.state.runner
    store.episodes.get_episode(episode_id)
    return runner.enqueue(
        "build_ost_layer",
        episode_id,
        payload=body.model_dump(),
        queue="gpu",
        priority=32,
        dedupe_key=f"ost:{episode_id}",
    )


@router.post("/episodes/batch-build-ost", status_code=202)
def batch_build_ost(request: Request, body: BatchBuildOstRequest = BatchBuildOstRequest()):
    store = request.app.state.store
    runner = request.app.state.runner
    cfg = request.app.state.settings
    all_eps = store.episodes.list_episodes()
    wanted = set(body.episode_ids) if body.episode_ids is not None else None
    specs = []
    for ep in all_eps:
        eid = ep["id"]
        if wanted is not None and eid not in wanted:
            continue
        status = episode_assets_status(cfg.episodes_dir, ep["fingerprint"])
        if wanted is None and status["has_ost_clean"]:
            continue
        specs.append({
            "kind": "build_ost_layer",
            "resource_id": eid,
            "payload": {"ost_dir": body.ost_dir, "auto_switch_pending": body.auto_switch_pending},
            "queue": "gpu",
            "priority": 38,
            "dedupe_key": f"ost:{eid}",
        })
    jobs = runner.enqueue_many(specs) if specs else []
    return {"enqueued": len(jobs), "jobs": jobs}


@router.post("/episodes/{episode_id}/analysis", status_code=202)
def analyze_episode(request: Request, episode_id: str, body: AnalysisRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    ep = store.episodes.get_episode(episode_id)
    if not ep["track_confirmed"] or ep["audio_track"] != body.track_index:
        raise ValidationError("请先确认要分析的日语音轨")
    return runner.enqueue(
        "detect",
        episode_id,
        {"track_index": body.track_index, "parameters": body.parameters.model_dump()},
        queue="gpu",
        priority=30,
        dedupe_key=f"detect:{episode_id}:{body.track_index}",
    )


@router.post("/episodes/batch-detect", status_code=202)
def batch_analyze_episodes(request: Request, body: BatchAnalysisRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    with store.db.read() as con:
        active_detect_ids = {
            r[0] for r in con.execute("SELECT resource_id FROM jobs WHERE kind='detect' AND status IN ('queued', 'running')")
        }
    all_eps = store.episodes.list_episodes()
    wanted = set(body.episode_ids) if body.episode_ids is not None else None
    params_dict = body.parameters.model_dump()
    specs = []
    for ep in all_eps:
        eid = ep["id"]
        if wanted is not None:
            if eid not in wanted:
                continue
        elif ep["clip_count"] > 0 or eid in active_detect_ids:
            continue
        if not ep["available"] or not ep["tracks"]:
            continue
        track_idx = int(body.track_overrides.get(eid, ep["audio_track"]))
        store.episodes.confirm_track(eid, track_idx)
        specs.append({
            "kind": "detect",
            "resource_id": eid,
            "payload": {"track_index": track_idx, "parameters": params_dict},
            "queue": "gpu",
            "priority": 30,
            "dedupe_key": f"detect:{eid}:{track_idx}",
        })
    jobs = runner.enqueue_many(specs) if specs else []
    return {"enqueued": len(jobs), "jobs": jobs}


@router.get("/episodes/{episode_id}/pcm")
def serve_episode_pcm(
    request: Request,
    episode_id: str,
    layer: Literal["raw", "vocal", "ost_clean"] = Query("vocal"),
    start: float = Query(0.0, ge=0.0),
    end: float = Query(..., gt=0.0),
):
    """零落盘实时返回整集指定图层的窗口 WAV 字节流（耗时 < 10 ms）。"""
    store = request.app.state.store
    cfg = request.app.state.settings
    ep = store.episodes.get_episode(episode_id)
    master_wav = resolve_layer_path(cfg.episodes_dir, ep["fingerprint"], layer)
    if not master_wav.is_file():
        raise HTTPException(404, f"该集 {layer} 底盘母版尚未生成")
    wav_bytes = read_window_wav_bytes(master_wav, start, end)
    return Response(content=wav_bytes, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.get("/episodes/{episode_id}/peaks")
def serve_episode_peaks(
    request: Request,
    episode_id: str,
    layer: Literal["raw", "vocal", "ost_clean"] = Query("vocal"),
    start: float = Query(0.0, ge=0.0),
    end: float = Query(..., gt=0.0),
    bins: int = Query(1200, ge=32, le=4096),
):
    """O(1) 字节 seek 返回整集二进制波形金字塔视口包络（耗时 < 3 ms）。"""
    store = request.app.state.store
    cfg = request.app.state.settings
    ep = store.episodes.get_episode(episode_id)
    paths = episode_asset_paths(cfg.episodes_dir, ep["fingerprint"])
    wav_path = paths[layer]
    bin_path = paths[f"peaks_{layer}"]
    if not bin_path.is_file():
        if not wav_path.is_file():
            raise HTTPException(404, f"该集 {layer} 底盘尚未生成")
        ensure_peaks_pyramid(wav_path, bin_path)
    return read_peaks_window(bin_path, start, end, bins=bins)


@router.get("/episodes/{episode_id}/proxy.mp4")
def serve_episode_proxy_video(request: Request, episode_id: str):
    """整集轻量 540p 短 GOP 无音轨代理视频（原生支持 HTTP Range 206 瞬时跳播）。"""
    store = request.app.state.store
    cfg = request.app.state.settings
    ep = store.episodes.get_episode(episode_id)
    paths = episode_asset_paths(cfg.episodes_dir, ep["fingerprint"])
    proxy_mp4 = paths["proxy"]
    if not proxy_mp4.is_file():
        raise HTTPException(404, "整集轻量代理视频尚未生成")
    return FileResponse(
        proxy_mp4,
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@router.get("/episodes/{episode_id}/ost-regions")
def list_episode_ost_regions(request: Request, episode_id: str):
    return {"items": request.app.state.store.episodes.list_ost_regions(episode_id)}


@router.get("/ost/library")
def get_ost_library(request: Request, path: str | None = Query(None)):
    store = request.app.state.store
    cfg = request.app.state.settings
    target = Path(path or store.get_setting("ost_library_dir") or (cfg.root / "runs" / "ost_reference")).expanduser().resolve()
    return scan_ost_library(target)


@router.post("/episodes/{episode_id}/clips", status_code=201)
def create_manual_clip(request: Request, episode_id: str, body: ManualClipRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    ep = store.episodes.get_episode(episode_id)
    if not (0.0 <= body.start_sec < body.end_sec) or (body.end_sec - body.start_sec) > 60.0:
        raise ValidationError("手动补选范围须大于 0 且不超过 60 秒")
    rate = int(ep["audio_sr"] or 48000)
    spans = [[round(body.start_sec * rate), round(body.end_sec * rate)]]
    created = store.clips.create_clips_batch(episode_id, [{"spans": spans, "layer": body.layer}], operation="manual")
    runner.schedule_clips([created[0]["clip_id"]])
    return store.clips.get_clip(created[0]["clip_id"])


@router.post("/episodes/{episode_id}/subtitles")
def import_subtitles(request: Request, episode_id: str, body: SubtitleImportRequest):
    store = request.app.state.store
    ep = store.episodes.get_episode(episode_id)
    parsed = parse_subtitles(body.path, offset=body.offset, encoding=body.encoding)
    sr = int(ep["audio_sr"] or 48000)
    with store.db.read() as con:
        c_rows = con.execute(
            "SELECT id, spans_json FROM clips WHERE episode_id=? AND archived=0",
            (episode_id,),
        ).fetchall()
    import json

    matched_count = 0
    for r in c_rows:
        hits = match_subtitles(parsed["entries"], json.loads(r["spans_json"]), sample_rate=sr)
        if hits:
            text = "\n".join(h["text"] for h in hits)
            store.clips.add_subtitle_text(r["id"], text, hits, [])
            matched_count += 1
    return {
        "matched_clips": matched_count,
        "accepted_cues": len(parsed["entries"]),
        "excluded": parsed["excluded"],
    }
