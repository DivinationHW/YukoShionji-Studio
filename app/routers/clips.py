from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ..store.common import excise_span_range

router = APIRouter(prefix="/api/v1", tags=["clips"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetSpansRequest(StrictModel):
    spans: list[list[int]] = Field(min_length=1)
    operation: str = "edit"
    reanalyze: bool = True


class ExciseRangeRequest(StrictModel):
    start_sample: int = Field(ge=0)
    end_sample: int = Field(gt=0)
    reanalyze: bool = True


class SwitchLayerRequest(StrictModel):
    layer: Literal["raw", "vocal", "ost_clean", "override"]
    reanalyze: bool = False


class SplitClipRequest(StrictModel):
    at_sample: int = Field(gt=0)


class MergeClipsRequest(StrictModel):
    clip_ids: list[str] = Field(min_length=2)
    bridge_gap: bool = False


class ReviewClipRequest(StrictModel):
    status: Literal["pending", "keep", "reject", "hold"]
    overlap: bool = False
    note: str = ""


class BatchReviewRequest(StrictModel):
    clip_ids: list[str] = Field(min_length=1)
    status: Literal["pending", "keep", "reject", "hold"]


class BatchReviewByScoreRequest(StrictModel):
    max_score: float = Field(ge=-1.0, le=1.0)
    status: Literal["reject", "hold", "pending"] = "reject"
    only_status: Literal["pending", "hold"] = "pending"
    episode_id: str | None = None
    dry_run: bool = False


class ConfirmKeepRequest(StrictModel):
    content: str = Field(min_length=1)
    status: Literal["keep", "hold"] = "keep"


class SaveTextRequest(StrictModel):
    content: str
    status: Literal["human_edited", "human_confirmed"] = "human_edited"


class SelectTextRequest(StrictModel):
    text_id: str


@router.get("/clips")
def list_clips(
    request: Request,
    episode_id: str | None = None,
    status: str | None = None,
    q: str | None = None,
    sort: str = "similarity",
    min_score: float | None = Query(None, ge=-1.0, le=1.0),
    min_duration: float | None = Query(None, ge=0.0),
    max_duration: float | None = Query(None, ge=0.0),
    only_warnings: bool = False,
    purity: Literal["clean", "bgm", "purified"] | None = None,
    ost_only: bool = False,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    store = request.app.state.store
    items, total = store.clips.list_clips(
        episode_id=episode_id,
        status=status,
        query=q,
        sort=sort,
        limit=limit,
        offset=offset,
        min_score=min_score,
        min_duration=min_duration,
        max_duration=max_duration,
        only_warnings=only_warnings,
        purity=purity,
        ost_only=ost_only,
    )
    return {"items": items, "total": total, "offset": offset}


@router.get("/clips/{clip_id}")
def get_clip(request: Request, clip_id: str):
    return request.app.state.store.clips.get_clip(clip_id)


@router.get("/clips/{clip_id}/neighbors")
def get_clip_neighbors(request: Request, clip_id: str, window_sec: float = Query(12.0, gt=0.0, le=60.0)):
    return {"items": request.app.state.store.clips.get_clip_neighbors(clip_id, window_sec=window_sec)}


@router.get("/clips/{clip_id}/override-pcm")
def serve_clip_override_pcm(request: Request, clip_id: str):
    clip = request.app.state.store.clips.get_clip(clip_id)
    ov = clip.get("override_path")
    if not ov or not Path(ov).is_file():
        raise HTTPException(404, "当前片段没有单句特调音频补丁")
    return FileResponse(ov, media_type="audio/wav", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@router.patch("/clips/{clip_id}/spans")
def patch_clip_spans(request: Request, clip_id: str, body: SetSpansRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    updated = store.clips.set_clip_spans(clip_id, body.spans, operation=body.operation)
    if body.reanalyze:
        runner.schedule_clips([clip_id], skip_transcribe=bool(updated.get("text")))
    return updated


@router.post("/clips/{clip_id}/excise")
def excise_clip_range(request: Request, clip_id: str, body: ExciseRangeRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    cur = store.clips.get_clip(clip_id)
    new_spans = excise_span_range(cur["spans"], body.start_sample, body.end_sample)
    updated = store.clips.set_clip_spans(clip_id, new_spans, operation="excise")
    if body.reanalyze:
        runner.schedule_clips([clip_id], skip_transcribe=bool(updated.get("text")))
    return updated


@router.patch("/clips/{clip_id}/layer")
def switch_clip_layer(request: Request, clip_id: str, body: SwitchLayerRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    updated = store.clips.set_clip_layer(clip_id, body.layer)
    if body.reanalyze:
        runner.schedule_clips([clip_id], skip_transcribe=True)
    return updated


@router.post("/clips/{clip_id}/undo")
def undo_clip(request: Request, clip_id: str):
    return request.app.state.store.clips.undo_or_redo(clip_id, redo=False)


@router.post("/clips/{clip_id}/redo")
def redo_clip(request: Request, clip_id: str):
    return request.app.state.store.clips.undo_or_redo(clip_id, redo=True)


@router.post("/clips/{clip_id}/split")
def split_clip(request: Request, clip_id: str, body: SplitClipRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    parts = store.clips.split_clip(clip_id, body.at_sample)
    runner.schedule_clips([c["id"] for c in parts])
    return {"clips": parts}


@router.post("/clips/merge")
def merge_clips(request: Request, body: MergeClipsRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    merged = store.clips.merge_clips(body.clip_ids, bridge_gap=body.bridge_gap)
    runner.schedule_clips([merged["id"]], skip_transcribe=bool(merged.get("text")))
    return {"clip": merged}


@router.put("/clips/{clip_id}/review")
def review_clip(request: Request, clip_id: str, body: ReviewClipRequest):
    return request.app.state.store.clips.set_review(clip_id, body.status, body.overlap, body.note)


@router.post("/clips/batch-review")
def batch_review(request: Request, body: BatchReviewRequest):
    updated = request.app.state.store.clips.batch_set_review(body.clip_ids, body.status)
    return {"updated": updated, "status": body.status}


@router.post("/clips/batch-review-by-score")
def batch_review_by_score(request: Request, body: BatchReviewByScoreRequest):
    return request.app.state.store.clips.batch_review_by_score(
        max_score=body.max_score,
        target_status=body.status,
        episode_id=body.episode_id,
        only_status=body.only_status,
        dry_run=body.dry_run,
    )


@router.post("/clips/{clip_id}/confirm-keep")
def confirm_keep(request: Request, clip_id: str, body: ConfirmKeepRequest):
    return request.app.state.store.clips.confirm_text_and_review(clip_id, body.content, body.status)


@router.put("/clips/{clip_id}/text")
def save_text(request: Request, clip_id: str, body: SaveTextRequest):
    return request.app.state.store.clips.save_human_text(clip_id, body.content, body.status)


@router.put("/clips/{clip_id}/text-selection")
def select_text(request: Request, clip_id: str, body: SelectTextRequest):
    return request.app.state.store.clips.select_text(clip_id, body.text_id)


@router.post("/clips/{clip_id}/reanalyze", status_code=202)
def reanalyze_clip(request: Request, clip_id: str):
    store = request.app.state.store
    runner = request.app.state.runner
    store.clips.get_clip(clip_id)
    return {"jobs": runner.schedule_clips([clip_id], force=True)}
