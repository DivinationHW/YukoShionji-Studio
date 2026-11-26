from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ..services.exporter import compute_corpus_analytics, create_export_record, list_export_records

router = APIRouter(prefix="/api/v1", tags=["exports"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DuplicateGroupRequest(StrictModel):
    clip_ids: list[str] = Field(min_length=2)


class ExportOptionsModel(StrictModel):
    sample_rate: Literal["original", 24000, 32000, 44100, 48000] = 48000
    channels: Literal["original", 1] = 1
    bit_depth: Literal[16, 24] = 16
    audio_only: bool = False
    include_purified: bool = True
    speaker_name: str = Field(default="shionji_yuko", min_length=1, max_length=64)


class ExportCreateRequest(StrictModel):
    options: ExportOptionsModel = Field(default_factory=ExportOptionsModel)


@router.post("/duplicates")
def mark_duplicates(request: Request, body: DuplicateGroupRequest):
    return request.app.state.store.clips.add_duplicate_group(body.clip_ids)


@router.get("/exports")
def get_exports(request: Request):
    return list_export_records(request.app.state.store)


@router.get("/exports/analytics")
def get_exports_analytics(request: Request):
    return compute_corpus_analytics(request.app.state.store)


@router.post("/exports", status_code=202)
def create_export(request: Request, body: ExportCreateRequest):
    rec = create_export_record(request.app.state.store, body.options.model_dump())
    job = request.app.state.runner.enqueue("export", rec["id"], priority=50)
    return {"export": rec, "job": job}


@router.get("/exports/{export_id}/files/{filename:path}")
def download_export_file(request: Request, export_id: str, filename: str):
    store = request.app.state.store
    with store.db.read() as con:
        row = con.execute("SELECT status, directory FROM exports WHERE id=?", (export_id,)).fetchone()
    if not row or row["status"] != "completed" or not row["directory"]:
        raise HTTPException(404, "导出尚未完成")
    root = Path(row["directory"]).resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise HTTPException(404, "导出文件不存在")
    return FileResponse(target, filename=target.name)
