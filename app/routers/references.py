from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ..store.common import new_id

router = APIRouter(prefix="/api/v1", tags=["references"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReferenceImportRequest(StrictModel):
    path: str = Field(min_length=1)
    replace: bool = False


class ReferenceToggleRequest(StrictModel):
    enabled: bool


@router.get("/references")
def get_references(request: Request):
    store = request.app.state.store
    return {"revision": store.reference_revision(), "items": store.references.list_references()}


@router.post("/references/import", status_code=202)
def import_references(request: Request, body: ReferenceImportRequest):
    return request.app.state.runner.enqueue(
        "import",
        new_id(),
        {"path": body.path, "reference": True, "replace": body.replace},
        priority=20,
    )


@router.patch("/references/{ref_id}")
def toggle_reference(request: Request, ref_id: str, body: ReferenceToggleRequest):
    store = request.app.state.store
    res = store.references.set_reference_enabled(ref_id, body.enabled)
    request.app.state.runner.schedule_missing_scores()
    return res


@router.delete("/references/{ref_id}")
def remove_reference(request: Request, ref_id: str):
    request.app.state.store.references.delete_reference(ref_id)
    request.app.state.runner.schedule_missing_scores()
    return {"deleted": True}


@router.get("/references/{ref_id}/audio")
def serve_reference_audio(request: Request, ref_id: str):
    ref = next((r for r in request.app.state.store.references.list_references() if r["id"] == ref_id), None)
    if not ref or not Path(ref["path"]).is_file():
        raise HTTPException(404, "参考音频文件不存在")
    return FileResponse(ref["path"], media_type="audio/wav")
