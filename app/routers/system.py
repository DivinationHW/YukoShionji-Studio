from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .. import __version__
from ..config import MEDIA_EXTENSIONS
from ..core.errors import NotFoundError, ValidationError
from ..media.ffmpeg import find_binary
from ..store.common import to_json
from .episodes import VadParams

router = APIRouter(prefix="/api/v1", tags=["system"])


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PickPathRequest(StrictModel):
    mode: Literal["folder", "file"] = "folder"
    title: str = ""
    file_kind: Literal["any", "media", "audio", "subtitle"] = "any"
    initial_dir: str | None = None


class OpenFolderRequest(StrictModel):
    path: str = Field(min_length=1)


class SettingsPatchRequest(StrictModel):
    theme: Literal["light", "dark", "system"] | None = None
    device_mode: Literal["auto", "cuda", "cpu"] | None = None
    speaker_batch_size: Literal[1, 4, 8, 16] | None = None
    transcribe_min_score: float | None = Field(default=None, ge=0.0, le=0.95, allow_inf_nan=False)
    proxy_height: Literal[540, 720] | None = None
    ost_library_dir: str | None = None
    vad: VadParams | None = None


class ResetWorkspaceRequest(StrictModel):
    confirm_text: str


class RetryJobRequest(StrictModel):
    cpu: bool = False


class RetryFailedJobsRequest(StrictModel):
    kind: str | None = None
    cpu: bool = False


def _pick_local_path(mode: str, title: str = "", file_kind: str = "any", initial_dir: str | None = None) -> str | None:
    init_dir = ""
    if initial_dir:
        cand = Path(initial_dir).expanduser()
        init_dir = str(cand.parent if cand.is_file() else cand) if cand.exists() else ""

    filetype_map = {
        "subtitle": [("字幕文件", "*.ass *.srt *.vtt"), ("全部文件", "*.*")],
        "audio": [("音频文件", "*.wav *.flac *.mp3 *.m4a *.ogg *.opus"), ("全部文件", "*.*")],
        "media": [("媒体文件", "*.mkv *.mp4 *.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus *.webm *.mov *.avi"), ("全部文件", "*.*")],
        "any": [("全部文件", "*.*")],
    }
    helper = (
        "import json, sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "p = json.loads(sys.argv[1])\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "root.update()\n"
        "kw = {'title': p.get('title') or ('选择文件夹' if p['mode'] == 'folder' else '选择文件')}\n"
        "if p.get('initial_dir'):\n"
        "    kw['initialdir'] = p['initial_dir']\n"
        "if p['mode'] == 'folder':\n"
        "    res = filedialog.askdirectory(**kw)\n"
        "else:\n"
        "    kw['filetypes'] = [tuple(x) for x in p['filetypes']]\n"
        "    res = filedialog.askopenfilename(**kw)\n"
        "root.destroy()\n"
        "print(json.dumps({'path': res or None}, ensure_ascii=False))\n"
    )
    payload = json.dumps(
        {"mode": mode, "title": title, "initial_dir": init_dir, "filetypes": filetype_map.get(file_kind, filetype_map["any"])},
        ensure_ascii=False,
    )
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.run([sys.executable, "-c", helper, payload], capture_output=True, text=True, encoding="utf-8", timeout=300, creationflags=flags)
    if proc.returncode != 0:
        raise RuntimeError(f"无法打开本机路径选择器：{(proc.stderr or proc.stdout or '').strip()}")
    data = json.loads((proc.stdout or "{}").strip() or "{}")
    picked = data.get("path")
    return str(Path(picked).resolve()) if picked else None


def _open_local_folder(raw_path: str) -> Path:
    target = Path(raw_path).expanduser().resolve()
    if not target.exists():
        raise NotFoundError(f"路径不存在：{raw_path}")
    folder = target.parent if target.is_file() else target
    if os.name == "nt":
        os.startfile(str(folder))
    else:
        subprocess.Popen(["xdg-open", str(folder)])
    return folder


def _build_diagnostics(app) -> dict:
    cfg = app.state.settings
    return {
        "python": sys.version.split()[0],
        "ffmpeg": find_binary("ffmpeg"),
        "ffprobe": find_binary("ffprobe"),
        "disk_free_gib": round(shutil.disk_usage(cfg.workspace).free / (1024**3), 2),
        "purifier": app.state.purifier.diagnostics(),
        "tts": app.state.tts.status(),
        **app.state.models.diagnostics(),
    }


@router.get("/health")
def health(request: Request):
    store = request.app.state.store
    runner = request.app.state.runner
    with store.db.read() as con:
        ep_total = con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        counts = {
            "episodes": ep_total,
            "sources": ep_total,
            "clips": con.execute("SELECT COUNT(*) FROM clips WHERE archived=0").fetchone()[0],
            "kept": con.execute("SELECT COUNT(*) FROM clips WHERE archived=0 AND audio_status='keep'").fetchone()[0],
            "kept_duration": round(
                float(
                    con.execute(
                        "SELECT COALESCE(SUM(c.sample_count * 1.0 / ep.audio_sr), 0.0) "
                        "FROM clips c JOIN episodes ep ON ep.id=c.episode_id "
                        "WHERE c.archived=0 AND c.audio_status='keep'"
                    ).fetchone()[0]
                ),
                2,
            ),
            "confirmed_texts": con.execute(
                "SELECT COUNT(*) FROM clips c JOIN clip_texts t ON t.id=c.active_text_id "
                "WHERE c.archived=0 AND c.audio_status='keep' AND t.status='human_confirmed'"
            ).fetchone()[0],
            "references": con.execute("SELECT COUNT(*) FROM references_library WHERE enabled=1").fetchone()[0],
            "ost_regions": con.execute("SELECT COUNT(*) FROM ost_regions").fetchone()[0],
        }
    return {
        "status": "ok",
        "app": "yukoshionji",
        "version": __version__,
        "counts": counts,
        "jobs": store.jobs.summary(),
        "reference_revision": store.reference_revision(),
        "reset_counter": runner.reset_counter,
    }


@router.post("/system/reset")
def reset_workspace(request: Request, body: ResetWorkspaceRequest):
    if body.confirm_text.strip() != "确认清空":
        raise ValidationError("请输入“确认清空”以执行重置")
    return request.app.state.runner.reset_workspace()


@router.post("/system/stop")
async def stop_service(request: Request):
    app = request.app
    shutdown_cb = getattr(app.state, "request_shutdown", None)
    if shutdown_cb is None:
        raise HTTPException(409, "当前服务由外部进程托管，请在终端窗口停止")
    app.state.runner._shutdown.set()
    asyncio.get_running_loop().call_later(0.2, shutdown_cb)
    return {"message": "服务正在安全退出，未完成任务将在下次启动时自动恢复"}


@router.post("/system/pick-path")
async def pick_local_path(body: PickPathRequest):
    picked = await asyncio.to_thread(_pick_local_path, body.mode, body.title, body.file_kind, body.initial_dir)
    return {"cancelled": picked is None, "path": picked}


@router.post("/system/open-folder")
def open_local_folder(body: OpenFolderRequest):
    opened = _open_local_folder(body.path)
    return {"ok": True, "path": str(opened)}


@router.post("/system/release-vram")
def release_all_vram(request: Request):
    app = request.app
    app.state.purifier.unload()
    app.state.tts.unload()
    app.state.models.unload_whisper()
    app.state.models.unload_speaker()
    return {"ok": True, "diagnostics": _build_diagnostics(app)}


@router.post("/system/cleanup-v3-cache")
def cleanup_v3_legacy_cache(request: Request):
    """安全清理已迁移淘汰的 V3 碎片缓存，绝不动 episodes/backups/exports。"""
    cfg = request.app.state.settings
    has_v4_episodes = cfg.episodes_dir.is_dir() and any(cfg.episodes_dir.glob("*/raw.wav"))
    targets = [
        cfg.cache / "audio",
        cfg.cache / "peaks",
        cfg.cache / "video",
        cfg.cache / "context",
        cfg.cache / "analysis",
        cfg.workspace / "webview2",
    ]
    if has_v4_episodes:
        targets.extend([cfg.cache / "masters", cfg.cache / "vocals", cfg.cache / "purified"])

    freed_bytes = 0
    removed_dirs: list[str] = []
    for t in targets:
        if t.exists():
            for root_p, _, files in os.walk(t):
                for fn in files:
                    try:
                        freed_bytes += (Path(root_p) / fn).stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(t, ignore_errors=True)
            removed_dirs.append(t.name)
    return {"ok": True, "freed_mb": round(freed_bytes / (1024 * 1024), 2), "removed": removed_dirs}


@router.get("/settings")
def get_settings(request: Request):
    store = request.app.state.store
    cfg = request.app.state.settings
    data = store.get_public_settings()
    src_files = (
        sum(1 for p in cfg.sources_dir.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)
        if cfg.sources_dir.is_dir()
        else 0
    )
    ref_files = (
        sum(1 for p in cfg.references_dir.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)
        if cfg.references_dir.is_dir()
        else 0
    )
    data["source_root"] = str(cfg.root)
    data["default_sources_dir"] = str(cfg.sources_dir)
    data["default_sources_count"] = src_files
    data["default_references_dir"] = str(cfg.references_dir)
    data["default_references_count"] = ref_files
    data["workspace_directory"] = str(cfg.workspace)
    data["episodes_directory"] = str(cfg.episodes_dir)
    data["exports_directory"] = str(cfg.exports)
    return data


@router.patch("/settings")
def save_settings(request: Request, body: SettingsPatchRequest):
    store = request.app.state.store
    runner = request.app.state.runner
    prev_min = float(store.get_setting("transcribe_min_score", 0.0) or 0.0)
    patch_data = body.model_dump(exclude_unset=True, exclude_none=True)
    store.update_settings(patch_data)
    if "transcribe_min_score" in patch_data and float(patch_data["transcribe_min_score"]) < prev_min:
        runner.schedule_missing_transcriptions()
    return get_settings(request)


@router.get("/settings/diagnostics")
def get_diagnostics(request: Request):
    return _build_diagnostics(request.app)


@router.get("/jobs")
def get_jobs(request: Request, status: str | None = None, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    items, total = request.app.state.store.jobs.list_jobs(status=status, limit=limit, offset=offset)
    return {"items": items, "total": total, "offset": offset}


@router.get("/jobs/summary")
def get_jobs_summary(request: Request):
    return request.app.state.store.jobs.summary()


@router.get("/jobs/events")
async def job_events(request: Request):
    store = request.app.state.store
    runner = request.app.state.runner

    async def stream():
        prev_payload = None
        while not runner._shutdown.is_set() and not await request.is_disconnected():
            summary = await asyncio.to_thread(store.jobs.summary)
            payload = to_json({"summary": summary, "reset_counter": runner.reset_counter})
            if payload != prev_payload:
                yield f"event: status\ndata: {payload}\n\n"
                prev_payload = payload
            else:
                yield ": keepalive\n\n"
            await asyncio.sleep(1.2)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})


@router.post("/jobs/retry-failed")
def retry_all_failed_jobs(request: Request, body: RetryFailedJobsRequest):
    return request.app.state.runner.retry_failed_jobs(kind=body.kind, force_cpu=body.cpu)


@router.get("/jobs/{job_id}")
def get_single_job(request: Request, job_id: str):
    job = request.app.state.store.jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return job


@router.post("/jobs/{job_id}/cancel")
def cancel_single_job(request: Request, job_id: str):
    job = request.app.state.runner.cancel_job(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return job


@router.post("/jobs/{job_id}/retry")
def retry_single_job(request: Request, job_id: str, body: RetryJobRequest):
    return request.app.state.runner.retry_job(job_id, force_cpu=body.cpu)
