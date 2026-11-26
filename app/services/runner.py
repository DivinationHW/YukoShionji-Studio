from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from ..config import MEDIA_EXTENSIONS, VAD_DEFAULTS, Settings
from ..dsp.ost_canceller import build_episode_ost_clean_layer
from ..engines.models import (
    ModelCancelled,
    ModelEngine,
    coalesce_speaker_segments,
    detect_speaker_drop,
    extract_atomic_segments,
    refine_segment_boundaries,
)
from ..engines.purifier import PurifierEngine
from ..media.edl_stream import load_edl_16k_mono, load_edl_pcm
from ..media.episode_assets import (
    ensure_analysis_track,
    ensure_peaks_pyramid,
    ensure_proxy_video,
    ensure_raw_master,
    ensure_vocal_master,
    episode_asset_paths,
)
from ..media.ffmpeg import MediaCancelled, probe, sha256_file
from ..media.purity import compute_purity_from_pcm, compute_span_sbr
from ..store import Store
from ..store.common import new_id, to_json, utc_now
from ..store.jobs import decode_job
from .exporter import execute_export


class TaskCancelled(RuntimeError):
    pass


class TaskRunner:
    """V4 精简任务调度器：仅调度粗粒度整集构建、零落盘 AI 评分/转写与最终导出。"""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        models: ModelEngine,
        purifier: PurifierEngine | None = None,
        enabled: bool = True,
    ):
        self.settings = settings
        self.store = store
        self.db = store.db
        self.models = models
        self.purifier = purifier or PurifierEngine(settings.root, settings.models)
        self.enabled = enabled

        self._wakeup = threading.Event()
        self._shutdown = threading.Event()
        self._lock = threading.Lock()
        self._paused = False
        self._active_events: dict[str, threading.Event] = {}
        self._threads: list[threading.Thread] = []
        self._score_streak = 0
        self._done_since_prune = 0
        self.reset_counter = 0

    def start(self) -> None:
        with self.db.write() as con:
            con.execute(
                "UPDATE jobs SET status='queued', progress=0, message='重启后恢复等待执行' WHERE status='running'"
            )
        if not self.enabled or self._threads:
            return
        self._shutdown.clear()
        for i in range(self.settings.cpu_workers):
            t = threading.Thread(target=self._worker_loop, args=("cpu",), name=f"yuko-cpu-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        gpu_t = threading.Thread(target=self._worker_loop, args=("gpu",), name="yuko-gpu-0", daemon=True)
        gpu_t.start()
        self._threads.append(gpu_t)

    def stop(self) -> None:
        self._shutdown.set()
        with self._lock:
            for ev in self._active_events.values():
                ev.set()
        self._wakeup.set()
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=5.0)
        self._threads.clear()
        self.purifier.close()

    def reset_workspace(self) -> dict[str, Any]:
        with self._lock:
            self._paused = True
            for ev in self._active_events.values():
                ev.set()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            with self._lock:
                if not self._active_events:
                    break
            time.sleep(0.05)

        try:
            self.purifier.close()
            self.models.clear_caches()
            self.store.clear_business_data()
            for sub in (self.settings.episodes_dir, self.settings.cache):
                if sub.is_dir():
                    shutil.rmtree(sub, ignore_errors=True)
                sub.mkdir(parents=True, exist_ok=True)
            self.reset_counter += 1
            return {"status": "ok", "reset_counter": self.reset_counter}
        finally:
            with self._lock:
                self._paused = False
            self._wakeup.set()

    # ---------- 任务入队与调度 ----------

    def enqueue(
        self,
        kind: str,
        resource_id: str,
        payload: dict[str, Any] | None = None,
        clip_id: str | None = None,
        queue: str = "cpu",
        priority: int = 100,
        dedupe_key: str | None = None,
    ) -> dict[str, Any]:
        return self.enqueue_many([{
            "kind": kind,
            "resource_id": resource_id,
            "payload": payload or {},
            "clip_id": clip_id,
            "queue": queue,
            "priority": priority,
            "dedupe_key": dedupe_key,
        }])[0]

    def enqueue_many(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        now_str = utc_now()
        with self.db.write() as con:
            for sp in specs:
                dedupe = sp.get("dedupe_key")
                prio = int(sp.get("priority", 100))
                if dedupe:
                    existing = con.execute(
                        "SELECT * FROM jobs WHERE dedupe_key=? AND status IN ('queued', 'running') LIMIT 1",
                        (dedupe,),
                    ).fetchone()
                    if existing:
                        if existing["status"] == "queued" and prio < existing["priority"]:
                            con.execute("UPDATE jobs SET priority=? WHERE id=?", (prio, existing["id"]))
                            existing = con.execute("SELECT * FROM jobs WHERE id=?", (existing["id"],)).fetchone()
                        decoded = decode_job(existing)
                        if decoded:
                            results.append(decoded)
                        continue

                jid = new_id()
                con.execute(
                    "INSERT INTO jobs(id, kind, resource_id, clip_id, queue, priority, dedupe_key, "
                    "payload_json, status, progress, message, created_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, '排队等待中', ?)",
                    (
                        jid,
                        sp["kind"],
                        sp["resource_id"],
                        sp.get("clip_id"),
                        sp.get("queue", "cpu"),
                        prio,
                        dedupe,
                        to_json(sp.get("payload") or {}),
                        now_str,
                    ),
                )
                decoded = decode_job(con.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())
                if decoded:
                    results.append(decoded)
        self._wakeup.set()
        return results

    def schedule_clips(
        self,
        clip_ids: list[str],
        force: bool = False,
        skip_transcribe: bool = False,
    ) -> list[dict[str, Any]]:
        """零落盘：直接安排内存级声纹评分与日语转写。"""
        rev = self.store.reference_revision()
        suffix = f":{utc_now()}" if force else ""
        specs: list[dict[str, Any]] = []
        for cid in clip_ids:
            specs.append({
                "kind": "score",
                "resource_id": cid,
                "clip_id": cid,
                "queue": "gpu",
                "priority": 60,
                "payload": {"reference_revision": rev},
                "dedupe_key": f"score:{cid}:{rev}{suffix}",
            })
            if not skip_transcribe:
                specs.append({
                    "kind": "transcribe",
                    "resource_id": cid,
                    "clip_id": cid,
                    "queue": "gpu",
                    "priority": 55 if force else 95,
                    "payload": {"force": True} if force else {},
                    "dedupe_key": f"transcribe:{cid}{suffix}",
                })
        return self.enqueue_many(specs)

    def schedule_missing_transcriptions(self) -> int:
        min_ts = float(self.store.get_setting("transcribe_min_score", 0.0) or 0.0)
        rev = self.store.reference_revision()
        with self.db.read() as con:
            rows = con.execute(
                "SELECT c.id AS clip_id, s.score AS score "
                "FROM clips c "
                "LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ? "
                "WHERE c.archived = 0 AND c.active_text_id IS NULL",
                (rev,),
            ).fetchall()
        specs: list[dict[str, Any]] = []
        for r in rows:
            sc = r["score"]
            if min_ts > 0.0 and sc is not None and float(sc) < min_ts:
                continue
            prio = 62 if (sc is not None and sc >= 0.65) else 82 if (sc is not None and sc >= 0.40) else 115
            specs.append({
                "kind": "transcribe",
                "resource_id": r["clip_id"],
                "clip_id": r["clip_id"],
                "queue": "gpu",
                "priority": prio,
                "dedupe_key": f"transcribe:{r['clip_id']}",
            })
        if specs:
            self.enqueue_many(specs)
        return len(specs)

    def schedule_missing_scores(self) -> int:
        rev, refs = self.store.references.active_references()
        if not refs:
            return 0
        with self.db.write() as con:
            con.execute(
                "UPDATE jobs SET status='cancelled', message='参考锚点已更新，跳过旧版本评分', finished_at=? "
                "WHERE kind='score' AND status='queued' AND (dedupe_key IS NULL OR dedupe_key NOT LIKE ?)",
                (utc_now(), f"%:{rev}"),
            )
            rows = con.execute(
                "SELECT c.id AS clip_id FROM clips c "
                "LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ? "
                "WHERE c.archived = 0 AND s.clip_id IS NULL",
                (rev,),
            ).fetchall()
        if not rows:
            return 0
        specs = [
            {
                "kind": "score",
                "resource_id": r["clip_id"],
                "clip_id": r["clip_id"],
                "queue": "gpu",
                "priority": 60,
                "payload": {"reference_revision": rev},
                "dedupe_key": f"score:{r['clip_id']}:{rev}",
            }
            for r in rows
        ]
        self.enqueue_many(specs)
        return len(specs)

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            ev = self._active_events.get(job_id)
            if ev:
                ev.set()
        with self.db.write() as con:
            con.execute(
                "UPDATE jobs SET status='cancelled', message='已取消', finished_at=? WHERE id=? AND status='queued'",
                (utc_now(), job_id),
            )
            con.execute("UPDATE jobs SET message='正在停止任务…' WHERE id=? AND status='running'", (job_id,))
        return self.store.jobs.get_job(job_id)

    def retry_job(self, job_id: str, force_cpu: bool = False) -> dict[str, Any]:
        with self.db.write() as con:
            row = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                raise ValueError("任务不存在")
            if row["status"] not in ("failed", "cancelled"):
                raise ValueError("仅失败或已取消的任务可以重试")
            if row["dedupe_key"]:
                dup = con.execute(
                    "SELECT 1 FROM jobs WHERE dedupe_key=? AND status IN ('queued', 'running') AND id!=? LIMIT 1",
                    (row["dedupe_key"], job_id),
                ).fetchone()
                if dup:
                    raise ValueError("相同任务已在排队或运行中")
            payload = json.loads(row["payload_json"] or "{}")
            queue = row["queue"]
            if force_cpu:
                payload["force_cpu"] = True
                queue = "cpu"
            con.execute(
                "UPDATE jobs SET status='queued', queue=?, payload_json=?, progress=0, "
                "error=NULL, result_json=NULL, device=NULL, message='已重新排队', finished_at=NULL WHERE id=?",
                (queue, to_json(payload), job_id),
            )
        self._wakeup.set()
        return self.store.jobs.get_job(job_id)  # type: ignore[return-value]

    def retry_failed_jobs(self, kind: str | None = None, force_cpu: bool = False) -> dict[str, Any]:
        now_str = utc_now()
        retried = skipped = 0
        by_kind: dict[str, int] = {}

        with self.db.write() as con:
            rev = self.store.reference_revision()
            where = "WHERE status='failed'"
            args: list[Any] = []
            if kind:
                where += " AND kind=?"
                args.append(kind)
            rows = con.execute(f"SELECT * FROM jobs {where} ORDER BY created_at DESC, id", args).fetchall()
            if not rows:
                return {"retried": 0, "skipped": 0, "by_kind": {}}

            active_dedupes = {
                r[0] for r in con.execute("SELECT dedupe_key FROM jobs WHERE dedupe_key IS NOT NULL AND status IN ('queued', 'running')")
            }
            active_clips = {
                r["id"]: bool(r["active_text_id"])
                for r in con.execute("SELECT id, active_text_id FROM clips WHERE archived=0")
            }
            scored_clips = {
                r[0] for r in con.execute("SELECT clip_id FROM clip_scores WHERE reference_revision=?", (rev,))
            }

            seen: set[tuple[str, str]] = set()
            for r in rows:
                jkind = r["kind"]
                cid = r["clip_id"] or r["resource_id"]
                dk = r["dedupe_key"]
                payload = json.loads(r["payload_json"] or "{}")
                skip_reason: str | None = None

                if dk and dk in active_dedupes:
                    skip_reason = "相同任务已在队列中，已跳过"
                elif (jkind, cid) in seen:
                    skip_reason = "已保留更新的重试任务"
                elif jkind == "score":
                    if cid not in active_clips:
                        skip_reason = "片段已归档"
                    elif cid in scored_clips:
                        skip_reason = "已完成最新参考集评分"
                    else:
                        payload["reference_revision"] = rev
                elif jkind == "transcribe":
                    if cid not in active_clips:
                        skip_reason = "片段已归档"
                    elif active_clips[cid]:
                        skip_reason = "已有文本草稿"

                if skip_reason:
                    con.execute("UPDATE jobs SET status='cancelled', message=?, finished_at=? WHERE id=?", (skip_reason, now_str, r["id"]))
                    skipped += 1
                    continue

                seen.add((jkind, cid))
                queue = "cpu" if force_cpu else r["queue"]
                if force_cpu:
                    payload["force_cpu"] = True
                if dk:
                    active_dedupes.add(dk)
                con.execute(
                    "UPDATE jobs SET status='queued', queue=?, payload_json=?, progress=0, error=NULL, "
                    "result_json=NULL, device=NULL, message='已批量重新排队', finished_at=NULL WHERE id=?",
                    (queue, to_json(payload), r["id"]),
                )
                retried += 1
                by_kind[jkind] = by_kind.get(jkind, 0) + 1

        if retried > 0:
            self._wakeup.set()
        return {"retried": retried, "skipped": skipped, "by_kind": by_kind}

    # ---------- 后台工作循环 ----------

    def _claim_next(self, queue_name: str) -> dict[str, Any] | None:
        with self._lock:
            if self._paused or self._shutdown.is_set():
                return None

        has_refs = False
        if queue_name == "gpu":
            _, refs = self.store.references.active_references()
            has_refs = bool(refs)

        with self.db.write() as con:
            rows = con.execute(
                "SELECT * FROM jobs WHERE status='queued' AND queue=? ORDER BY priority ASC, created_at ASC LIMIT 64",
                (queue_name,),
            ).fetchall()
            if not rows:
                return None

            chosen = None
            if queue_name == "gpu":
                filtered = [r for r in rows if (r["kind"] != "score" or has_refs)]
                if not filtered:
                    for r in rows:
                        if r["kind"] == "score":
                            con.execute(
                                "UPDATE jobs SET message='等待导入并启用角色参考样本' WHERE id=? AND message!=?",
                                (r["id"], "等待导入并启用角色参考样本"),
                            )
                    return None
                if self._score_streak >= 12:
                    chosen = next((r for r in filtered if r["kind"] == "transcribe"), None) or filtered[0]
                else:
                    chosen = filtered[0]
                self._score_streak = (self._score_streak + 1) if chosen["kind"] == "score" else 0
            else:
                chosen = rows[0]

            con.execute("UPDATE jobs SET status='running', progress=0.02, message='正在执行…' WHERE id=?", (chosen["id"],))
            return decode_job(con.execute("SELECT * FROM jobs WHERE id=?", (chosen["id"],)).fetchone())

    def _worker_loop(self, queue_name: str) -> None:
        while not self._shutdown.is_set():
            job = self._claim_next(queue_name)
            if job is None:
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()
                continue

            jid = job["id"]
            cancel_ev = threading.Event()
            with self._lock:
                if self._paused or self._shutdown.is_set():
                    cancel_ev.set()
                self._active_events[jid] = cancel_ev

            try:
                result = self._execute_job(job, cancel_ev)
                if cancel_ev.is_set():
                    raise TaskCancelled("任务已取消")
                device = result.get("device") if isinstance(result, dict) else None
                with self.db.write() as con:
                    con.execute(
                        "UPDATE jobs SET status='completed', progress=1.0, message='已完成', "
                        "result_json=?, device=?, finished_at=? WHERE id=?",
                        (to_json(result), device, utc_now(), jid),
                    )
                self._done_since_prune += 1
                if self._done_since_prune >= 50:
                    self._done_since_prune = 0
                    self.store.jobs.prune_finished_jobs(500)
            except (TaskCancelled, MediaCancelled, ModelCancelled):
                with self.db.write() as con:
                    con.execute("UPDATE jobs SET status='cancelled', message='已取消', finished_at=? WHERE id=?", (utc_now(), jid))
            except Exception as exc:
                err_text = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"[-8000:]
                with self.db.write() as con:
                    con.execute(
                        "UPDATE jobs SET status='failed', message=?, error=?, finished_at=? WHERE id=?",
                        (str(exc)[:200], err_text, utc_now(), jid),
                    )
            finally:
                with self._lock:
                    self._active_events.pop(jid, None)

    def _set_progress(self, job_id: str, progress: float, message: str) -> None:
        with self.db.write() as con:
            con.execute(
                "UPDATE jobs SET progress=?, message=? WHERE id=? AND status='running'",
                (min(0.99, max(0.0, progress)), message, job_id),
            )

    def _resolve_clip_audio_target(self, clip: dict[str, Any], episode: dict[str, Any], cancel: threading.Event | None = None) -> tuple[Path, list[list[int]] | None]:
        """解析片段当前应读的整集母版路径与区间坐标（override 传 None 表示全段读）。"""
        layer = clip.get("layer") or "vocal"
        paths = episode_asset_paths(self.settings.episodes_dir, episode["fingerprint"])
        if layer == "override" and clip.get("override_path") and Path(clip["override_path"]).is_file():
            return Path(clip["override_path"]), None
        if layer == "ost_clean" and paths["ost_clean"].is_file():
            return paths["ost_clean"], clip["spans"]
        if layer in ("ost_clean", "vocal") and paths["vocal"].is_file():
            return paths["vocal"], clip["spans"]
        raw_p = ensure_raw_master(
            episode["path"],
            episode["fingerprint"],
            int(episode["audio_track"]),
            self.settings.episodes_dir,
            cancel=cancel,
        )
        return raw_p, clip["spans"]

    def _execute_job(self, job: dict[str, Any], cancel: threading.Event) -> dict[str, Any]:
        kind = job["kind"]
        jid = job["id"]
        payload = job["payload"]
        settings = self.store.get_public_settings()
        device_mode = settings.get("device_mode", "auto")
        batch_size = int(settings.get("speaker_batch_size", 8))

        if cancel.is_set():
            raise TaskCancelled()

        if kind == "import":
            root = Path(payload["path"]).expanduser().resolve()
            if not root.exists():
                raise ValueError(f"本地路径不存在：{root}")
            files = (
                sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)
                if root.is_dir()
                else [root]
            )
            if not files:
                raise ValueError("指定路径中未找到支持的音视频文件")

            is_ref = bool(payload.get("reference"))
            imported = failed = 0
            ref_items: list[tuple[Path, str]] = []
            imported_ep_ids: list[str] = []

            for idx, fpath in enumerate(files):
                if cancel.is_set():
                    raise TaskCancelled()
                self._set_progress(jid, idx / len(files), f"读取 ({idx + 1}/{len(files)}) {fpath.name}")
                try:
                    info = probe(fpath, cancel=cancel)
                    fp = sha256_file(fpath)
                    if is_ref:
                        ref_items.append((fpath, fp))
                    else:
                        st = fpath.stat()
                        res_add = self.store.episodes.add_episode(fpath, fp, info, st.st_size, st.st_mtime_ns)
                        imported_ep_ids.append(res_add["episode"]["id"])
                    imported += 1
                except (MediaCancelled, TaskCancelled):
                    raise
                except Exception:
                    failed += 1

            if is_ref and ref_items:
                self.store.references.add_references_batch(ref_items, replace=bool(payload.get("replace")))
                self.schedule_missing_scores()
            elif imported_ep_ids:
                # 自动为新导入的剧集排入低优先级 prepare_episode（生成 raw + 金字塔 + 540p代理视频）
                self.enqueue_many([
                    {
                        "kind": "prepare_episode",
                        "resource_id": eid,
                        "queue": "cpu",
                        "priority": 70,
                        "dedupe_key": f"prepare:{eid}",
                    }
                    for eid in imported_ep_ids
                ])

            return {"imported": imported, "failed": failed, "device": "cpu"}

        if kind == "prepare_episode":
            ep = self.store.episodes.get_episode(job["resource_id"])
            paths = episode_asset_paths(self.settings.episodes_dir, ep["fingerprint"])
            self._set_progress(jid, 0.10, "正在解码整集无损原声母版 raw.wav…")
            raw_wav = ensure_raw_master(
                ep["path"], ep["fingerprint"], int(ep["audio_track"]), self.settings.episodes_dir, cancel=cancel
            )
            self._set_progress(jid, 0.35, "正在构建原声二进制波形金字塔…")
            ensure_peaks_pyramid(raw_wav, paths["peaks_raw"], cancel=cancel)
            enc = "none"
            if ep["has_video"]:
                self._set_progress(jid, 0.55, "正在使用 NVENC 生成 540p 短 GOP 整集代理视频…")
                proxy_res = ensure_proxy_video(
                    ep["path"],
                    ep["fingerprint"],
                    self.settings.episodes_dir,
                    height=int(settings.get("proxy_height", 540)),
                    prefer_gpu=(device_mode != "cpu"),
                    cancel=cancel,
                )
                enc = proxy_res.get("encoder", "unknown")
            return {"episode_id": ep["id"], "encoder": enc, "device": "cuda" if enc == "h264_nvenc" else "cpu"}

        if kind == "build_vocal_layer":
            ep = self.store.episodes.get_episode(job["resource_id"])
            paths = episode_asset_paths(self.settings.episodes_dir, ep["fingerprint"])
            self._set_progress(jid, 0.08, "正在确认原声母版并卸载常驻推理显存…")
            raw_wav = ensure_raw_master(
                ep["path"], ep["fingerprint"], int(ep["audio_track"]), self.settings.episodes_dir, cancel=cancel
            )
            ensure_peaks_pyramid(raw_wav, paths["peaks_raw"], cancel=cancel)
            self.models.unload_whisper()
            self.models.unload_speaker()
            self._set_progress(jid, 0.25, "正在执行整集 Mel-Band-RoFormer 人声分离…")
            vocal_wav, _ = ensure_vocal_master(
                raw_wav, ep["fingerprint"], self.settings.episodes_dir, self.purifier, cancel=cancel
            )
            self.purifier.unload()
            self._set_progress(jid, 0.90, "正在构建干声波形金字塔…")
            ensure_peaks_pyramid(vocal_wav, paths["peaks_vocal"], cancel=cancel)
            return {"episode_id": ep["id"], "device": "cuda"}

        if kind == "build_ost_layer":
            ep = self.store.episodes.get_episode(job["resource_id"])
            paths = episode_asset_paths(self.settings.episodes_dir, ep["fingerprint"])
            ost_dir = Path(str(payload.get("ost_dir") or settings.get("ost_library_dir") or self.settings.root / "runs" / "ost_reference")).resolve()
            auto_switch = bool(payload.get("auto_switch_pending", True))

            self._set_progress(jid, 0.05, "正在确保整集原声母版就绪并释放常驻显存…")
            raw_wav = ensure_raw_master(
                ep["path"], ep["fingerprint"], int(ep["audio_track"]), self.settings.episodes_dir, cancel=cancel
            )
            ensure_peaks_pyramid(raw_wav, paths["peaks_raw"], cancel=cancel)
            self.models.unload_whisper()
            self.models.unload_speaker()

            try:
                res = build_episode_ost_clean_layer(
                    ep["fingerprint"],
                    self.settings.episodes_dir,
                    ost_dir,
                    self.purifier,
                    cancel=cancel,
                    on_progress=lambda p, m: self._set_progress(jid, p, m),
                )
            finally:
                self.purifier.unload()

            # 写入 ost_regions 并自动回填 clips.ost_hit_title
            upd = self.store.episodes.replace_ost_regions(
                ep["id"],
                res.get("regions", []),
                auto_switch_pending=auto_switch,
            )
            if upd["switched_clips"] > 0:
                with self.db.read() as con:
                    sw_cids = [
                        r[0]
                        for r in con.execute(
                            "SELECT id FROM clips WHERE episode_id=? AND archived=0 AND layer='ost_clean' AND audio_status IN ('pending','hold')",
                            (ep["id"],),
                        )
                    ]
                if sw_cids:
                    self.schedule_clips(sw_cids, force=False, skip_transcribe=True)

            return {
                "episode_id": ep["id"],
                "regions": upd["region_count"],
                "matched_clips": upd["matched_clips"],
                "switched_clips": upd["switched_clips"],
                "device": "cuda",
            }

        if kind == "detect":
            ep = self.store.episodes.get_episode(job["resource_id"])
            paths = episode_asset_paths(self.settings.episodes_dir, ep["fingerprint"])
            track_idx = int(payload.get("track_index", ep["audio_track"]))
            vad_params = payload.get("parameters") or settings.get("vad") or VAD_DEFAULTS

            self._set_progress(jid, 0.05, "正在提取原声母版与波形金字塔…")
            raw_wav = ensure_raw_master(
                ep["path"], ep["fingerprint"], track_idx, self.settings.episodes_dir, cancel=cancel
            )
            ensure_peaks_pyramid(raw_wav, paths["peaks_raw"], cancel=cancel)
            if ep["has_video"] and not paths["proxy"].is_file():
                self.enqueue("prepare_episode", ep["id"], queue="cpu", priority=40, dedupe_key=f"prepare:{ep['id']}")

            vocal_wav: Path | None = None
            sbr_env: Path | None = None
            analysis_source = raw_wav
            analysis_layer = "raw"

            want_sep = bool(vad_params.get("use_vocal_separation", True)) and self.purifier.diagnostics().get("ready", False)
            if want_sep:
                if not (paths["vocal"].is_file() and paths["sbr"].is_file()):
                    self._set_progress(jid, 0.14, "正在执行整集 Mel-Band-RoFormer 人声分离…")
                    self.models.unload_whisper()
                    self.models.unload_speaker()
                vocal_wav, sbr_env = ensure_vocal_master(
                    raw_wav, ep["fingerprint"], self.settings.episodes_dir, self.purifier, cancel=cancel
                )
                self.purifier.unload()
                ensure_peaks_pyramid(vocal_wav, paths["peaks_vocal"], cancel=cancel)
                if paths["ost_clean"].is_file():
                    analysis_source = paths["ost_clean"]
                    analysis_layer = "ost_clean"
                else:
                    analysis_source = vocal_wav
                    analysis_layer = "vocal"

            self._set_progress(jid, 0.55, "正在生成 16 kHz 分析音轨并执行 Silero VAD…")
            analysis_wav = ensure_analysis_track(
                analysis_source, ep["fingerprint"], analysis_layer, self.settings.episodes_dir, cancel=cancel
            )
            samples_16k = load_edl_16k_mono(analysis_wav, None, cancel=cancel)
            probs = self.models.run_vad_probs(samples_16k, cancel=cancel)
            atoms = extract_atomic_segments(probs, len(samples_16k), vad_params)

            if atoms:
                self._set_progress(jid, 0.72, f"切出 {len(atoms)} 个原子语块，正在执行声纹整句聚合…")
                _, refs = self.store.references.active_references()
                eff_dev_mode = "cpu" if payload.get("force_cpu") else device_mode
                atom_vecs, ref_mat, vad_dev = self.models.embed_16k_segments(
                    samples_16k,
                    atoms,
                    references=refs if refs else None,
                    device_mode=eff_dev_mode,
                    batch_size=batch_size,
                    cancel=cancel,
                )
                coalesced = coalesce_speaker_segments(
                    atoms,
                    atom_vecs,
                    ref_mat,
                    samples_16k,
                    vad_params,
                    embed_fn=lambda sl: self.models.embed_single_slice(
                        sl, device_mode=eff_dev_mode, batch_size=batch_size, cancel=cancel
                    ),
                )
                segments = refine_segment_boundaries(coalesced, samples_16k, vad_params)
            else:
                segments = []
                vad_dev = "cpu"

            rate = int(ep["audio_sr"] or 48000)
            max_samples = max(1, round(float(ep["duration"]) * rate))
            has_ost = paths["ost_clean"].is_file()
            ost_regions = self.store.episodes.list_ost_regions(ep["id"])

            batch_items: list[dict[str, Any]] = []
            for seg in segments:
                s0 = max(0, round(seg["start"] * rate))
                s1 = min(max_samples, round(seg["end"] * rate))
                if s1 > s0:
                    spans = [[s0, s1]]
                    layer = "raw"
                    if sbr_env is not None and vocal_wav is not None:
                        sbr_info = compute_span_sbr(sbr_env, spans, rate)
                        if sbr_info and sbr_info["recommended_layer"] == "vocal":
                            layer = "vocal"
                    ost_title = None
                    best_ost_rank = -1.0
                    for reg in ost_regions:
                        ov = min(s1, reg["end_sample"]) - max(s0, reg["start_sample"])
                        if ov > 0:
                            rank = ov * (1.5 if reg.get("is_vocal_bgm") else 1.0)
                            if rank > best_ost_rank:
                                best_ost_rank = rank
                                ost_title = reg["track_title"]
                    if ost_title and has_ost:
                        layer = "ost_clean"
                    batch_items.append({
                        "spans": spans,
                        "forced_boundary": bool(seg.get("forced_boundary")),
                        "layer": layer,
                        "ost_hit_title": ost_title,
                    })

            self._set_progress(jid, 0.88, f"已聚合 {len(batch_items)} 条完整句子，正在入库…")
            created = self.store.clips.create_clips_batch(ep["id"], batch_items, operation="detect")
            if created:
                self.schedule_clips([it["clip_id"] for it in created])
            return {"count": len(created), "atomic_count": len(atoms), "device": vad_dev}

        if kind == "score":
            cid = job["clip_id"] or job["resource_id"]
            clip = self.store.clips.get_clip(cid)
            ep = self.store.episodes.get_episode(clip["episode_id"])
            rev, refs = self.store.references.active_references()
            if not refs:
                raise ValueError("参考库为空或全部停用，请先导入参考音频")

            master, target_spans = self._resolve_clip_audio_target(clip, ep, cancel=cancel)
            if target_spans is None:
                import soundfile as sf

                with sf.SoundFile(str(master), "r") as sf_obj:
                    sr = int(sf_obj.samplerate)
                    pcm_full = sf_obj.read(dtype="float32", always_2d=True)
            else:
                pcm_full, sr = load_edl_pcm(master, target_spans, cancel=cancel)
            # 顺便计算实时纯净度指标（无磁盘写）
            paths = episode_asset_paths(self.settings.episodes_dir, ep["fingerprint"])
            sbr_info = compute_span_sbr(paths["sbr"], clip["spans"], int(ep["audio_sr"]))
            purity = compute_purity_from_pcm(pcm_full, sr, layer=clip["layer"], sbr_info=sbr_info)
            self.store.clips.save_purity(cid, purity)

            samples_16k = load_edl_16k_mono(master, target_spans, cancel=cancel)
            self._set_progress(jid, 0.25, f"正在对比 {len(refs)} 段角色参考样本…")
            score_dev_mode = "cpu" if payload.get("force_cpu") else device_mode
            score, windows, dev = self.models.run_score(
                samples_16k, refs, device_mode=score_dev_mode, batch_size=batch_size, cancel=cancel
            )
            self.store.clips.save_score(cid, rev, clip["spans_hash"], score, windows)

            # 动态调整后续转写任务
            min_ts = float(settings.get("transcribe_min_score") or 0.0)
            uplift = False
            with self.db.write() as con:
                q_rows = con.execute(
                    "SELECT id, payload_json FROM jobs WHERE kind='transcribe' AND clip_id=? AND status='queued'",
                    (cid,),
                ).fetchall()
                for qr in q_rows:
                    qp = json.loads(qr["payload_json"] or "{}")
                    if qp.get("force"):
                        continue
                    if min_ts > 0.0 and score < min_ts:
                        con.execute(
                            "UPDATE jobs SET status='cancelled', message=?, finished_at=? WHERE id=? AND status='queued'",
                            (f"声纹分 {score:.3f} < 转写门槛 {min_ts:.2f}，已跳过", utc_now(), qr["id"]),
                        )
                    else:
                        new_prio = 62 if score >= 0.65 else 82 if score >= 0.40 else 120
                        con.execute("UPDATE jobs SET priority=? WHERE id=? AND status='queued'", (new_prio, qr["id"]))

                if not q_rows and (min_ts == 0.0 or score >= min_ts) and not clip.get("text"):
                    active_tr = con.execute(
                        "SELECT 1 FROM jobs WHERE kind='transcribe' AND clip_id=? AND status IN ('queued', 'running') LIMIT 1",
                        (cid,),
                    ).fetchone()
                    if not active_tr:
                        uplift = True

            if uplift:
                uplift_prio = 62 if score >= 0.65 else 82 if score >= 0.40 else 120
                self.enqueue(
                    "transcribe",
                    cid,
                    clip_id=cid,
                    queue="gpu",
                    priority=uplift_prio,
                    dedupe_key=f"transcribe:{cid}",
                )
            return {"score": score, "reference_revision": rev, "device": dev}

        if kind == "transcribe":
            cid = job["clip_id"] or job["resource_id"]
            clip = self.store.clips.get_clip(cid)
            ep = self.store.episodes.get_episode(clip["episode_id"])
            min_ts = float(settings.get("transcribe_min_score") or 0.0)
            if not payload.get("force") and min_ts > 0.0 and clip.get("score"):
                sc = float(clip["score"]["score"])
                if sc < min_ts:
                    return {"skipped": True, "score": sc, "threshold": min_ts, "device": "skip"}

            master, target_spans = self._resolve_clip_audio_target(clip, ep, cancel=cancel)
            samples_16k = load_edl_16k_mono(master, target_spans, cancel=cancel)
            purity_dict = clip.get("purity") or {}
            self._set_progress(jid, 0.20, "正在执行 Whisper large-v3 日语转写…")
            res = self.models.run_transcribe(
                samples_16k,
                device_mode=device_mode,
                force_cpu=bool(payload.get("force_cpu")),
                forced_boundary=bool(clip.get("boundary_warning")),
                speaker_drop=bool(clip.get("speaker_drop")),
                clipping=bool(purity_dict.get("clipping")),
                speech_ratio=purity_dict.get("speech_ratio"),
                cancel=cancel,
            )
            self.store.clips.add_machine_text(cid, res["text"], res["segments"], res["checks"])
            return {"text": res["text"], "device": res["device"]}

        if kind == "export":
            report = execute_export(
                self.store,
                job["resource_id"],
                self.settings.exports,
                self.settings.episodes_dir,
                cancel=cancel,
                on_progress=lambda p, m: self._set_progress(jid, p, m),
            )
            return {"export_id": job["resource_id"], "counts": report["counts"], "device": "cpu"}

        raise ValueError(f"未知的任务类型：{kind}")
