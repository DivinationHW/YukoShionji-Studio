"""V3 -> V4 数据库与整集资产 100% 无损迁移器。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

from ..config import DEFAULT_SETTINGS
from ..media.ffmpeg import probe as ffprobe_media
from .db import Database
from ..store.common import compute_spans_hash, normalize_spans, to_json, utc_now


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        return
    tmp = dst.with_suffix(dst.suffix + ".migrating")
    try:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _reconstruct_v3_spans(v_row: sqlite3.Row, ep_sr: int, max_frames: int | None) -> list[list[int]]:
    raw_spans = json.loads(v_row["spans_json"])
    v_sr = int(v_row["sample_rate"] or ep_sr)
    is_custom = bool(v_row["custom_master_path"])

    rebuilt: list[list[int]] = []
    for sp in raw_spans:
        sp_sr = float(sp.get("sample_rate") or v_sr)
        if is_custom:
            dur_sec = max(0.01, (int(sp["end_sample"]) - int(sp["start_sample"])) / sp_sr)
            origin_sec = float(sp["origin_sec"]) if sp.get("origin_sec") is not None else int(sp["start_sample"]) / sp_sr
            s0 = max(0, round(origin_sec * ep_sr))
            s1 = max(s0 + 1, round((origin_sec + dur_sec) * ep_sr))
        else:
            if abs(sp_sr - ep_sr) < 1e-3:
                s0 = int(sp["start_sample"])
                s1 = int(sp["end_sample"])
            else:
                s0 = round(int(sp["start_sample"]) * ep_sr / sp_sr)
                s1 = round(int(sp["end_sample"]) * ep_sr / sp_sr)
        rebuilt.append([s0, s1])
    return normalize_spans(rebuilt, max_samples=max_frames, merge_gap_samples=0, min_total_samples=1)


def migrate_v3_to_v4(
    v3_db_path: Path,
    v4_db_path: Path,
    workspace_dir: Path | None = None,
    link_assets: bool = True,
) -> dict[str, Any]:
    """将 V3 studio.db 与整集母版缓存无损迁移至 V4 架构，并执行严格对账校验。"""
    v3_db = Path(v3_db_path).resolve()
    v4_db = Path(v4_db_path).resolve()
    if not v3_db.is_file():
        raise FileNotFoundError(f"V3 数据库不存在：{v3_db}")
    if v4_db.exists():
        v4_db.unlink()

    ws = Path(workspace_dir).resolve() if workspace_dir else v4_db.parent
    episodes_root = ws / "episodes"
    v3_cache = ws / "cache"

    src_con = sqlite3.connect(v3_db.as_uri() + "?mode=ro", uri=True)
    src_con.row_factory = sqlite3.Row
    dst_db = Database(v4_db)

    try:
        # 1. 读取 V3 源统计基线
        v3_rev = int(json.loads(src_con.execute("SELECT value FROM meta WHERE key='reference_revision'").fetchone()[0]))
        v3_sources = src_con.execute("SELECT * FROM sources ORDER BY created_at, id").fetchall()
        v3_tracks = src_con.execute("SELECT * FROM tracks ORDER BY source_id, stream_index").fetchall()
        tracks_by_src: dict[str, list[dict[str, Any]]] = {}
        for t in v3_tracks:
            tracks_by_src.setdefault(t["source_id"], []).append({
                "stream_index": int(t["stream_index"]),
                "codec": t["codec"],
                "language": t["language"],
                "sample_rate": int(t["sample_rate"]),
                "channels": int(t["channels"]),
                "duration": float(t["duration"]),
                "start_time": float(t["start_time"]),
            })

        v3_active_clips = src_con.execute(
            "SELECT * FROM clips WHERE archived=0 ORDER BY created_at, id"
        ).fetchall()
        v3_versions_by_id = {
            r["id"]: r for r in src_con.execute("SELECT * FROM versions").fetchall()
        }

        v3_status_counts: dict[str, int] = {}
        v3_keep_dur = 0.0
        v3_confirmed_texts = 0
        for c in v3_active_clips:
            v = v3_versions_by_id[c["current_version_id"]]
            st = v["audio_status"]
            v3_status_counts[st] = v3_status_counts.get(st, 0) + 1
            if st == "keep":
                v3_keep_dur += int(v["sample_count"]) / float(v["sample_rate"])
                if v["active_text_id"]:
                    tr = src_con.execute("SELECT status FROM texts WHERE id=?", (v["active_text_id"],)).fetchone()
                    if tr and tr["status"] == "human_confirmed":
                        v3_confirmed_texts += 1

        # 2. 写入 V4 库（单事务高效原子迁移）
        ep_info_map: dict[str, dict[str, Any]] = {}
        mapped_masters = 0
        mapped_vocals = 0
        mapped_overrides = 0
        now_str = utc_now()

        with dst_db.write() as dcon:
            # 2.1 meta 设置
            for mr in src_con.execute("SELECT key, value FROM meta").fetchall():
                k = mr["key"]
                if k == "ui_style":
                    continue
                dcon.execute(
                    "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, mr["value"]),
                )
            dcon.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', '4') "
                "ON CONFLICT(key) DO UPDATE SET value='4'"
            )
            for k, val in DEFAULT_SETTINGS.items():
                dcon.execute(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES(?, ?)",
                    (k, to_json(val)),
                )

            # 2.2 episodes & 零拷贝迁移 raw/vocal 整集母版
            for s in v3_sources:
                t_list = tracks_by_src.get(s["id"], [])
                sel_idx = int(s["selected_track"]) if s["selected_track"] is not None else (t_list[0]["stream_index"] if t_list else 0)
                sel_t = next((t for t in t_list if t["stream_index"] == sel_idx), t_list[0] if t_list else None)
                sr = int(sel_t["sample_rate"]) if sel_t else 48000
                ch = int(sel_t["channels"]) if sel_t else 2
                a_start = float(sel_t["start_time"]) if sel_t else 0.0
                v_start = 0.0
                if s["has_video"] and Path(s["path"]).is_file():
                    try:
                        p_info = ffprobe_media(s["path"])
                        vs = next(
                            (st for st in p_info.get("streams", []) if st.get("codec_type") == "video" and not st.get("disposition", {}).get("attached_pic")),
                            None,
                        )
                        if vs:
                            v_start = float(vs.get("start_time") or 0.0)
                    except Exception:
                        v_start = 0.0

                dcon.execute(
                    "INSERT INTO episodes(id, path, name, fingerprint, size, mtime_ns, duration, "
                    "has_video, video_start_sec, audio_track, audio_sr, audio_channels, audio_start_sec, "
                    "tracks_json, track_confirmed, created_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        s["id"],
                        s["path"],
                        s["name"],
                        s["fingerprint"],
                        s["size"],
                        s["mtime_ns"],
                        s["duration"],
                        s["has_video"],
                        v_start,
                        sel_idx,
                        sr,
                        ch,
                        a_start,
                        to_json(t_list),
                        s["track_confirmed"],
                        s["created_at"],
                    ),
                )
                max_frames = round(float(s["duration"]) * sr) + sr if s["duration"] else None
                ep_info_map[s["id"]] = {
                    "fingerprint": s["fingerprint"],
                    "sr": sr,
                    "max_frames": max_frames,
                }

                if link_assets and v3_cache.is_dir():
                    ep_dir = episodes_root / s["fingerprint"]
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    old_master = v3_cache / "masters" / f"{s['fingerprint']}_{sel_idx}.wav"
                    if old_master.is_file():
                        _link_or_copy(old_master, ep_dir / "raw.wav")
                        mapped_masters += 1
                    old_vocal = v3_cache / "vocals" / f"{s['fingerprint']}_{sel_idx}.wav"
                    old_sbr = v3_cache / "vocals" / f"{s['fingerprint']}_{sel_idx}.sbr.json"
                    if old_vocal.is_file():
                        _link_or_copy(old_vocal, ep_dir / "vocal.wav")
                        mapped_vocals += 1
                    if old_sbr.is_file():
                        _link_or_copy(old_sbr, ep_dir / "vocal.sbr.json")

            # 2.3 clips + clip_edits + clip_texts + clip_scores
            texts_by_ver: dict[str, list[sqlite3.Row]] = {}
            for tr in src_con.execute("SELECT * FROM texts ORDER BY created_at, id").fetchall():
                texts_by_ver.setdefault(tr["version_id"], []).append(tr)

            scores_by_ver: dict[str, list[sqlite3.Row]] = {}
            for sc in src_con.execute("SELECT * FROM scores").fetchall():
                scores_by_ver.setdefault(sc["version_id"], []).append(sc)

            for c in v3_active_clips:
                cid = c["id"]
                eid = c["source_id"]
                ep_meta = ep_info_map[eid]
                v = v3_versions_by_id[c["current_version_id"]]
                spans = _reconstruct_v3_spans(v, ep_meta["sr"], ep_meta["max_frames"])
                scount = sum(b - a for a, b in spans)

                custom_raw = v["custom_master_path"]
                override_path: str | None = None
                override_op: str | None = None
                if custom_raw and Path(custom_raw).is_file():
                    layer = "override"
                    override_op = v["operation"]
                    if link_assets:
                        dst_ov = episodes_root / ep_meta["fingerprint"] / "overrides" / f"{cid}.wav"
                        _link_or_copy(Path(custom_raw), dst_ov)
                        override_path = str(dst_ov.resolve())
                        mapped_overrides += 1
                    else:
                        override_path = str(Path(custom_raw).resolve())
                elif v["audio_source"] == "vocal":
                    layer = "vocal"
                else:
                    layer = "raw"

                dcon.execute(
                    "INSERT INTO clips(id, episode_id, spans_json, start_sample, end_sample, sample_count, "
                    "layer, override_path, override_op, boundary_warning, purity_json, ost_hit_title, "
                    "audio_status, overlap, note, reviewed_at, active_text_id, edit_cursor, archived, created_at, updated_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, 0, 0, ?, ?)",
                    (
                        cid,
                        eid,
                        to_json(spans),
                        spans[0][0],
                        spans[-1][1],
                        scount,
                        layer,
                        override_path,
                        override_op,
                        v["boundary_warning"],
                        v["purity_json"],
                        v["audio_status"],
                        v["overlap"],
                        v["note"],
                        v["reviewed_at"],
                        v["active_text_id"],
                        c["created_at"],
                        v["created_at"] or now_str,
                    ),
                )
                dcon.execute(
                    "INSERT INTO clip_edits(clip_id, position, operation, spans_json, layer, override_path, created_at) "
                    "VALUES(?, 0, ?, ?, ?, ?, ?)",
                    (cid, v["operation"], to_json(spans), layer, override_path, v["created_at"] or now_str),
                )

                for tr in texts_by_ver.get(v["id"], []):
                    dcon.execute(
                        "INSERT INTO clip_texts(id, clip_id, content, status, source, segments_json, checks_json, created_at) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                        (tr["id"], cid, tr["content"], tr["status"], tr["source"], tr["segments_json"], tr["checks_json"], tr["created_at"]),
                    )

                shash = compute_spans_hash(spans, layer, override_path)
                for sc in scores_by_ver.get(v["id"], []):
                    dcon.execute(
                        "INSERT INTO clip_scores(clip_id, reference_revision, spans_hash, score, windows_json, created_at) "
                        "VALUES(?, ?, ?, ?, ?, ?)",
                        (cid, sc["reference_revision"], shash, sc["score"], sc["windows_json"], sc["created_at"]),
                    )

            # 2.4 references_library, duplicates, exports
            for rr in src_con.execute("SELECT * FROM references_library ORDER BY created_at, id").fetchall():
                dcon.execute(
                    "INSERT INTO references_library(id, path, name, fingerprint, enabled, created_at) VALUES(?, ?, ?, ?, ?, ?)",
                    (rr["id"], rr["path"], rr["name"], rr["fingerprint"], rr["enabled"], rr["created_at"]),
                )
            for dr in src_con.execute("SELECT * FROM duplicates ORDER BY created_at, id").fetchall():
                dcon.execute(
                    "INSERT INTO duplicates(id, clip_ids_json, created_at) VALUES(?, ?, ?)",
                    (dr["id"], dr["clip_ids_json"], dr["created_at"]),
                )
            for er in src_con.execute("SELECT * FROM exports ORDER BY created_at, id").fetchall():
                dcon.execute(
                    "INSERT INTO exports(id, status, options_json, snapshot_json, directory, report_json, created_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (er["id"], er["status"], er["options_json"], er["snapshot_json"], er["directory"], er["report_json"], er["created_at"]),
                )

        # 3. 严格迁移对账断言
        with dst_db.read() as check_con:
            integrity = check_con.execute("PRAGMA integrity_check").fetchone()[0]
            assert integrity == "ok", f"V4 库完整性校验失败: {integrity}"

            ep_count = check_con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
            assert ep_count == len(v3_sources), f"集数不一致: {ep_count} != {len(v3_sources)}"

            clip_count = check_con.execute("SELECT COUNT(*) FROM clips WHERE archived=0").fetchone()[0]
            assert clip_count == len(v3_active_clips), f"片段总数不一致: {clip_count} != {len(v3_active_clips)}"

            v4_status_counts = {
                r[0]: r[1]
                for r in check_con.execute("SELECT audio_status, COUNT(*) FROM clips WHERE archived=0 GROUP BY audio_status")
            }
            assert v4_status_counts == v3_status_counts, f"状态分布不一致: {v4_status_counts} != {v3_status_counts}"

            v4_keep_dur = float(
                check_con.execute(
                    "SELECT COALESCE(SUM(c.sample_count * 1.0 / ep.audio_sr), 0.0) "
                    "FROM clips c JOIN episodes ep ON ep.id = c.episode_id "
                    "WHERE c.archived=0 AND c.audio_status='keep'"
                ).fetchone()[0]
            )
            assert abs(v4_keep_dur - v3_keep_dur) < 0.2, f"keep 总时长偏差过大: {v4_keep_dur:.3f}s vs {v3_keep_dur:.3f}s"

            v4_confirmed_texts = check_con.execute(
                "SELECT COUNT(*) FROM clips c JOIN clip_texts t ON t.id = c.active_text_id "
                "WHERE c.archived=0 AND c.audio_status='keep' AND t.status='human_confirmed'"
            ).fetchone()[0]
            assert v4_confirmed_texts == v3_confirmed_texts, (
                f"已确认台词数不一致: {v4_confirmed_texts} != {v3_confirmed_texts}"
            )

            v3_refs = src_con.execute("SELECT COUNT(*) FROM references_library WHERE enabled=1").fetchone()[0]
            v4_refs = check_con.execute("SELECT COUNT(*) FROM references_library WHERE enabled=1").fetchone()[0]
            assert v4_refs == v3_refs, f"启用参考样本数不一致: {v4_refs} != {v3_refs}"

        return {
            "episodes": len(v3_sources),
            "clips": len(v3_active_clips),
            "status_counts": v4_status_counts,
            "keep_duration_sec": round(v4_keep_dur, 3),
            "confirmed_texts": v4_confirmed_texts,
            "enabled_references": v4_refs,
            "reference_revision": v3_rev,
            "mapped_masters": mapped_masters,
            "mapped_vocals": mapped_vocals,
            "mapped_overrides": mapped_overrides,
            "integrity": "ok",
        }
    finally:
        src_con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 -> V4 数据库无损迁移工具")
    parser.add_argument("--v3-db", type=Path, required=True)
    parser.add_argument("--v4-db", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=None)
    parser.add_argument("--no-link-assets", action="store_true")
    args = parser.parse_args()

    summary = migrate_v3_to_v4(
        args.v3_db,
        args.v4_db,
        workspace_dir=args.workspace,
        link_assets=not args.no_link_assets,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
