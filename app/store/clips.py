from __future__ import annotations

import json
from typing import Any

from ..core.db import Database
from ..core.errors import ConflictError, NotFoundError, ValidationError
from .common import (
    compute_spans_hash,
    detect_speaker_drop,
    excise_span_range,
    new_id,
    normalize_spans,
    split_spans_at,
    to_json,
    utc_now,
)

VALID_LAYERS = ("raw", "vocal", "ost_clean", "override")
VALID_STATUSES = ("pending", "keep", "hold", "reject")


class ClipsRepository:
    """V4 纯时间轴 EDL 片段、坐标撤销栈、台词与审核仓储。"""

    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _ref_revision_in(con) -> int:
        row = con.execute("SELECT value FROM meta WHERE key='reference_revision'").fetchone()
        return int(json.loads(row["value"])) if row else 0

    @staticmethod
    def _decode_text(row) -> dict[str, Any] | None:
        if not row:
            return None
        d = dict(row)
        d["segments"] = json.loads(d.pop("segments_json") or "[]")
        d["checks"] = json.loads(d.pop("checks_json") or "[]")
        return d

    def _hydrate_clip(
        self,
        con,
        row,
        ref_rev: int | None = None,
        episode_row: Any = None,
        prefetched_texts: list[Any] | None = None,
        prefetched_score: Any = ...,
        max_edit_pos: int | None = None,
    ) -> dict[str, Any]:
        rev = self._ref_revision_in(con) if ref_rev is None else ref_rev
        c = dict(row)
        ep = episode_row or con.execute(
            "SELECT id, name, path, fingerprint, audio_sr, audio_channels, audio_track, has_video, duration "
            "FROM episodes WHERE id=?",
            (c["episode_id"],),
        ).fetchone()
        sr = int(ep["audio_sr"] if ep else 48000)
        ch = int(ep["audio_channels"] if ep else 2)

        spans = json.loads(c.pop("spans_json"))
        purity_raw = c.pop("purity_json", None)
        purity = json.loads(purity_raw) if purity_raw else None
        spans_hash = compute_spans_hash(spans, c["layer"], c.get("override_path"))

        active_id = c.pop("active_text_id", None)
        if prefetched_texts is not None:
            texts = [self._decode_text(r) for r in prefetched_texts]
        else:
            texts = [
                self._decode_text(r)
                for r in con.execute("SELECT * FROM clip_texts WHERE clip_id=? ORDER BY created_at, id", (c["id"],))
            ]
        active_text = next((t for t in texts if t and t["id"] == active_id), None)

        s_row = (
            con.execute(
                "SELECT score, windows_json, reference_revision, spans_hash FROM clip_scores "
                "WHERE clip_id=? AND reference_revision=?",
                (c["id"], rev),
            ).fetchone()
            if prefetched_score is ...
            else prefetched_score
        )
        score_obj = None
        if s_row:
            score_obj = {
                "score": float(s_row["score"]),
                "windows": json.loads(s_row["windows_json"] or "[]"),
                "reference_revision": int(s_row["reference_revision"]),
                "stale": bool(s_row["spans_hash"] != spans_hash),
            }

        if max_edit_pos is None:
            mx = con.execute("SELECT COALESCE(MAX(position), 0) FROM clip_edits WHERE clip_id=?", (c["id"],)).fetchone()
            max_pos = int(mx[0] or 0)
        else:
            max_pos = max_edit_pos

        cur_pos = int(c["edit_cursor"] or 0)
        speaker_drop = (
            detect_speaker_drop(score_obj["windows"], score_obj["score"])
            if score_obj and score_obj.get("windows")
            else False
        )

        return {
            "id": c["id"],
            "episode_id": c["episode_id"],
            "episode_name": ep["name"] if ep else "",
            "episode_fingerprint": ep["fingerprint"] if ep else "",
            "episode_duration": float(ep["duration"]) if ep else 0.0,
            "has_video": bool(ep["has_video"]) if ep else False,
            "audio_sr": sr,
            "audio_channels": ch,
            "spans": spans,
            "start_sample": int(c["start_sample"]),
            "end_sample": int(c["end_sample"]),
            "sample_count": int(c["sample_count"]),
            "start_sec": round(int(c["start_sample"]) / sr, 4),
            "end_sec": round(int(c["end_sample"]) / sr, 4),
            "duration": round(int(c["sample_count"]) / sr, 4),
            "layer": c["layer"],
            "override_path": c.get("override_path"),
            "override_op": c.get("override_op"),
            "spans_hash": spans_hash,
            "ost_hit_title": c.get("ost_hit_title"),
            "boundary_warning": bool(c["boundary_warning"]),
            "purity": purity,
            "status": c["audio_status"],
            "overlap": bool(c["overlap"]),
            "note": c["note"] or "",
            "reviewed_at": c["reviewed_at"],
            "text": active_text,
            "texts": [t for t in texts if t is not None],
            "score": score_obj,
            "speaker_drop": speaker_drop,
            "edit_cursor": cur_pos,
            "can_undo": cur_pos > 0,
            "can_redo": cur_pos < max_pos,
            "archived": bool(c["archived"]),
            "created_at": c["created_at"],
            "updated_at": c["updated_at"],
        }

    def create_clips_batch(
        self,
        episode_id: str,
        items: list[dict[str, Any]],
        operation: str = "detect",
    ) -> list[dict[str, str]]:
        """在单个写事务内批量创建纯 EDL 片段并记录初始坐标节点。"""
        created: list[dict[str, str]] = []
        now_str = utc_now()
        with self.db.write() as con:
            ep = con.execute("SELECT id, audio_sr, duration FROM episodes WHERE id=?", (episode_id,)).fetchone()
            if not ep:
                raise NotFoundError(f"未找到整集素材：{episode_id}")
            max_frames = round(float(ep["duration"]) * int(ep["audio_sr"] or 48000)) + 48000 if ep["duration"] else None
            for item in items:
                spans = normalize_spans(item["spans"], max_samples=max_frames, merge_gap_samples=0)
                s0, s1 = spans[0][0], spans[-1][1]
                scount = sum(b - a for a, b in spans)
                layer = str(item.get("layer") or "vocal")
                if layer not in VALID_LAYERS:
                    layer = "vocal"
                cid = new_id()
                con.execute(
                    "INSERT INTO clips(id, episode_id, spans_json, start_sample, end_sample, sample_count, "
                    "layer, override_path, override_op, boundary_warning, purity_json, ost_hit_title, "
                    "audio_status, edit_cursor, archived, created_at, updated_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, 0, ?, ?)",
                    (
                        cid,
                        episode_id,
                        to_json(spans),
                        s0,
                        s1,
                        scount,
                        layer,
                        item.get("override_path"),
                        item.get("override_op"),
                        int(bool(item.get("forced_boundary"))),
                        to_json(item["purity"]) if item.get("purity") is not None else None,
                        item.get("ost_hit_title"),
                        now_str,
                        now_str,
                    ),
                )
                con.execute(
                    "INSERT INTO clip_edits(clip_id, position, operation, spans_json, layer, override_path, created_at) "
                    "VALUES(?, 0, ?, ?, ?, ?, ?)",
                    (cid, operation, to_json(spans), layer, item.get("override_path"), now_str),
                )
                created.append({"clip_id": cid, "episode_id": episode_id})
        return created

    def get_clip(self, clip_id: str) -> dict[str, Any]:
        with self.db.read() as con:
            row = con.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not row:
                raise NotFoundError(f"未找到片段：{clip_id}")
            return self._hydrate_clip(con, row)

    def list_clips(
        self,
        episode_id: str | None = None,
        status: str | None = None,
        query: str | None = None,
        sort: str = "similarity",
        limit: int = 80,
        offset: int = 0,
        min_score: float | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        only_warnings: bool = False,
        purity: str | None = None,
        ost_only: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses = ["c.archived = 0"]
        args: list[Any] = []
        if episode_id:
            clauses.append("c.episode_id = ?")
            args.append(episode_id)
        if status in VALID_STATUSES:
            clauses.append("c.audio_status = ?")
            args.append(status)
        if query and query.strip():
            q = f"%{query.strip()}%"
            clauses.append("(c.id LIKE ? OR COALESCE(t.content, '') LIKE ? OR COALESCE(c.ost_hit_title, '') LIKE ?)")
            args.extend([q, q, q])
        if min_score is not None:
            clauses.append("s.score IS NOT NULL AND s.score >= ?")
            args.append(float(min_score))
        if min_duration is not None:
            clauses.append("(c.sample_count * 1.0 / ep.audio_sr) >= ?")
            args.append(float(min_duration))
        if max_duration is not None:
            clauses.append("(c.sample_count * 1.0 / ep.audio_sr) <= ?")
            args.append(float(max_duration))
        if only_warnings:
            clauses.append(
                "(c.boundary_warning = 1 OR json_extract(c.purity_json, '$.clipping') = 1 "
                "OR (t.checks_json IS NOT NULL AND t.checks_json != '[]'))"
            )
        if ost_only:
            clauses.append("c.ost_hit_title IS NOT NULL AND c.ost_hit_title != ''")
        if purity == "clean":
            clauses.append("json_extract(c.purity_json, '$.grade') = 'clean' AND c.layer = 'raw'")
        elif purity == "bgm":
            clauses.append(
                "(json_extract(c.purity_json, '$.grade') IN ('bgm', 'mild') "
                "OR json_extract(c.purity_json, '$.raw_grade') IN ('bgm', 'mild'))"
            )
        elif purity == "purified":
            clauses.append("c.layer IN ('vocal', 'ost_clean', 'override')")

        where_sql = " AND ".join(clauses)
        order_sql = {
            "similarity": "s.score IS NULL, s.score DESC, c.created_at, c.id",
            "timeline": "ep.name, c.start_sample, c.id",
            "source": "ep.name, c.start_sample, c.id",
            "duration": "(c.sample_count * 1.0 / ep.audio_sr) DESC, c.id",
        }.get(sort, "s.score IS NULL, s.score DESC, c.created_at, c.id")

        with self.db.read() as con:
            rev = self._ref_revision_in(con)
            total = con.execute(
                f"SELECT COUNT(*) FROM clips c "
                f"JOIN episodes ep ON ep.id = c.episode_id "
                f"LEFT JOIN clip_texts t ON t.id = c.active_text_id "
                f"LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ? "
                f"WHERE {where_sql}",
                [rev, *args],
            ).fetchone()[0]

            rows = con.execute(
                f"SELECT c.* FROM clips c "
                f"JOIN episodes ep ON ep.id = c.episode_id "
                f"LEFT JOIN clip_texts t ON t.id = c.active_text_id "
                f"LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ? "
                f"WHERE {where_sql} "
                f"ORDER BY {order_sql} LIMIT ? OFFSET ?",
                [rev, *args, limit, offset],
            ).fetchall()

            if not rows:
                return [], total

            cids = [r["id"] for r in rows]
            eids = list({r["episode_id"] for r in rows})
            c_ph = ",".join("?" for _ in cids)
            e_ph = ",".join("?" for _ in eids)

            ep_map = {
                er["id"]: er
                for er in con.execute(
                    f"SELECT id, name, path, fingerprint, audio_sr, audio_channels, audio_track, has_video, duration "
                    f"FROM episodes WHERE id IN ({e_ph})",
                    eids,
                )
            }
            texts_map: dict[str, list[Any]] = {cid: [] for cid in cids}
            for tr in con.execute(f"SELECT * FROM clip_texts WHERE clip_id IN ({c_ph}) ORDER BY created_at, id", cids):
                texts_map[tr["clip_id"]].append(tr)
            scores_map = {
                sr_row["clip_id"]: sr_row
                for sr_row in con.execute(
                    f"SELECT clip_id, score, windows_json, reference_revision, spans_hash "
                    f"FROM clip_scores WHERE reference_revision=? AND clip_id IN ({c_ph})",
                    [rev, *cids],
                )
            }
            max_pos_map = {
                mr["clip_id"]: int(mr["mx"])
                for mr in con.execute(
                    f"SELECT clip_id, COALESCE(MAX(position), 0) AS mx FROM clip_edits WHERE clip_id IN ({c_ph}) GROUP BY clip_id",
                    cids,
                )
            }

            items = [
                self._hydrate_clip(
                    con,
                    r,
                    ref_rev=rev,
                    episode_row=ep_map.get(r["episode_id"]),
                    prefetched_texts=texts_map.get(r["id"], []),
                    prefetched_score=scores_map.get(r["id"]),
                    max_edit_pos=max_pos_map.get(r["id"], 0),
                )
                for r in rows
            ]
            return items, total

    @staticmethod
    def _require_active(con, clip_id: str):
        row = con.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise NotFoundError(f"未找到片段：{clip_id}")
        if row["archived"]:
            raise ConflictError("该片段已被拆分或合并归档，请刷新列表")
        return row

    def set_clip_spans(
        self,
        clip_id: str,
        raw_spans: list[Any],
        operation: str = "edit",
        layer: str | None = None,
    ) -> dict[str, Any]:
        """纯时间轴坐标更新（<3ms），记录撤销栈，绝不触碰台词与审核状态。"""
        now_str = utc_now()
        with self.db.write() as con:
            c = self._require_active(con, clip_id)
            ep = con.execute("SELECT audio_sr, duration FROM episodes WHERE id=?", (c["episode_id"],)).fetchone()
            sr = int(ep["audio_sr"] or 48000)
            max_frames = round(float(ep["duration"]) * sr) + sr if ep and ep["duration"] else None
            spans = normalize_spans(raw_spans, max_samples=max_frames, merge_gap_samples=240, min_total_samples=round(0.05 * sr))
            total_samples = sum(b - a for a, b in spans)
            if total_samples > round(60.0 * sr):
                raise ValidationError("单个片段总时长不能超过 60 秒")

            next_layer = layer if layer in VALID_LAYERS else c["layer"]
            # 若原为 override 且改动了坐标，自动回到 vocal/raw 整集母版以保持时间轴连续性
            next_override = c["override_path"] if next_layer == "override" and spans == json.loads(c["spans_json"]) else None
            if next_layer == "override" and next_override is None:
                next_layer = "vocal"

            pos = int(c["edit_cursor"] or 0) + 1
            con.execute("DELETE FROM clip_edits WHERE clip_id=? AND position>=?", (clip_id, pos))
            con.execute(
                "INSERT INTO clip_edits(clip_id, position, operation, spans_json, layer, override_path, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                (clip_id, pos, operation, to_json(spans), next_layer, next_override, now_str),
            )
            con.execute(
                "UPDATE clips SET spans_json=?, start_sample=?, end_sample=?, sample_count=?, "
                "layer=?, override_path=?, edit_cursor=?, updated_at=? WHERE id=?",
                (to_json(spans), spans[0][0], spans[-1][1], total_samples, next_layer, next_override, pos, now_str, clip_id),
            )
        return self.get_clip(clip_id)

    def set_clip_layer(self, clip_id: str, layer: str) -> dict[str, Any]:
        """毫秒级在 raw / vocal / ost_clean / override 音轨层间切换。"""
        if layer not in VALID_LAYERS:
            raise ValidationError("音轨层仅支持 raw / vocal / ost_clean / override")
        now_str = utc_now()
        with self.db.write() as con:
            c = self._require_active(con, clip_id)
            if layer == "override" and not c["override_path"]:
                raise ValidationError("当前片段没有单句特调补丁文件")
            if c["layer"] == layer:
                return self._hydrate_clip(con, c)
            pos = int(c["edit_cursor"] or 0) + 1
            con.execute("DELETE FROM clip_edits WHERE clip_id=? AND position>=?", (clip_id, pos))
            con.execute(
                "INSERT INTO clip_edits(clip_id, position, operation, spans_json, layer, override_path, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?)",
                (clip_id, pos, f"layer:{layer}", c["spans_json"], layer, c["override_path"], now_str),
            )
            con.execute(
                "UPDATE clips SET layer=?, edit_cursor=?, updated_at=? WHERE id=?",
                (layer, pos, now_str, clip_id),
            )
        return self.get_clip(clip_id)

    def undo_or_redo(self, clip_id: str, redo: bool = False) -> dict[str, Any]:
        now_str = utc_now()
        with self.db.write() as con:
            c = self._require_active(con, clip_id)
            target_pos = int(c["edit_cursor"] or 0) + (1 if redo else -1)
            ed = con.execute(
                "SELECT * FROM clip_edits WHERE clip_id=? AND position=?",
                (clip_id, target_pos),
            ).fetchone()
            if not ed:
                raise ConflictError("没有可重做的记录" if redo else "没有可撤销的历史记录")
            spans = json.loads(ed["spans_json"])
            scount = sum(b - a for a, b in spans)
            con.execute(
                "UPDATE clips SET spans_json=?, start_sample=?, end_sample=?, sample_count=?, "
                "layer=?, override_path=?, edit_cursor=?, updated_at=? WHERE id=?",
                (ed["spans_json"], spans[0][0], spans[-1][1], scount, ed["layer"], ed["override_path"], target_pos, now_str, clip_id),
            )
        return self.get_clip(clip_id)

    def split_clip(self, clip_id: str, at_sample: int) -> list[dict[str, Any]]:
        now_str = utc_now()
        with self.db.write() as con:
            c = self._require_active(con, clip_id)
            spans = json.loads(c["spans_json"])
            part_a, part_b = split_spans_at(spans, int(at_sample))
            con.execute("UPDATE clips SET archived=1, updated_at=? WHERE id=?", (now_str, clip_id))
            use_layer = "vocal" if c["layer"] == "override" else c["layer"]
            new_ids: list[str] = []
            for part in (part_a, part_b):
                ncid = new_id()
                scount = sum(b - a for a, b in part)
                con.execute(
                    "INSERT INTO clips(id, episode_id, spans_json, start_sample, end_sample, sample_count, "
                    "layer, ost_hit_title, audio_status, edit_cursor, archived, created_at, updated_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, 0, ?, ?)",
                    (ncid, c["episode_id"], to_json(part), part[0][0], part[-1][1], scount, use_layer, c["ost_hit_title"], now_str, now_str),
                )
                con.execute(
                    "INSERT INTO clip_edits(clip_id, position, operation, spans_json, layer, created_at) "
                    "VALUES(?, 0, 'split', ?, ?, ?)",
                    (ncid, to_json(part), use_layer, now_str),
                )
                new_ids.append(ncid)
        return [self.get_clip(nid) for nid in new_ids]

    def merge_clips(self, clip_ids: list[str], bridge_gap: bool = True) -> dict[str, Any]:
        uniq = list(dict.fromkeys(clip_ids))
        if len(uniq) < 2:
            raise ValidationError("合并至少需要两个不重复的片段")
        now_str = utc_now()
        with self.db.write() as con:
            rows = [self._require_active(con, cid) for cid in uniq]
            if len({r["episode_id"] for r in rows}) != 1:
                raise ValidationError("仅支持合并同一集的片段")
            ep_id = rows[0]["episode_id"]
            ep = con.execute("SELECT audio_sr FROM episodes WHERE id=?", (ep_id,)).fetchone()
            sr = int(ep["audio_sr"] if ep else 48000)

            rows_sorted = sorted(rows, key=lambda r: int(r["start_sample"]))
            all_spans: list[list[int]] = []
            for r in rows_sorted:
                all_spans.extend(json.loads(r["spans_json"]))
            if bridge_gap:
                merged_spans = [[min(a for a, _ in all_spans), max(b for _, b in all_spans)]]
            else:
                merged_spans = normalize_spans(all_spans, merge_gap_samples=240)

            total_samples = sum(b - a for a, b in merged_spans)
            if total_samples > round(60.0 * sr):
                raise ValidationError("合并后片段总长超过 60 秒，请检查跨度")

            layers = [r["layer"] for r in rows_sorted]
            target_layer = "ost_clean" if "ost_clean" in layers else ("vocal" if "vocal" in layers else "raw")

            for cid in uniq:
                con.execute("UPDATE clips SET archived=1, updated_at=? WHERE id=?", (now_str, cid))

            # 若仅合并2句且第1句已有人工确认台词，也按顺序拼接备选文本方便人工校对
            texts_joined: list[str] = []
            for r in rows_sorted:
                tid = r["active_text_id"]
                if tid:
                    tr = con.execute("SELECT content FROM clip_texts WHERE id=?", (tid,)).fetchone()
                    if tr and tr["content"].strip():
                        texts_joined.append(tr["content"].strip())

            ncid = new_id()
            ost_title = next((r["ost_hit_title"] for r in rows_sorted if r["ost_hit_title"]), None)
            con.execute(
                "INSERT INTO clips(id, episode_id, spans_json, start_sample, end_sample, sample_count, "
                "layer, ost_hit_title, audio_status, edit_cursor, archived, created_at, updated_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, 0, ?, ?)",
                (ncid, ep_id, to_json(merged_spans), merged_spans[0][0], merged_spans[-1][1], total_samples, target_layer, ost_title, now_str, now_str),
            )
            con.execute(
                "INSERT INTO clip_edits(clip_id, position, operation, spans_json, layer, created_at) "
                "VALUES(?, 0, 'merge', ?, ?, ?)",
                (ncid, to_json(merged_spans), target_layer, now_str),
            )
            if texts_joined:
                tid = new_id()
                con.execute(
                    "INSERT INTO clip_texts(id, clip_id, content, status, source, created_at) "
                    "VALUES(?, ?, ?, 'human_edited', 'human', ?)",
                    (tid, ncid, " ".join(texts_joined), now_str),
                )
                con.execute("UPDATE clips SET active_text_id=? WHERE id=?", (tid, ncid))
        return self.get_clip(ncid)

    def get_clip_neighbors(self, clip_id: str, window_sec: float = 12.0) -> list[dict[str, Any]]:
        """返回同一集时间轴前后 ±window_sec 内的相邻候选句（用于直接在时间轴灰化上下文展示并一键拼入）。"""
        with self.db.read() as con:
            c = con.execute("SELECT id, episode_id, start_sample, end_sample FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not c:
                raise NotFoundError(f"未找到片段：{clip_id}")
            ep = con.execute("SELECT audio_sr FROM episodes WHERE id=?", (c["episode_id"],)).fetchone()
            sr = int(ep["audio_sr"] if ep else 48000)
            pad = round(float(window_sec) * sr)
            lo = max(0, int(c["start_sample"]) - pad)
            hi = int(c["end_sample"]) + pad
            rev = self._ref_revision_in(con)
            rows = con.execute(
                "SELECT cl.id, cl.spans_json, cl.start_sample, cl.end_sample, cl.sample_count, "
                "cl.audio_status, cl.layer, t.content AS text_content, s.score "
                "FROM clips cl "
                "LEFT JOIN clip_texts t ON t.id = cl.active_text_id "
                "LEFT JOIN clip_scores s ON s.clip_id = cl.id AND s.reference_revision = ? "
                "WHERE cl.episode_id=? AND cl.archived=0 AND cl.id!=? "
                "AND cl.end_sample >= ? AND cl.start_sample <= ? "
                "ORDER BY cl.start_sample",
                (rev, c["episode_id"], clip_id, lo, hi),
            ).fetchall()

        items: list[dict[str, Any]] = []
        for r in rows:
            s0 = int(r["start_sample"])
            s1 = int(r["end_sample"])
            pos = "prev" if s1 <= int(c["start_sample"]) + round(0.1 * sr) else "next"
            items.append({
                "id": r["id"],
                "position": pos,
                "spans": json.loads(r["spans_json"]),
                "start_sample": s0,
                "end_sample": s1,
                "start_sec": round(s0 / sr, 3),
                "end_sec": round(s1 / sr, 3),
                "duration": round(int(r["sample_count"]) / sr, 2),
                "score": float(r["score"]) if r["score"] is not None else None,
                "status": r["audio_status"],
                "layer": r["layer"],
                "text": (r["text_content"] or "").strip(),
            })
        return items

    # ---------- 审核、台词与声纹评分 ----------

    def set_review(self, clip_id: str, status: str, overlap: bool = False, note: str = "") -> dict[str, Any]:
        if status not in VALID_STATUSES:
            raise ValidationError("审核状态无效")
        now_str = utc_now()
        with self.db.write() as con:
            self._require_active(con, clip_id)
            con.execute(
                "UPDATE clips SET audio_status=?, overlap=?, note=?, reviewed_at=?, updated_at=? WHERE id=?",
                (status, int(overlap), note, now_str, now_str, clip_id),
            )
        return self.get_clip(clip_id)

    def batch_set_review(self, clip_ids: list[str], status: str) -> int:
        if status not in VALID_STATUSES:
            raise ValidationError("审核状态无效")
        uniq = list(dict.fromkeys(cid for cid in clip_ids if cid))
        if not uniq:
            return 0
        now_str = utc_now()
        updated = 0
        with self.db.write() as con:
            for i in range(0, len(uniq), 500):
                chunk = uniq[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                cur = con.execute(
                    f"UPDATE clips SET audio_status=?, reviewed_at=?, updated_at=? WHERE archived=0 AND id IN ({ph})",
                    [status, now_str, now_str, *chunk],
                )
                updated += cur.rowcount
        return updated

    def batch_review_by_score(
        self,
        max_score: float,
        target_status: str = "reject",
        episode_id: str | None = None,
        only_status: str = "pending",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if target_status not in VALID_STATUSES:
            raise ValidationError("目标审核状态无效")
        if only_status not in ("pending", "hold"):
            raise ValidationError("仅允许对“待审”或“暂存”执行按阈值批量处理，以防误伤已保留片段")
        if not (-1.0 <= max_score <= 1.0):
            raise ValidationError("相似度阈值必须在 -1.0 到 1.0 之间")

        with self.db.read() as con:
            rev = self._ref_revision_in(con)
            sql = (
                "SELECT c.id FROM clips c "
                "JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ? "
                "WHERE c.archived = 0 AND c.audio_status = ? AND s.score < ?"
            )
            params: list[Any] = [rev, only_status, float(max_score)]
            if episode_id:
                sql += " AND c.episode_id = ?"
                params.append(episode_id)
            cids = [r["id"] for r in con.execute(sql, params).fetchall()]

        updated = 0 if dry_run else self.batch_set_review(cids, target_status)
        return {
            "matched": len(cids),
            "updated": updated,
            "max_score": float(max_score),
            "status": target_status,
            "only_status": only_status,
            "episode_id": episode_id,
            "reference_revision": rev,
            "dry_run": bool(dry_run),
        }

    def confirm_text_and_review(self, clip_id: str, content: str, status: str = "keep") -> dict[str, Any]:
        if status not in VALID_STATUSES:
            raise ValidationError("审核状态无效")
        clean_content = content.strip()
        if not clean_content:
            raise ValidationError("确认台词内容不能为空")
        now_str = utc_now()
        with self.db.write() as con:
            self._require_active(con, clip_id)
            tid = new_id()
            con.execute(
                "INSERT INTO clip_texts(id, clip_id, content, status, source, created_at) "
                "VALUES(?, ?, ?, 'human_confirmed', 'human', ?)",
                (tid, clip_id, clean_content, now_str),
            )
            con.execute(
                "UPDATE clips SET active_text_id=?, audio_status=?, reviewed_at=?, updated_at=? WHERE id=?",
                (tid, status, now_str, now_str, clip_id),
            )
        return self.get_clip(clip_id)

    def save_human_text(self, clip_id: str, content: str, status: str = "human_edited") -> dict[str, Any]:
        if status not in ("human_edited", "human_confirmed"):
            raise ValidationError("人工台词状态无效")
        now_str = utc_now()
        with self.db.write() as con:
            self._require_active(con, clip_id)
            tid = new_id()
            con.execute(
                "INSERT INTO clip_texts(id, clip_id, content, status, source, created_at) VALUES(?, ?, ?, ?, 'human', ?)",
                (tid, clip_id, content, status, now_str),
            )
            con.execute("UPDATE clips SET active_text_id=?, updated_at=? WHERE id=?", (tid, now_str, clip_id))
        return self.get_clip(clip_id)

    def add_machine_text(self, clip_id: str, content: str, segments: list, checks: list) -> None:
        now_str = utc_now()
        with self.db.write() as con:
            c = con.execute("SELECT active_text_id FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not c:
                return
            active = (
                con.execute("SELECT status, source FROM clip_texts WHERE id=?", (c["active_text_id"],)).fetchone()
                if c["active_text_id"]
                else None
            )
            protected = active and (
                active["source"] == "human"
                or active["status"] in ("human_edited", "human_confirmed", "subtitle_draft")
            )
            tid = new_id()
            con.execute(
                "INSERT INTO clip_texts(id, clip_id, content, status, source, segments_json, checks_json, created_at) "
                "VALUES(?, ?, ?, 'machine_draft', 'whisper', ?, ?, ?)",
                (tid, clip_id, content, to_json(segments), to_json(checks), now_str),
            )
            if not protected:
                con.execute("UPDATE clips SET active_text_id=?, updated_at=? WHERE id=?", (tid, now_str, clip_id))

    def add_subtitle_text(self, clip_id: str, content: str, segments: list, checks: list) -> bool:
        now_str = utc_now()
        with self.db.write() as con:
            c = con.execute("SELECT active_text_id FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not c:
                return False
            tid = new_id()
            con.execute(
                "INSERT INTO clip_texts(id, clip_id, content, status, source, segments_json, checks_json, created_at) "
                "VALUES(?, ?, ?, 'subtitle_draft', 'subtitle', ?, ?, ?)",
                (tid, clip_id, content, to_json(segments), to_json(checks), now_str),
            )
            promote = c["active_text_id"] is None
            if promote:
                con.execute("UPDATE clips SET active_text_id=?, updated_at=? WHERE id=?", (tid, now_str, clip_id))
            return promote

    def select_text(self, clip_id: str, text_id: str) -> dict[str, Any]:
        now_str = utc_now()
        with self.db.write() as con:
            self._require_active(con, clip_id)
            row = con.execute("SELECT clip_id FROM clip_texts WHERE id=?", (text_id,)).fetchone()
            if not row or row["clip_id"] != clip_id:
                raise ValidationError("所选文本候选不属于当前片段")
            con.execute("UPDATE clips SET active_text_id=?, updated_at=? WHERE id=?", (text_id, now_str, clip_id))
        return self.get_clip(clip_id)

    def save_score(
        self,
        clip_id: str,
        reference_revision: int,
        spans_hash: str,
        score: float,
        windows: list[dict[str, Any]],
    ) -> None:
        with self.db.write() as con:
            if not con.execute("SELECT 1 FROM clips WHERE id=?", (clip_id,)).fetchone():
                return
            con.execute(
                "INSERT INTO clip_scores(clip_id, reference_revision, spans_hash, score, windows_json, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(clip_id, reference_revision) DO UPDATE SET "
                "spans_hash=excluded.spans_hash, score=excluded.score, windows_json=excluded.windows_json, created_at=excluded.created_at",
                (clip_id, reference_revision, spans_hash, score, to_json(windows), utc_now()),
            )

    def save_purity(self, clip_id: str, purity: dict[str, Any]) -> None:
        with self.db.write() as con:
            con.execute("UPDATE clips SET purity_json=? WHERE id=?", (to_json(purity), clip_id))

    # ---------- 重复组与导出快照 ----------

    def add_duplicate_group(self, clip_ids: list[str]) -> dict[str, Any]:
        unique_ids = list(dict.fromkeys(clip_ids))
        if len(unique_ids) < 2:
            raise ValidationError("至少需要选择两个片段标记为重复组")
        with self.db.write() as con:
            for cid in unique_ids:
                if not con.execute("SELECT 1 FROM clips WHERE id=?", (cid,)).fetchone():
                    raise NotFoundError(f"未找到片段：{cid}")
            did = new_id()
            con.execute(
                "INSERT INTO duplicates(id, clip_ids_json, created_at) VALUES(?, ?, ?)",
                (did, to_json(unique_ids), utc_now()),
            )
            return {"id": did, "clip_ids": unique_ids}

    def build_export_snapshot(self, options: dict[str, Any]) -> dict[str, Any]:
        with self.db.read() as con:
            rev = self._ref_revision_in(con)
            episodes_by_id = {
                r["id"]: dict(r) for r in con.execute("SELECT * FROM episodes").fetchall()
            }
            c_rows = con.execute("SELECT * FROM clips WHERE archived=0 ORDER BY created_at, id").fetchall()
            items = []
            for c in c_rows:
                ep = episodes_by_id.get(c["episode_id"])
                hydrated = self._hydrate_clip(con, c, ref_rev=rev, episode_row=ep)
                items.append({
                    "clip_id": c["id"],
                    "episode_id": c["episode_id"],
                    "episode": ep,
                    "clip": hydrated,
                })
            duplicates = [
                {"id": r["id"], "clip_ids": json.loads(r["clip_ids_json"])}
                for r in con.execute("SELECT * FROM duplicates ORDER BY created_at, id")
            ]
            return {
                "created_at": utc_now(),
                "reference_revision": rev,
                "options": options,
                "items": items,
                "duplicates": duplicates,
            }
