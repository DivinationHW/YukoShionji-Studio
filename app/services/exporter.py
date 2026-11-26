from __future__ import annotations

import csv
import json
import os
import random
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Iterable
from uuid import uuid4

from ..media.edl_stream import render_export_wav
from ..media.episode_assets import ensure_raw_master, episode_asset_paths
from ..store import Store
from ..store.common import to_json, utc_now

SEED = 42


class UnionFind:
    def __init__(self, keys: Iterable[str] = ()):
        self.parent = {k: k for k in keys}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, items: list[str]) -> None:
        roots = sorted({self.find(x) for x in items})
        for r in roots[1:]:
            self.parent[r] = roots[0]

    def groups(self) -> dict[str, list[str]]:
        res: dict[str, list[str]] = {}
        for k in sorted(self.parent):
            res.setdefault(self.find(k), []).append(k)
        return res


def _resolve_export_master(
    clip: dict[str, Any],
    episode: dict[str, Any],
    episodes_root: Path,
    cancel: threading.Event | None = None,
) -> tuple[Path | None, list[list[int]] | None, str]:
    """解析导出用的母版路径与切片方案，返回 (master_path, spans_or_none, err_reason)。"""
    layer = clip.get("layer") or "vocal"
    paths = episode_asset_paths(episodes_root, episode["fingerprint"])

    if layer == "override":
        ov = clip.get("override_path")
        if ov and Path(ov).is_file():
            return Path(ov), None, ""
        return None, None, "单句特调补丁文件缺失"

    if layer == "ost_clean" and paths["ost_clean"].is_file():
        return paths["ost_clean"], clip["spans"], ""
    if layer in ("ost_clean", "vocal") and paths["vocal"].is_file():
        return paths["vocal"], clip["spans"], ""
    if paths["raw"].is_file():
        return paths["raw"], clip["spans"], ""
    if Path(episode["path"]).is_file():
        raw_p = ensure_raw_master(
            episode["path"],
            episode["fingerprint"],
            int(episode["audio_track"]),
            episodes_root,
            cancel=cancel,
        )
        return raw_p, clip["spans"], ""
    return None, None, "原始素材与整集母版均不存在"


def _check_exclusion(
    item: dict[str, Any],
    audio_only: bool,
    include_purified: bool,
    episodes_root: Path,
) -> tuple[str, str] | None:
    clip = item["clip"]
    ep = item["episode"]
    if clip["status"] != "keep":
        return "audio_not_kept", "音频尚未标记为保留"
    layer = clip.get("layer") or "vocal"
    is_purified = layer in ("vocal", "ost_clean", "override")
    if not include_purified and is_purified:
        return "purified_excluded", "已按导出选项跳过 AI/OST 提纯样本（仅导出纯天然原声）"

    paths = episode_asset_paths(episodes_root, ep["fingerprint"])
    if layer == "override":
        ov = clip.get("override_path")
        if not ov or not Path(ov).is_file():
            return "missing_override", "单句特调音频文件不存在"
    elif layer == "ost_clean" and not paths["ost_clean"].is_file() and not paths["vocal"].is_file() and not Path(ep["path"]).is_file():
        return "missing_source", "OST 净声层与原始素材均不存在"
    elif layer == "vocal" and not paths["vocal"].is_file() and not paths["raw"].is_file() and not Path(ep["path"]).is_file():
        return "missing_source", "整集干声与原始素材均不存在"
    elif not paths["raw"].is_file() and not Path(ep["path"]).is_file():
        return "missing_source", "原始素材文件不存在"

    if not audio_only:
        text = clip.get("text")
        if not text or not text.get("content", "").strip():
            return "empty_text", "缺少有效日语台词文本"
    return None


def _assign_group_splits(rows: list[dict[str, Any]], uf: UnionFind) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for r in rows:
        gid = uf.find(r["episode_id"])
        r["group_id"] = gid
        counts[gid] = counts.get(gid, 0) + 1

    ordered = sorted(counts)
    random.Random(SEED).shuffle(ordered)
    val_groups: set[str] = set()

    if len(ordered) > 1:
        target = len(rows) * 0.1
        first = min(ordered, key=lambda g: abs(counts[g] - target))
        val_groups.add(first)
        acc = counts[first]
        for g in ordered:
            if g not in val_groups and len(val_groups) < len(ordered) - 1:
                if abs(acc + counts[g] - target) < abs(acc - target):
                    val_groups.add(g)
                    acc += counts[g]

    for r in rows:
        r["split"] = "validation" if r["group_id"] in val_groups else "train"

    members = uf.groups()
    return [
        {
            "group_id": g,
            "episode_ids": members.get(g, [g]),
            "count": counts[g],
            "split": "validation" if g in val_groups else "train",
        }
        for g in sorted(counts)
    ]


def create_export_record(store: Store, options: dict[str, Any]) -> dict[str, Any]:
    snapshot = store.clips.build_export_snapshot(options)
    export_id = uuid4().hex
    now_str = utc_now()
    with store.db.write() as con:
        con.execute(
            "INSERT INTO exports(id, status, options_json, snapshot_json, directory, created_at) "
            "VALUES(?, 'queued', ?, ?, '', ?)",
            (export_id, to_json(options), to_json(snapshot), now_str),
        )
    return {"id": export_id, "status": "queued", "options": options, "directory": "", "report": None, "created_at": now_str}


def list_export_records(store: Store) -> list[dict[str, Any]]:
    with store.db.read() as con:
        rows = con.execute(
            "SELECT id, status, options_json, directory, report_json, created_at FROM exports ORDER BY created_at DESC"
        ).fetchall()
        return [
            {
                "id": r["id"],
                "status": r["status"],
                "options": json.loads(r["options_json"]),
                "directory": r["directory"],
                "report": json.loads(r["report_json"]) if r["report_json"] else None,
                "created_at": r["created_at"],
            }
            for r in rows
        ]


def compute_corpus_analytics(store: Store) -> dict[str, Any]:
    """实时统计 V4 保留池句长结构、图层面比例、日语韵律分布与分集防泄露预览。"""
    with store.db.read() as con:
        rev = store.reference_revision()
        episodes = {
            r["id"]: {"id": r["id"], "name": r["name"], "track_confirmed": bool(r["track_confirmed"])}
            for r in con.execute("SELECT id, name, track_confirmed FROM episodes ORDER BY name, id")
        }
        dup_rows = [json.loads(r["clip_ids_json"]) for r in con.execute("SELECT clip_ids_json FROM duplicates")]

        all_rows = con.execute(
            "SELECT c.id AS clip_id, c.episode_id, c.audio_status, c.overlap, c.layer, c.ost_hit_title, "
            "(c.sample_count * 1.0 / ep.audio_sr) AS duration, "
            "t.content AS text_content, s.score AS score "
            "FROM clips c "
            "JOIN episodes ep ON ep.id = c.episode_id "
            "LEFT JOIN clip_texts t ON t.id = c.active_text_id "
            "LEFT JOIN clip_scores s ON s.clip_id = c.id AND s.reference_revision = ? "
            "WHERE c.archived = 0",
            (rev,),
        ).fetchall()

    kept = [r for r in all_rows if r["audio_status"] == "keep"]
    hold_rows = [r for r in all_rows if r["audio_status"] == "hold"]
    pending = [r for r in all_rows if r["audio_status"] == "pending"]
    eps_with_clips = {r["episode_id"] for r in all_rows}
    unprocessed_episodes = sum(1 for eid in episodes if eid not in eps_with_clips)

    buckets = [
        {"key": "very_short", "label": "< 1.5s 短促语气", "min": 0.0, "max": 1.5, "count": 0, "duration": 0.0},
        {"key": "short", "label": "1.5–3.5s 短句", "min": 1.5, "max": 3.5, "count": 0, "duration": 0.0},
        {"key": "medium", "label": "3.5–7.0s 主力句", "min": 3.5, "max": 7.0, "count": 0, "duration": 0.0},
        {"key": "long", "label": "7.0–12.0s 长句", "min": 7.0, "max": 12.0, "count": 0, "duration": 0.0},
        {"key": "very_long", "label": "> 12.0s 超长句", "min": 12.0, "max": 9999.0, "count": 0, "duration": 0.0},
    ]

    questions = exclamations = statements = 0
    char_sum = char_dur_sum = 0.0
    for r in kept:
        dur = float(r["duration"])
        for b in buckets:
            if b["min"] <= dur < b["max"]:
                b["count"] += 1
                b["duration"] += dur
                break
        txt = (r["text_content"] or "").strip()
        if txt:
            clean_chars = sum(1 for ch in txt if not ch.isspace() and ch not in "。、！？!?…・「」『』（）()")
            if clean_chars > 0 and dur > 0.2:
                char_sum += clean_chars
                char_dur_sum += dur
            if "？" in txt or "?" in txt:
                questions += 1
            elif "！" in txt or "!" in txt:
                exclamations += 1
            else:
                statements += 1

    for b in buckets:
        b["duration"] = round(b["duration"], 2)

    clip_to_ep = {r["clip_id"]: r["episode_id"] for r in kept}
    uf = UnionFind(clip_to_ep.values())
    for cids in dup_rows:
        eids = [clip_to_ep[cid] for cid in cids if cid in clip_to_ep]
        if len(eids) >= 2:
            uf.union(eids)

    preview_rows = [{"clip_id": r["clip_id"], "episode_id": r["episode_id"], "duration": float(r["duration"])} for r in kept]
    _assign_group_splits(preview_rows, uf) if preview_rows else []

    by_ep: dict[str, dict[str, Any]] = {}
    for pr in preview_rows:
        eid = pr["episode_id"]
        entry = by_ep.setdefault(
            eid,
            {
                "episode_id": eid,
                "name": episodes.get(eid, {}).get("name", eid),
                "count": 0,
                "duration": 0.0,
                "split": pr["split"],
            },
        )
        entry["count"] += 1
        entry["duration"] += pr["duration"]

    episode_splits = sorted([{**v, "duration": round(v["duration"], 2)} for v in by_ep.values()], key=lambda x: x["name"])
    total_dur = round(sum(float(r["duration"]) for r in kept), 2)
    overlap_count = sum(1 for r in kept if r["overlap"])
    empty_text_count = sum(1 for r in kept if not (r["text_content"] or "").strip())

    advisories: list[dict[str, str]] = []
    if not kept:
        advisories.append({"level": "info", "text": "保留池当前为空；前往“时间轴听审”按 K 键即可将高纯度干声纳入训练集。"})
    else:
        if total_dur < 300:
            advisories.append({
                "level": "amber",
                "text": f"当前净时长 {round(total_dur / 60, 1)} 分钟；少样本微调建议至少积累 5–15 分钟高纯度干声。",
            })
        else:
            advisories.append({
                "level": "keep",
                "text": f"有效净时长已达 {round(total_dur / 60, 1)} 分钟，满足高质量声学模型训练基线。",
            })
        if buckets[0]["count"] / len(kept) > 0.42 and len(kept) >= 10:
            advisories.append({
                "level": "amber",
                "text": "短于 1.5s 的短促语气句占比偏高，建议适当补充 3.5–8s 完整长句以稳定长文本呼吸韵律。",
            })
        if empty_text_count > 0:
            advisories.append({
                "level": "amber",
                "text": f"有 {empty_text_count} 条保留片段尚无台词文本，标准模式导出时会自动排除。",
            })

    high_conf = [r for r in pending if r["score"] is not None and float(r["score"]) >= 0.70]
    sweet_spot = [r for r in high_conf if 1.5 <= float(r["duration"]) <= 10.0]
    natural_kept = sum(1 for r in kept if r["layer"] == "raw")
    purified_kept = len(kept) - natural_kept

    return {
        "kept": {
            "count": len(kept),
            "natural_count": natural_kept,
            "purified_count": purified_kept,
            "ost_clean_count": sum(1 for r in kept if r["layer"] == "ost_clean"),
            "total_duration": total_dur,
            "avg_duration": round(total_dur / len(kept), 2) if kept else 0.0,
            "overlap_count": overlap_count,
            "empty_text_count": empty_text_count,
            "duration_buckets": buckets,
            "prosody": {
                "questions": questions,
                "exclamations": exclamations,
                "statements": statements,
                "avg_chars_per_sec": round(char_sum / char_dur_sum, 2) if char_dur_sum > 0 else 0.0,
            },
            "episode_splits": episode_splits,
            "advisories": advisories,
        },
        "potential": {
            "pending_total": len(pending),
            "hold_total": len(hold_rows),
            "high_conf_count": len(high_conf),
            "high_conf_duration": round(sum(float(r["duration"]) for r in high_conf), 2),
            "sweet_spot_count": len(sweet_spot),
            "sweet_spot_duration": round(sum(float(r["duration"]) for r in sweet_spot), 2),
            "unprocessed_episodes": unprocessed_episodes,
        },
    }


def execute_export(
    store: Store,
    export_id: str,
    exports_root: Path,
    episodes_root: Path,
    cancel: threading.Event | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    with store.db.read() as con:
        rec = con.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
        if not rec:
            raise KeyError(f"未找到导出记录：{export_id}")
        snapshot = json.loads(rec["snapshot_json"])
        options = json.loads(rec["options_json"])

    with store.db.write() as con:
        con.execute("UPDATE exports SET status='running' WHERE id=?", (export_id,))

    exports_root.mkdir(parents=True, exist_ok=True)
    final_dir = exports_root / export_id
    staging_dir = exports_root / f".staging-{export_id}-{uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = staging_dir / "audio"
    audio_dir.mkdir()

    try:
        items = snapshot["items"]
        clip_to_ep = {it["clip_id"]: it["episode_id"] for it in items}
        uf = UnionFind(clip_to_ep.values())
        for dup in snapshot.get("duplicates", []):
            eids = [clip_to_ep[cid] for cid in dup["clip_ids"] if cid in clip_to_ep]
            if len(eids) >= 2:
                uf.union(eids)

        include_purified = bool(options.get("include_purified", True))
        raw_spk = str(options.get("speaker_name") or "shionji_yuko").strip()
        speaker_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_spk) or "shionji_yuko"

        eligible: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        for it in items:
            reason = _check_exclusion(it, bool(options.get("audio_only")), include_purified, episodes_root)
            if reason:
                excluded.append({
                    "clip_id": it["clip_id"],
                    "reason": reason[0],
                    "message": reason[1],
                })
            else:
                eligible.append(it)

        eligible.sort(key=lambda x: (x["episode_id"], x["clip"]["start_sample"], x["clip_id"]))
        pcm_seen: dict[str, dict[str, Any]] = {}
        rows: list[dict[str, Any]] = []
        merged_count = 0

        for idx, item in enumerate(eligible):
            if cancel and cancel.is_set():
                raise RuntimeError("导出任务已取消")
            ep = item["episode"]
            clip = item["clip"]
            master, target_spans, err = _resolve_export_master(clip, ep, episodes_root, cancel=cancel)
            if master is None:
                excluded.append({"clip_id": item["clip_id"], "reason": "missing_source", "message": err})
                continue

            filename = f"{idx + 1:06d}_{clip['id'][:12]}.wav"
            wav_path = audio_dir / filename
            audio_info = render_export_wav(
                master,
                target_spans,
                wav_path,
                options.get("sample_rate", 48000),
                options.get("channels", 1),
                int(options.get("bit_depth", 16)),
                cancel=cancel,
            )

            pcm_hash = audio_info["pcm_sha256"]
            if pcm_hash in pcm_seen:
                canonical = pcm_seen[pcm_hash]
                canonical["aliases"].append({"clip_id": item["clip_id"], "episode_id": item["episode_id"]})
                uf.union([canonical["episode_id"], item["episode_id"]])
                merged_count += 1
                wav_path.unlink(missing_ok=True)
            else:
                layer = clip.get("layer") or "vocal"
                row = {
                    "export_id": export_id,
                    "clip_id": item["clip_id"],
                    "episode_id": item["episode_id"],
                    "episode_name": ep["name"],
                    "layer": layer,
                    "is_purified": layer in ("vocal", "ost_clean", "override"),
                    "spans": clip["spans"],
                    "audio": {"path": f"audio/{filename}", "filename": filename, **audio_info},
                    "text": None if options.get("audio_only") else clip.get("text"),
                    "score": clip["score"]["score"] if clip.get("score") else None,
                    "aliases": [],
                }
                rows.append(row)
                pcm_seen[pcm_hash] = row

            if on_progress:
                on_progress((idx + 1) / max(1, len(eligible)) * 0.9, f"正在按时间轴导出音频 {idx + 1}/{len(eligible)}")

        assignments = _assign_group_splits(rows, uf)
        val_count = sum(1 for r in rows if r["split"] == "validation")
        purified_exported = sum(1 for r in rows if r.get("is_purified"))

        with (staging_dir / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as fp:
            for r in rows:
                fp.write(to_json(r) + "\n")

        with (staging_dir / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=["audio", "text", "text_status", "text_source", "layer", "split", "clip_id", "episode_name", "checksum"],
            )
            writer.writeheader()
            for r in rows:
                t = r["text"] or {}
                writer.writerow({
                    "audio": r["audio"]["path"],
                    "text": t.get("content", ""),
                    "text_status": t.get("status", ""),
                    "text_source": t.get("source", ""),
                    "layer": r["layer"],
                    "split": r["split"],
                    "clip_id": r["clip_id"],
                    "episode_name": r["episode_name"],
                    "checksum": r["audio"]["checksum"],
                })

        if not options.get("audio_only"):
            gpt_all: list[str] = []
            gpt_abs: list[str] = []
            gpt_train: list[str] = []
            gpt_val: list[str] = []
            sbv2_lines: list[str] = []

            sbv2_root = staging_dir / "sbv2" / speaker_name
            sbv2_raw = sbv2_root / "raw"
            sbv2_raw.mkdir(parents=True, exist_ok=True)

            for r in rows:
                clean_txt = re.sub(r"[\r\n|]+", " ", (r["text"] or {}).get("content", "")).strip()
                if not clean_txt:
                    continue
                fname = r["audio"]["filename"]
                rel_line = f"audio/{fname}|{speaker_name}|JA|{clean_txt}"
                abs_wav = (final_dir / "audio" / fname).resolve()
                abs_line = f"{abs_wav}|{speaker_name}|JA|{clean_txt}"
                gpt_all.append(rel_line)
                gpt_abs.append(abs_line)
                if r["split"] == "validation":
                    gpt_val.append(rel_line)
                else:
                    gpt_train.append(rel_line)

                sbv2_lines.append(f"{fname}|{speaker_name}|JP|{clean_txt}")
                src_wav = audio_dir / fname
                dst_wav = sbv2_raw / fname
                try:
                    os.link(src_wav, dst_wav)
                except OSError:
                    shutil.copy2(src_wav, dst_wav)

            (staging_dir / "gptsovits_all.list").write_text("\n".join(gpt_all) + ("\n" if gpt_all else ""), encoding="utf-8")
            (staging_dir / "gptsovits_local_abs.list").write_text("\n".join(gpt_abs) + ("\n" if gpt_abs else ""), encoding="utf-8")
            (staging_dir / "gptsovits_train.list").write_text("\n".join(gpt_train) + ("\n" if gpt_train else ""), encoding="utf-8")
            (staging_dir / "gptsovits_val.list").write_text("\n".join(gpt_val) + ("\n" if gpt_val else ""), encoding="utf-8")
            (sbv2_root / "esd.list").write_text("\n".join(sbv2_lines) + ("\n" if sbv2_lines else ""), encoding="utf-8")

        val_available = len(assignments) > 1
        val_note = (
            "已按整集/重复源连接组接近 90% / 10% 划分训练与验证集，杜绝同集切片泄露。"
            if val_available
            else "独立来源不足两组，全部归入训练集。"
        )
        report = {
            "export_id": export_id,
            "status": "completed",
            "options": options,
            "counts": {
                "snapshot": len(items),
                "exported": len(rows),
                "natural": len(rows) - purified_exported,
                "purified": purified_exported,
                "excluded": len(excluded),
                "merged": merged_count,
                "train": len(rows) - val_count,
                "validation": val_count,
            },
            "validation_available": val_available,
            "validation_note": val_note,
            "group_assignments": assignments,
            "excluded": excluded,
        }
        (staging_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        md_lines = [
            "# YukoShionji v4.0 数据集导出报告",
            "",
            f"- **导出编号**：`{export_id}`",
            f"- **采样率 / 声道 / 位深**：`{options.get('sample_rate')}` / `{options.get('channels')}` / `{options.get('bit_depth')}-bit`",
            f"- **导出片段**：{len(rows)} 条（训练集 {len(rows) - val_count} / 验证集 {val_count}）",
            f"- **重复合并**：{merged_count} 条  |  **未纳入排除**：{len(excluded)} 条",
            "",
            f"> {val_note}",
            "",
        ]
        if excluded:
            md_lines.append("## 排除明细")
            md_lines.extend(f"- `{e['clip_id'][:8]}`：{e['message']} (`{e['reason']}`)" for e in excluded[:200])
        (staging_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        if cancel and cancel.is_set():
            raise RuntimeError("导出任务已取消")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        staging_dir.rename(final_dir)

        with store.db.write() as con:
            con.execute(
                "UPDATE exports SET status='completed', directory=?, report_json=? WHERE id=?",
                (str(final_dir), to_json(report), export_id),
            )
        return report
    except BaseException as exc:
        shutil.rmtree(staging_dir, ignore_errors=True)
        state = "cancelled" if (cancel and cancel.is_set()) else "failed"
        err_report = {"export_id": export_id, "status": state, "error": str(exc)}
        with store.db.write() as con:
            con.execute(
                "UPDATE exports SET status=?, report_json=? WHERE id=? AND status!='completed'",
                (state, to_json(err_report), export_id),
            )
        raise
