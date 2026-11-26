from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.db import Database
from ..core.errors import NotFoundError, ValidationError
from .common import new_id, to_json, utc_now


class EpisodesRepository:
    """V4 整集素材、音轨与 OST 无损区间仓储。"""

    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _format_episode(con, row) -> dict[str, Any]:
        d = dict(row)
        d["has_video"] = bool(d["has_video"])
        d["track_confirmed"] = bool(d["track_confirmed"])
        d["tracks"] = json.loads(d.pop("tracks_json") or "[]")
        d["available"] = Path(d["path"]).is_file()
        d["clip_count"] = con.execute(
            "SELECT COUNT(*) FROM clips WHERE episode_id=? AND archived=0",
            (d["id"],),
        ).fetchone()[0]
        d["ost_region_count"] = con.execute(
            "SELECT COUNT(*) FROM ost_regions WHERE episode_id=?",
            (d["id"],),
        ).fetchone()[0]
        return d

    def add_episode(self, path: str | Path, fingerprint: str, probe: dict[str, Any], size: int, mtime_ns: int) -> dict[str, Any]:
        streams = probe.get("streams", [])
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
        if not audio_streams:
            raise ValidationError("文件中未找到可解码的音频轨道")

        v_stream = next(
            (s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")),
            None,
        )
        has_video = v_stream is not None
        video_start_sec = float((v_stream or {}).get("start_time") or 0.0)
        fmt_duration = float(probe.get("format", {}).get("duration") or 0.0)

        preferred = sorted(
            audio_streams,
            key=lambda s: (
                0 if str((s.get("tags") or {}).get("language", "")).lower() in ("ja", "jpn") and s.get("codec_name") == "flac"
                else 1 if str((s.get("tags") or {}).get("language", "")).lower() in ("ja", "jpn")
                else 2
            ),
        )
        def_s = preferred[0]
        def_track = int(def_s["index"])
        def_sr = int(def_s.get("sample_rate") or 48000)
        def_ch = int(def_s.get("channels") or 2)
        def_start = float(def_s.get("start_time") or 0.0)

        tracks_list = [
            {
                "stream_index": int(s["index"]),
                "codec": s.get("codec_name") or "unknown",
                "language": (s.get("tags") or {}).get("language"),
                "sample_rate": int(s.get("sample_rate") or 48000),
                "channels": int(s.get("channels") or 2),
                "duration": float(s.get("duration") or fmt_duration),
                "start_time": float(s.get("start_time") or 0.0),
            }
            for s in audio_streams
        ]

        with self.db.write() as con:
            existing = con.execute("SELECT * FROM episodes WHERE fingerprint=?", (fingerprint,)).fetchone()
            if existing:
                return {"episode": self._format_episode(con, existing), "duplicate": True}

            ep_id = new_id()
            con.execute(
                "INSERT INTO episodes(id, path, name, fingerprint, size, mtime_ns, duration, "
                "has_video, video_start_sec, audio_track, audio_sr, audio_channels, audio_start_sec, "
                "tracks_json, track_confirmed, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (
                    ep_id,
                    str(Path(path).resolve()),
                    Path(path).name,
                    fingerprint,
                    size,
                    mtime_ns,
                    fmt_duration,
                    int(has_video),
                    video_start_sec,
                    def_track,
                    def_sr,
                    def_ch,
                    def_start,
                    to_json(tracks_list),
                    utc_now(),
                ),
            )
            row = con.execute("SELECT * FROM episodes WHERE id=?", (ep_id,)).fetchone()
            return {"episode": self._format_episode(con, row), "duplicate": False}

    def list_episodes(self) -> list[dict[str, Any]]:
        with self.db.read() as con:
            rows = con.execute("SELECT * FROM episodes ORDER BY name, created_at, id").fetchall()
            if not rows:
                return []
            clip_counts = dict(
                con.execute("SELECT episode_id, COUNT(*) FROM clips WHERE archived=0 GROUP BY episode_id").fetchall()
            )
            ost_counts = dict(
                con.execute("SELECT episode_id, COUNT(*) FROM ost_regions GROUP BY episode_id").fetchall()
            )
            result: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                eid = d["id"]
                d["has_video"] = bool(d["has_video"])
                d["track_confirmed"] = bool(d["track_confirmed"])
                d["tracks"] = json.loads(d.pop("tracks_json") or "[]")
                d["available"] = Path(d["path"]).is_file()
                d["clip_count"] = clip_counts.get(eid, 0)
                d["ost_region_count"] = ost_counts.get(eid, 0)
                result.append(d)
            return result

    def get_episode(self, episode_id: str) -> dict[str, Any]:
        with self.db.read() as con:
            row = con.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
            if not row:
                raise NotFoundError(f"未找到整集素材：{episode_id}")
            return self._format_episode(con, row)

    def confirm_track(self, episode_id: str, track_index: int) -> dict[str, Any]:
        with self.db.write() as con:
            row = con.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
            if not row:
                raise NotFoundError(f"未找到整集素材：{episode_id}")
            tracks = json.loads(row["tracks_json"] or "[]")
            matched = next((t for t in tracks if int(t["stream_index"]) == int(track_index)), None)
            if not matched:
                raise ValidationError("所选音轨索引不存在")
            con.execute(
                "UPDATE episodes SET audio_track=?, audio_sr=?, audio_channels=?, audio_start_sec=?, track_confirmed=1 WHERE id=?",
                (
                    int(track_index),
                    int(matched.get("sample_rate") or 48000),
                    int(matched.get("channels") or 2),
                    float(matched.get("start_time") or 0.0),
                    episode_id,
                ),
            )
            updated = con.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
            return self._format_episode(con, updated)

    # ---------- OST 命中区间管理 ----------

    def replace_ost_regions(
        self,
        episode_id: str,
        regions: list[dict[str, Any]],
        auto_switch_pending: bool = False,
    ) -> dict[str, Any]:
        """替换整集 OST 识别区间，并自动回填本集所有片段的 ost_hit_title。"""
        now_str = utc_now()
        with self.db.write() as con:
            ep = con.execute("SELECT id, audio_sr FROM episodes WHERE id=?", (episode_id,)).fetchone()
            if not ep:
                raise NotFoundError(f"未找到整集素材：{episode_id}")
            con.execute("DELETE FROM ost_regions WHERE episode_id=?", (episode_id,))
            inserted: list[dict[str, Any]] = []
            for reg in regions:
                rid = new_id()
                s0 = int(reg["start_sample"])
                s1 = int(reg["end_sample"])
                con.execute(
                    "INSERT INTO ost_regions(id, episode_id, start_sample, end_sample, album_name, track_title, "
                    "is_vocal_bgm, snr_mad, suppression_db, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rid,
                        episode_id,
                        s0,
                        s1,
                        str(reg.get("album_name") or ""),
                        str(reg.get("track_title") or ""),
                        int(bool(reg.get("is_vocal_bgm"))),
                        float(reg.get("snr_mad") or 0.0),
                        float(reg["suppression_db"]) if reg.get("suppression_db") is not None else None,
                        now_str,
                    ),
                )
                inserted.append({
                    "id": rid,
                    "start_sample": s0,
                    "end_sample": s1,
                    "track_title": str(reg.get("track_title") or ""),
                    "is_vocal_bgm": bool(reg.get("is_vocal_bgm")),
                })

            # 回填本集片段的 OST 命中标注
            clip_rows = con.execute(
                "SELECT id, start_sample, end_sample, spans_json, layer, audio_status FROM clips "
                "WHERE episode_id=? AND archived=0",
                (episode_id,),
            ).fetchall()
            matched_clips = 0
            switched_clips = 0
            for cr in clip_rows:
                spans = json.loads(cr["spans_json"])
                best_title: str | None = None
                best_score = -1.0
                for ir in inserted:
                    ov = 0
                    for a, b in spans:
                        left = max(int(a), ir["start_sample"])
                        right = min(int(b), ir["end_sample"])
                        if right > left:
                            ov += right - left
                    if ov > 0:
                        # 含人声曲目略优先标注，其次按重叠采样数排序
                        rank = ov * (1.5 if ir["is_vocal_bgm"] else 1.0)
                        if rank > best_score:
                            best_score = rank
                            best_title = ir["track_title"]
                con.execute(
                    "UPDATE clips SET ost_hit_title=? WHERE id=?",
                    (best_title, cr["id"]),
                )
                if best_title:
                    matched_clips += 1
                    if auto_switch_pending and cr["audio_status"] in ("pending", "hold") and cr["layer"] != "override":
                        if cr["layer"] != "ost_clean":
                            con.execute(
                                "UPDATE clips SET layer='ost_clean', updated_at=? WHERE id=?",
                                (now_str, cr["id"]),
                            )
                            switched_clips += 1

        return {
            "episode_id": episode_id,
            "region_count": len(inserted),
            "matched_clips": matched_clips,
            "switched_clips": switched_clips,
        }

    def list_ost_regions(self, episode_id: str) -> list[dict[str, Any]]:
        with self.db.read() as con:
            ep = con.execute("SELECT audio_sr FROM episodes WHERE id=?", (episode_id,)).fetchone()
            if not ep:
                raise NotFoundError(f"未找到整集素材：{episode_id}")
            sr = float(ep["audio_sr"] or 48000)
            rows = con.execute(
                "SELECT * FROM ost_regions WHERE episode_id=? ORDER BY start_sample",
                (episode_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["is_vocal_bgm"] = bool(d["is_vocal_bgm"])
                d["start_sec"] = round(d["start_sample"] / sr, 3)
                d["end_sec"] = round(d["end_sample"] / sr, 3)
                out.append(d)
            return out
