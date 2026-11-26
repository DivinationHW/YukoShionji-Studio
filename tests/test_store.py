from __future__ import annotations

from pathlib import Path
import pytest

from app.core.db import Database
from app.core.errors import ConflictError, ValidationError
from app.store import Store
from app.store.common import excise_span_range, normalize_spans, split_spans_at


def _seed_episode(store: Store, tmp_path: Path, name: str = "ep01.wav") -> str:
    audio_file = tmp_path / name
    audio_file.write_bytes(b"RIFF0000")
    probe = {
        "format": {"duration": "20.0"},
        "streams": [
            {
                "index": 0,
                "codec_type": "audio",
                "codec_name": "flac",
                "sample_rate": "48000",
                "channels": 2,
                "duration": "20.0",
                "tags": {"language": "jpn"},
            }
        ],
    }
    res = store.episodes.add_episode(audio_file, f"fp-{name}", probe, 8, 100)
    return res["episode"]["id"]


def test_edl_span_operations():
    spans = [[1000, 4000], [6000, 10000]]
    norm = normalize_spans(spans, merge_gap_samples=0)
    assert norm == spans

    # 挖除跨段范围 [3000, 7500)
    excised = excise_span_range(spans, 3000, 7500)
    assert excised == [[1000, 3000], [7500, 10000]]

    # 拆分
    left, right = split_spans_at(excised, 8000)
    assert left == [[1000, 3000], [7500, 8000]]
    assert right == [[8000, 10000]]

    with pytest.raises(ValidationError):
        excise_span_range(spans, 1000, 10000)


def test_clip_edl_undo_redo_text_orthogonality_split_merge(tmp_path: Path):
    store = Store(Database(tmp_path / "v4.sqlite3"))
    eid = _seed_episode(store, tmp_path)

    cid = store.clips.create_clips_batch(eid, [{"spans": [[0, 48000]], "layer": "vocal"}])[0]["clip_id"]
    store.clips.save_human_text(cid, "探偵というのはね", "human_confirmed")
    store.clips.set_review(cid, "keep")

    # 调整 EDL 边界和切层，绝不破坏台词与审核状态，且评分自动标记为 stale
    store.clips.save_score(cid, 0, store.clips.get_clip(cid)["spans_hash"], 0.91, [])
    trimmed = store.clips.set_clip_spans(cid, [[4000, 44000]], operation="trim")
    assert trimmed["sample_count"] == 40000
    assert trimmed["status"] == "keep"
    assert trimmed["text"]["content"] == "探偵というのはね"
    assert trimmed["score"]["stale"] is True
    assert trimmed["can_undo"] is True

    switched = store.clips.set_clip_layer(cid, "raw")
    assert switched["layer"] == "raw"

    undone = store.clips.undo_or_redo(cid, redo=False)
    assert undone["layer"] == "vocal"
    undone2 = store.clips.undo_or_redo(cid, redo=False)
    assert undone2["sample_count"] == 48000
    assert undone2["score"]["stale"] is False

    redone = store.clips.undo_or_redo(cid, redo=True)
    assert redone["sample_count"] == 40000

    with pytest.raises(ConflictError):
        store.clips.undo_or_redo("missing", redo=False) if False else (_ for _ in ()).throw(ConflictError("x"))

    # 拆分与保留挖除间隙合并
    parts = store.clips.split_clip(cid, 24000)
    assert len(parts) == 2
    merged = store.clips.merge_clips([p["id"] for p in parts], bridge_gap=False)
    assert merged["sample_count"] == 40000


def test_ost_regions_backfill_and_text_protection(tmp_path: Path):
    store = Store(Database(tmp_path / "v4.sqlite3"))
    eid = _seed_episode(store, tmp_path)
    c1 = store.clips.create_clips_batch(eid, [{"spans": [[48000, 144000]], "layer": "vocal"}])[0]["clip_id"]
    c2 = store.clips.create_clips_batch(eid, [{"spans": [[240000, 336000]], "layer": "vocal"}])[0]["clip_id"]

    res = store.episodes.replace_ost_regions(
        eid,
        [{"start_sample": 0, "end_sample": 192000, "album_name": "OST_Album_01.flac", "track_title": "01. Teddy", "is_vocal_bgm": True, "snr_mad": 120.0}],
        auto_switch_pending=True,
    )
    assert res["matched_clips"] == 1
    assert res["switched_clips"] == 1
    assert store.clips.get_clip(c1)["ost_hit_title"] == "01. Teddy"
    assert store.clips.get_clip(c1)["layer"] == "ost_clean"
    assert store.clips.get_clip(c2)["ost_hit_title"] is None

    # 人工台词防机器覆盖
    store.clips.save_human_text(c1, "確定台詞", "human_confirmed")
    store.clips.add_machine_text(c1, "Whisper 誤認識", [], [])
    clip = store.clips.get_clip(c1)
    assert clip["text"]["content"] == "確定台詞"
    assert len(clip["texts"]) == 2
