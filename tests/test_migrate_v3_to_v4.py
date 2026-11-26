from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import pytest

from app.core.migrate_v3_to_v4 import migrate_v3_to_v4


def test_synthetic_v3_to_v4_migration(tmp_path: Path):
    v3_db = tmp_path / "studio_v3.db"
    ws = tmp_path / "ws"
    (ws / "cache" / "masters").mkdir(parents=True)
    (ws / "cache" / "vocals").mkdir(parents=True)
    (ws / "cache" / "purified").mkdir(parents=True)

    fp = "fp001"
    (ws / "cache" / "masters" / f"{fp}_1.wav").write_bytes(b"RAWWAV")
    (ws / "cache" / "vocals" / f"{fp}_1.wav").write_bytes(b"VOCALWAV")
    (ws / "cache" / "vocals" / f"{fp}_1.sbr.json").write_text("{}", encoding="utf-8")
    custom_wav = ws / "cache" / "purified" / "patch1.wav"
    custom_wav.write_bytes(b"CUSTOMWAV")

    con = sqlite3.connect(str(v3_db))
    con.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE sources (id TEXT PRIMARY KEY, path TEXT NOT NULL, name TEXT NOT NULL, fingerprint TEXT NOT NULL UNIQUE, size INT, mtime_ns INT, duration REAL, has_video INT, selected_track INT, track_confirmed INT, created_at TEXT);
        CREATE TABLE tracks (id TEXT PRIMARY KEY, source_id TEXT, stream_index INT, codec TEXT, language TEXT, sample_rate INT, channels INT, duration REAL, start_time REAL);
        CREATE TABLE clips (id TEXT PRIMARY KEY, source_id TEXT, track_index INT, current_version_id TEXT, history_cursor INT, archived INT, created_at TEXT);
        CREATE TABLE versions (id TEXT PRIMARY KEY, clip_id TEXT, parent_id TEXT, operation TEXT, spans_json TEXT, sample_rate INT, channels INT, sample_count INT, boundary_warning INT, file_path TEXT, checksum TEXT, custom_master_path TEXT, audio_source TEXT, purity_json TEXT, audio_status TEXT, overlap INT, note TEXT, reviewed_at TEXT, active_text_id TEXT, created_at TEXT);
        CREATE TABLE texts (id TEXT PRIMARY KEY, version_id TEXT, content TEXT, status TEXT, source TEXT, segments_json TEXT, checks_json TEXT, created_at TEXT);
        CREATE TABLE scores (version_id TEXT, reference_revision INT, score REAL, windows_json TEXT, created_at TEXT, PRIMARY KEY(version_id, reference_revision));
        CREATE TABLE references_library (id TEXT PRIMARY KEY, path TEXT, name TEXT, fingerprint TEXT, enabled INT, created_at TEXT);
        CREATE TABLE duplicates (id TEXT PRIMARY KEY, clip_ids_json TEXT, created_at TEXT);
        CREATE TABLE exports (id TEXT PRIMARY KEY, status TEXT, options_json TEXT, snapshot_json TEXT, directory TEXT, report_json TEXT, created_at TEXT);
    """)
    con.execute("INSERT INTO meta VALUES ('reference_revision', '2'), ('ui_style', '\"material\"')")
    con.execute("INSERT INTO sources VALUES ('s1', 'ep1.mkv', 'ep1.mkv', ?, 100, 1, 100.0, 1, 1, 1, '2026-01-01Z')", (fp,))
    con.execute("INSERT INTO tracks VALUES ('t1', 's1', 1, 'flac', 'jpn', 48000, 2, 100.0, 0.0)")

    # 片段1：多段拼接 keep
    spans1 = json.dumps([
        {"source_id": "s1", "track_index": 1, "start_sample": 48000, "end_sample": 96000, "sample_rate": 48000},
        {"source_id": "s1", "track_index": 1, "start_sample": 120000, "end_sample": 168000, "sample_rate": 48000},
    ])
    con.execute("INSERT INTO clips VALUES ('c1', 's1', 1, 'v1', 0, 0, '2026-01-01Z')")
    con.execute(
        "INSERT INTO versions VALUES ('v1', 'c1', NULL, 'delete_selection', ?, 48000, 2, 96000, 0, NULL, NULL, NULL, 'vocal', NULL, 'keep', 0, '', '2026-01-02Z', 'tx1', '2026-01-01Z')",
        (spans1,),
    )
    con.execute("INSERT INTO texts VALUES ('tx1', 'v1', 'テスト。', 'human_confirmed', 'human', '[]', '[]', '2026-01-01Z')")
    con.execute("INSERT INTO scores VALUES ('v1', 2, 0.88, '[]', '2026-01-01Z')")

    # 片段2：44.1kHz 单句提纯 keep
    spans2 = json.dumps([
        {"source_id": "s1", "track_index": 1, "start_sample": 0, "end_sample": 88200, "sample_rate": 44100, "origin_sec": 10.0}
    ])
    con.execute("INSERT INTO clips VALUES ('c2', 's1', 1, 'v2', 0, 0, '2026-01-01Z')")
    con.execute(
        "INSERT INTO versions VALUES ('v2', 'c2', NULL, 'purify:bgm_dereverb', ?, 44100, 2, 88200, 0, NULL, NULL, ?, 'custom', NULL, 'keep', 0, '', '2026-01-02Z', NULL, '2026-01-01Z')",
        (spans2, str(custom_wav)),
    )
    con.execute("INSERT INTO references_library VALUES ('r1', 'ref.wav', 'ref.wav', 'rfp1', 1, '2026-01-01Z')")
    con.commit()
    con.close()

    v4_db = ws / "studio_v4.db"
    res = migrate_v3_to_v4(v3_db, v4_db, workspace_dir=ws, link_assets=True)
    assert res["episodes"] == 1
    assert res["clips"] == 2
    assert res["confirmed_texts"] == 1
    assert res["mapped_masters"] == 1
    assert res["mapped_vocals"] == 1
    assert res["mapped_overrides"] == 1
    assert abs(res["keep_duration_sec"] - 4.0) < 0.05

    from app.core.db import Database
    from app.store import Store
    st = Store(Database(v4_db))
    mc1 = st.clips.get_clip("c1")
    assert mc1["spans"] == [[48000, 96000], [120000, 168000]]
    assert mc1["layer"] == "vocal"
    mc2 = st.clips.get_clip("c2")
    assert mc2["spans"] == [[480000, 576000]]
    assert mc2["layer"] == "override"
    assert Path(mc2["override_path"]).is_file()
