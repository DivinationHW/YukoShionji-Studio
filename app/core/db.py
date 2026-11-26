from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_V4 = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id              TEXT PRIMARY KEY,
    path            TEXT NOT NULL,
    name            TEXT NOT NULL,
    fingerprint     TEXT NOT NULL UNIQUE,
    size            INTEGER NOT NULL,
    mtime_ns        INTEGER NOT NULL,
    duration        REAL NOT NULL,
    has_video       INTEGER NOT NULL DEFAULT 0,
    video_start_sec REAL NOT NULL DEFAULT 0.0,
    audio_track     INTEGER NOT NULL,
    audio_sr        INTEGER NOT NULL DEFAULT 48000,
    audio_channels  INTEGER NOT NULL DEFAULT 2,
    audio_start_sec REAL NOT NULL DEFAULT 0.0,
    tracks_json     TEXT NOT NULL DEFAULT '[]',
    track_confirmed INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ost_regions (
    id              TEXT PRIMARY KEY,
    episode_id      TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    start_sample    INTEGER NOT NULL,
    end_sample      INTEGER NOT NULL,
    album_name      TEXT NOT NULL,
    track_title     TEXT NOT NULL,
    is_vocal_bgm    INTEGER NOT NULL DEFAULT 0,
    snr_mad         REAL NOT NULL DEFAULT 0.0,
    suppression_db  REAL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clips (
    id               TEXT PRIMARY KEY,
    episode_id       TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    spans_json       TEXT NOT NULL,
    start_sample     INTEGER NOT NULL,
    end_sample       INTEGER NOT NULL,
    sample_count     INTEGER NOT NULL,
    layer            TEXT NOT NULL DEFAULT 'vocal',
    override_path    TEXT,
    override_op      TEXT,
    boundary_warning INTEGER NOT NULL DEFAULT 0,
    purity_json      TEXT,
    ost_hit_title    TEXT,
    audio_status     TEXT NOT NULL DEFAULT 'pending',
    overlap          INTEGER NOT NULL DEFAULT 0,
    note             TEXT NOT NULL DEFAULT '',
    reviewed_at      TEXT,
    active_text_id   TEXT,
    edit_cursor      INTEGER NOT NULL DEFAULT 0,
    archived         INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clip_edits (
    clip_id       TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    position      INTEGER NOT NULL,
    operation     TEXT NOT NULL,
    spans_json    TEXT NOT NULL,
    layer         TEXT NOT NULL,
    override_path TEXT,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (clip_id, position)
);

CREATE TABLE IF NOT EXISTS clip_texts (
    id            TEXT PRIMARY KEY,
    clip_id       TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    content       TEXT NOT NULL,
    status        TEXT NOT NULL,
    source        TEXT NOT NULL,
    segments_json TEXT NOT NULL DEFAULT '[]',
    checks_json   TEXT NOT NULL DEFAULT '[]',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clip_scores (
    clip_id            TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    reference_revision INTEGER NOT NULL,
    spans_hash         TEXT NOT NULL,
    score              REAL NOT NULL,
    windows_json       TEXT NOT NULL DEFAULT '[]',
    created_at         TEXT NOT NULL,
    PRIMARY KEY (clip_id, reference_revision)
);

CREATE TABLE IF NOT EXISTS references_library (
    id          TEXT PRIMARY KEY,
    path        TEXT NOT NULL,
    name        TEXT NOT NULL,
    fingerprint TEXT NOT NULL UNIQUE,
    enabled     INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS duplicates (
    id            TEXT PRIMARY KEY,
    clip_ids_json TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS exports (
    id            TEXT PRIMARY KEY,
    status        TEXT NOT NULL,
    options_json  TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    directory     TEXT NOT NULL DEFAULT '',
    report_json   TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    resource_id  TEXT NOT NULL,
    clip_id      TEXT,
    queue        TEXT NOT NULL DEFAULT 'cpu',
    priority     INTEGER NOT NULL DEFAULT 100,
    dedupe_key   TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status       TEXT NOT NULL DEFAULT 'queued',
    progress     REAL NOT NULL DEFAULT 0,
    message      TEXT NOT NULL DEFAULT '',
    error        TEXT,
    result_json  TEXT,
    device       TEXT,
    created_at   TEXT NOT NULL,
    finished_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_episodes_fp ON episodes(fingerprint);
CREATE INDEX IF NOT EXISTS idx_ost_regions_ep ON ost_regions(episode_id, start_sample, end_sample);
CREATE INDEX IF NOT EXISTS idx_clips_ep_range ON clips(episode_id, archived, start_sample, end_sample);
CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(archived, audio_status);
CREATE INDEX IF NOT EXISTS idx_clips_ost ON clips(archived, ost_hit_title);
CREATE INDEX IF NOT EXISTS idx_texts_clip ON clip_texts(clip_id, created_at);
CREATE INDEX IF NOT EXISTS idx_scores_rev_score ON clip_scores(reference_revision, score DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_active_dedupe ON jobs(dedupe_key)
    WHERE dedupe_key IS NOT NULL AND status IN ('queued', 'running');
CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs(status, queue, priority, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_clip ON jobs(kind, clip_id, created_at DESC);

INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', '4');
INSERT OR IGNORE INTO meta(key, value) VALUES ('reference_revision', '0');
"""

BUSINESS_TABLES = (
    "duplicates",
    "exports",
    "jobs",
    "clip_scores",
    "clip_texts",
    "clip_edits",
    "clips",
    "ost_regions",
    "episodes",
    "references_library",
)


class Database:
    """V4 SQLite WAL 事务管理器。"""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._raw_connect() as con:
            con.executescript(SCHEMA_V4)
            con.execute("PRAGMA journal_mode=WAL")

    def _raw_connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.path), timeout=30.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=30000")
        return con

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        con = self._raw_connect()
        try:
            yield con
        finally:
            con.close()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        con = self._raw_connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()
