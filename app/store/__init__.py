from __future__ import annotations

import json
from typing import Any

from ..config import DEFAULT_SETTINGS
from ..core.db import BUSINESS_TABLES, Database
from .clips import ClipsRepository
from .common import to_json
from .episodes import EpisodesRepository
from .jobs import JobsRepository
from .references import ReferencesRepository


class Store:
    """V4 统一数据仓储门面，按领域组合 Episodes / Clips / References / Jobs 仓储。"""

    def __init__(self, db: Database):
        self.db = db
        self.episodes = EpisodesRepository(db)
        self.clips = ClipsRepository(db)
        self.references = ReferencesRepository(db)
        self.jobs = JobsRepository(db)

    # ---------- 全局设置 ----------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.db.read() as con:
            row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return json.loads(row["value"]) if row else default

    def get_public_settings(self) -> dict[str, Any]:
        with self.db.read() as con:
            rows = {r["key"]: json.loads(r["value"]) for r in con.execute("SELECT key, value FROM meta")}
        return {k: rows.get(k, v) for k, v in DEFAULT_SETTINGS.items()}

    def update_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        with self.db.write() as con:
            for key, value in values.items():
                if key in DEFAULT_SETTINGS:
                    con.execute(
                        "INSERT INTO meta(key, value) VALUES(?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, to_json(value)),
                    )
        return self.get_public_settings()

    def reference_revision(self) -> int:
        return self.references.reference_revision()

    def clear_business_data(self) -> None:
        preserved = tuple(DEFAULT_SETTINGS.keys())
        placeholders = ",".join("?" for _ in preserved)
        with self.db.write() as con:
            for table in BUSINESS_TABLES:
                con.execute(f"DELETE FROM {table}")
            con.execute(f"DELETE FROM meta WHERE key NOT IN ({placeholders})", preserved)
            con.execute(
                "INSERT INTO meta(key, value) VALUES('reference_revision', '0') "
                "ON CONFLICT(key) DO UPDATE SET value='0'"
            )
            con.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', '4') "
                "ON CONFLICT(key) DO UPDATE SET value='4'"
            )
