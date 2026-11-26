from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core.db import Database
from ..core.errors import NotFoundError, ValidationError
from .common import new_id, to_json, utc_now


class ReferencesRepository:
    """角色声纹参考样本库仓储。"""

    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _ref_revision_in(con) -> int:
        row = con.execute("SELECT value FROM meta WHERE key='reference_revision'").fetchone()
        return int(json.loads(row["value"])) if row else 0

    @staticmethod
    def _bump_ref_revision_in(con) -> int:
        nxt = ReferencesRepository._ref_revision_in(con) + 1
        con.execute("UPDATE meta SET value=? WHERE key='reference_revision'", (to_json(nxt),))
        return nxt

    def reference_revision(self) -> int:
        with self.db.read() as con:
            return self._ref_revision_in(con)

    def list_references(self) -> list[dict[str, Any]]:
        with self.db.read() as con:
            rows = con.execute("SELECT * FROM references_library ORDER BY created_at, id").fetchall()
            return [{**dict(r), "enabled": bool(r["enabled"]), "available": Path(r["path"]).is_file()} for r in rows]

    def active_references(self) -> tuple[int, list[dict[str, Any]]]:
        with self.db.read() as con:
            rev = self._ref_revision_in(con)
            rows = con.execute("SELECT * FROM references_library WHERE enabled=1 ORDER BY created_at, id").fetchall()
            return rev, [dict(r) for r in rows if Path(r["path"]).is_file()]

    def add_references_batch(
        self,
        items: list[tuple[str | Path, str]],
        replace: bool = False,
    ) -> tuple[int, int]:
        if replace and not items:
            raise ValidationError("替换参考样本库时至少需要 1 段有效参考音频")
        added = 0
        with self.db.write() as con:
            before = {r[0] for r in con.execute("SELECT fingerprint FROM references_library WHERE enabled=1")}
            if replace:
                con.execute("DELETE FROM references_library")
            now_str = utc_now()
            for path, fingerprint in items:
                exists = con.execute("SELECT id FROM references_library WHERE fingerprint=?", (fingerprint,)).fetchone()
                if not exists:
                    con.execute(
                        "INSERT INTO references_library(id, path, name, fingerprint, enabled, created_at) "
                        "VALUES(?, ?, ?, ?, 1, ?)",
                        (new_id(), str(Path(path).resolve()), Path(path).name, fingerprint, now_str),
                    )
                    added += 1
            after = {r[0] for r in con.execute("SELECT fingerprint FROM references_library WHERE enabled=1")}
            rev = self._bump_ref_revision_in(con) if after != before else self._ref_revision_in(con)
        return added, rev

    def set_reference_enabled(self, ref_id: str, enabled: bool) -> dict[str, Any]:
        with self.db.write() as con:
            row = con.execute("SELECT * FROM references_library WHERE id=?", (ref_id,)).fetchone()
            if not row:
                raise NotFoundError(f"未找到参考样本：{ref_id}")
            before = {r[0] for r in con.execute("SELECT fingerprint FROM references_library WHERE enabled=1")}
            con.execute("UPDATE references_library SET enabled=? WHERE id=?", (int(enabled), ref_id))
            after = {r[0] for r in con.execute("SELECT fingerprint FROM references_library WHERE enabled=1")}
            if after != before:
                self._bump_ref_revision_in(con)
            updated = con.execute("SELECT * FROM references_library WHERE id=?", (ref_id,)).fetchone()
            return {**dict(updated), "enabled": bool(updated["enabled"]), "available": Path(updated["path"]).is_file()}

    def delete_reference(self, ref_id: str) -> None:
        with self.db.write() as con:
            if not con.execute("SELECT 1 FROM references_library WHERE id=?", (ref_id,)).fetchone():
                raise NotFoundError(f"未找到参考样本：{ref_id}")
            before = {r[0] for r in con.execute("SELECT fingerprint FROM references_library WHERE enabled=1")}
            con.execute("DELETE FROM references_library WHERE id=?", (ref_id,))
            after = {r[0] for r in con.execute("SELECT fingerprint FROM references_library WHERE enabled=1")}
            if after != before:
                self._bump_ref_revision_in(con)
