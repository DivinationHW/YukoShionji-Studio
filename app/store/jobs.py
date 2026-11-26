from __future__ import annotations

import json
from typing import Any

from ..core.db import Database


def decode_job(row) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["payload"] = json.loads(d.pop("payload_json") or "{}")
    d["result"] = json.loads(d.pop("result_json") or "null")
    return d


class JobsRepository:
    """精简后台任务仓储（含自动滚动归档）。"""

    def __init__(self, db: Database):
        self.db = db

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.db.read() as con:
            return decode_job(con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def list_jobs(self, status: str | None = None, limit: int = 100, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        where = ""
        args: list[Any] = []
        if status == "active":
            where = "WHERE status IN ('queued', 'running')"
        elif status in ("queued", "running", "completed", "failed", "cancelled"):
            where = "WHERE status = ?"
            args.append(status)

        with self.db.read() as con:
            total = con.execute(f"SELECT COUNT(*) FROM jobs {where}", args).fetchone()[0]
            rows = con.execute(
                f"SELECT * FROM jobs {where} ORDER BY created_at DESC, id LIMIT ? OFFSET ?",
                [*args, limit, offset],
            ).fetchall()
            return [decode_job(r) for r in rows if r is not None], total

    def summary(self) -> dict[str, int]:
        with self.db.read() as con:
            return {
                f"{r['kind']}:{r['status']}": r["n"]
                for r in con.execute("SELECT kind, status, COUNT(*) AS n FROM jobs GROUP BY kind, status")
            }

    def prune_finished_jobs(self, keep_latest: int = 500) -> int:
        """自动滚动精简已完结历史任务，防止 jobs 表无限膨胀。"""
        with self.db.write() as con:
            cur = con.execute(
                "DELETE FROM jobs WHERE status IN ('completed', 'cancelled') "
                "AND id NOT IN ("
                "  SELECT id FROM jobs WHERE status IN ('completed', 'cancelled') "
                "  ORDER BY created_at DESC LIMIT ?"
                ")",
                (int(keep_latest),),
            )
            return int(cur.rowcount or 0)
