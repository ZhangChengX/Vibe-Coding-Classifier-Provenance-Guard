"""Structured audit log backed by SQLite.

Every attribution decision and every appeal is recorded as a row. Rows are
returned as JSON-serializable dicts, newest first.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

DB_PATH = "provenance.db"


def _connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Create the audit table if it doesn't exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                row_id            INTEGER PRIMARY KEY AUTOINCREMENT,
                content_id        TEXT NOT NULL,
                creator_id        TEXT,
                timestamp         TEXT NOT NULL,
                entry_type        TEXT NOT NULL,   -- 'classification' | 'appeal'
                attribution       TEXT,
                confidence        REAL,
                llm_score         REAL,
                stylometry_score  REAL,
                status            TEXT NOT NULL,
                appeal_reasoning  TEXT,
                details           TEXT             -- JSON blob: label, metrics, rationale
            )
            """
        )
        conn.commit()


def log_classification(
    *,
    content_id: str,
    creator_id: str,
    timestamp: str,
    attribution: str,
    confidence: float,
    llm_score: float,
    stylometry_score: float,
    details: dict[str, Any] | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Append a classification decision to the audit log."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_log (
                content_id, creator_id, timestamp, entry_type, attribution,
                confidence, llm_score, stylometry_score, status, appeal_reasoning,
                details
            ) VALUES (?, ?, ?, 'classification', ?, ?, ?, ?, 'classified', NULL, ?)
            """,
            (
                content_id,
                creator_id,
                timestamp,
                attribution,
                confidence,
                llm_score,
                stylometry_score,
                json.dumps(details or {}),
            ),
        )
        conn.commit()


def get_classification(content_id: str, db_path: str = DB_PATH) -> dict[str, Any] | None:
    """Return the original classification entry for a content_id, or None."""
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT * FROM audit_log
            WHERE content_id = ? AND entry_type = 'classification'
            ORDER BY row_id ASC LIMIT 1
            """,
            (content_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def log_appeal(
    *,
    content_id: str,
    creator_id: str,
    timestamp: str,
    creator_reasoning: str,
    original: dict[str, Any],
    db_path: str = DB_PATH,
) -> None:
    """Record an appeal and flip the original entry's status to 'under_review'."""
    with _connect(db_path) as conn:
        # Update the original classification row's status.
        conn.execute(
            "UPDATE audit_log SET status = 'under_review' "
            "WHERE content_id = ? AND entry_type = 'classification'",
            (content_id,),
        )
        # Append a distinct appeal entry alongside the original decision.
        conn.execute(
            """
            INSERT INTO audit_log (
                content_id, creator_id, timestamp, entry_type, attribution,
                confidence, llm_score, stylometry_score, status, appeal_reasoning,
                details
            ) VALUES (?, ?, ?, 'appeal', ?, ?, ?, ?, 'under_review', ?, ?)
            """,
            (
                content_id,
                creator_id,
                timestamp,
                original.get("attribution"),
                original.get("confidence"),
                original.get("llm_score"),
                original.get("stylometry_score"),
                creator_reasoning,
                json.dumps({"references_original": True}),
            ),
        )
        conn.commit()


def get_log(limit: int = 50, db_path: str = DB_PATH) -> list[dict[str, Any]]:
    """Return the most recent audit entries (newest first)."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY row_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    if d.get("details"):
        try:
            d["details"] = json.loads(d["details"])
        except (json.JSONDecodeError, TypeError):
            pass
    return d
