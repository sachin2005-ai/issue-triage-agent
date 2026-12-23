"""SQLite logging store for runs, tool calls, latency, tokens, and human review queue."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.security import redact_obj, redact_secrets

VALID_APPROVAL_STATUSES = frozenset({"pending", "approved", "rejected"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TriageDatabase:
    """Stores every agent run, tool call, suggestion, and approval decision in SQLite.

    All text/JSON fields pass through secret redaction before being written to disk.
    """

    def __init__(self, db_path: str | Path = "data/triage.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo TEXT NOT NULL,
                    issue_number INTEGER NOT NULL,
                    issue_title TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL,
                    dry_run INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'running',
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    steps_used INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS tool_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    step_number INTEGER NOT NULL,
                    tool_name TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    success INTEGER NOT NULL DEFAULT 1,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS suggestions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    issue_number INTEGER NOT NULL,
                    suggested_labels_json TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    duplicate_of INTEGER,
                    rationale TEXT NOT NULL DEFAULT '',
                    draft_comment TEXT NOT NULL DEFAULT '',
                    approval_status TEXT NOT NULL DEFAULT 'pending',
                    applied_to_github INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
                );
                """
            )

    def start_run(
        self,
        *,
        repo: str,
        issue_number: int,
        issue_title: str = "",
        model: str,
        dry_run: bool = True,
    ) -> int:
        """Create a new run record and return its run_id."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO runs (repo, issue_number, issue_title, model, dry_run, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'running', ?)
                """,
                (
                    redact_secrets(repo),
                    int(issue_number),
                    redact_secrets(issue_title),
                    redact_secrets(model),
                    1 if dry_run else 0,
                    _utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def log_tool_call(
        self,
        *,
        run_id: int,
        step_number: int,
        tool_name: str,
        arguments: dict[str, Any],
        result: Any,
        success: bool,
        latency_ms: float,
    ) -> int:
        """Log one tool call with redacted arguments and results."""
        args_json = json.dumps(redact_obj(arguments), ensure_ascii=False, default=str)
        result_json = json.dumps(redact_obj(result), ensure_ascii=False, default=str)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO tool_calls
                    (run_id, step_number, tool_name, arguments_json, result_json, success, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(run_id),
                    int(step_number),
                    redact_secrets(tool_name),
                    args_json,
                    result_json,
                    1 if success else 0,
                    round(float(latency_ms), 2),
                    _utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def finish_run(
        self,
        *,
        run_id: int,
        status: str,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        steps_used: int,
        error_message: str = "",
    ) -> None:
        """Update a run record when triaging finishes."""
        total_tokens = int(input_tokens) + int(output_tokens)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?,
                    latency_ms = ?,
                    input_tokens = ?,
                    output_tokens = ?,
                    total_tokens = ?,
                    steps_used = ?,
                    error_message = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    redact_secrets(status),
                    round(float(latency_ms), 2),
                    int(input_tokens),
                    int(output_tokens),
                    total_tokens,
                    int(steps_used),
                    redact_secrets(error_message),
                    _utc_now_iso(),
                    int(run_id),
                ),
            )

    def save_suggestion(
        self,
        *,
        run_id: int,
        issue_number: int,
        labels: list[str],
        priority: str,
        duplicate_of: int | None = None,
        rationale: str = "",
        draft_comment: str = "",
    ) -> int:
        """Save a triage suggestion into the human review queue (status='pending')."""
        safe_labels = redact_obj(list(labels))
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO suggestions
                    (run_id, issue_number, suggested_labels_json, priority, duplicate_of,
                     rationale, draft_comment, approval_status, applied_to_github, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?)
                """,
                (
                    int(run_id),
                    int(issue_number),
                    json.dumps(safe_labels, ensure_ascii=False),
                    redact_secrets(priority),
                    int(duplicate_of) if duplicate_of is not None else None,
                    redact_secrets(rationale),
                    redact_secrets(draft_comment),
                    _utc_now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent triage runs (newest first)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_tool_calls(self, run_id: int) -> list[dict[str, Any]]:
        """Return all logged tool calls for a specific run in step order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY step_number ASC, id ASC",
                (int(run_id),),
            ).fetchall()
        parsed: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["arguments"] = json.loads(item["arguments_json"])
            item["result"] = json.loads(item["result_json"])
            item["success"] = bool(item["success"])
            parsed.append(item)
        return parsed

    def list_suggestions(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Return suggestions joined with basic run info, optionally filtered by status."""
        query = """
            SELECT s.*, r.repo, r.issue_title, r.model, r.dry_run, r.latency_ms,
                   r.total_tokens, r.steps_used
            FROM suggestions s
            JOIN runs r ON r.id = s.run_id
        """
        params: list[Any] = []
        if status is not None:
            if status not in VALID_APPROVAL_STATUSES:
                raise ValueError(f"Invalid status {status!r}; expected one of {sorted(VALID_APPROVAL_STATUSES)}")
            query += " WHERE s.approval_status = ?"
            params.append(status)
        query += " ORDER BY s.id DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["suggested_labels"] = json.loads(item["suggested_labels_json"])
            item["applied_to_github"] = bool(item["applied_to_github"])
            results.append(item)
        return results

    def update_suggestion_status(
        self,
        suggestion_id: int,
        status: str,
        *,
        applied_to_github: bool = False,
    ) -> None:
        """Mark a suggestion as approved or rejected after human review."""
        if status not in VALID_APPROVAL_STATUSES:
            raise ValueError(f"Invalid status {status!r}; expected one of {sorted(VALID_APPROVAL_STATUSES)}")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE suggestions
                SET approval_status = ?,
                    applied_to_github = ?,
                    reviewed_at = ?
                WHERE id = ?
                """,
                (status, 1 if applied_to_github else 0, _utc_now_iso(), int(suggestion_id)),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"Suggestion {suggestion_id} not found.")

    def get_run_metrics(self) -> dict[str, Any]:
        """Return simple aggregate stats across all logged runs."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(total_tokens), 0.0) AS avg_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens_sum
                FROM runs
                """
            ).fetchone()
        return {
            "total_runs": int(row["total_runs"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
            "avg_tokens": round(float(row["avg_tokens"]), 2),
            "total_tokens_sum": int(row["total_tokens_sum"]),
        }
