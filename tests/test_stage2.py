"""Stage 2 unit tests: mocked GitHub REST API client and SQLite logger."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.config import Settings
from src.db import TriageDatabase
from src.github_client import GitHubClient, GitHubClientError
from src.security import SecurityError


def _fake_response(status_code: int = 200, payload: Any = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if payload is not None:
        resp.json.return_value = payload
        resp.text = text or "ok"
    else:
        resp.json.side_effect = ValueError("No JSON")
        resp.text = text
    return resp


def _settings(dry_run: bool = True, repo: str = "student/demo-repo") -> Settings:
    return Settings(
        github_repo=repo,
        gemini_model="gemini-3.8-flash",
        dry_run=dry_run,
        max_steps=8,
        gemini_api_key="AIzaFakeKey12345678901234567890",
        github_token="ghp_FakeToken12345678901234567890",
    )


class TestGitHubClient:
    def test_fetch_open_issues_filters_out_pull_requests(self) -> None:
        session = MagicMock()
        session.request.return_value = _fake_response(
            200,
            [
                {
                    "number": 10,
                    "title": "App crashes on empty CSV",
                    "body": "Traceback...",
                    "state": "open",
                    "labels": [{"name": "bug"}],
                    "html_url": "https://github.com/student/demo-repo/issues/10",
                    "comments": 2,
                    "created_at": "2026-12-01T10:00:00Z",
                },
                {
                    "number": 11,
                    "title": "Fix typo in README",
                    "pull_request": {"url": "https://api.github.com/..."},
                },
            ],
        )

        client = GitHubClient(_settings(), session=session)
        issues = client.fetch_open_issues(limit=10)
        assert len(issues) == 1
        assert issues[0]["number"] == 10
        assert issues[0]["labels"] == ["bug"]

    def test_read_issue_returns_comments_and_redacts_secrets(self) -> None:
        session = MagicMock()
        session.request.side_effect = [
            _fake_response(
                200,
                {
                    "number": 5,
                    "title": "Token leak error",
                    "body": "Saw ghp_1234567890abcdefghijklmnop in output",
                    "state": "open",
                    "labels": [],
                    "user": {"login": "alice"},
                    "html_url": "https://github.com/student/demo-repo/issues/5",
                },
            ),
            _fake_response(
                200,
                [
                    {
                        "user": {"login": "bob"},
                        "body": "Also happened with api_key=supersecret123",
                        "created_at": "2026-12-02T12:00:00Z",
                    }
                ],
            ),
        ]

        client = GitHubClient(_settings(), session=session)
        data = client.read_issue(5)
        assert data["number"] == 5
        assert "ghp_1234567890" not in data["body"]
        assert "supersecret123" not in data["comments"][0]["body"]

    def test_search_duplicates_scopes_to_configured_repo(self) -> None:
        session = MagicMock()
        session.request.return_value = _fake_response(
            200,
            {
                "items": [
                    {"number": 5, "title": "Current issue", "state": "open", "labels": [], "html_url": "u5"},
                    {"number": 2, "title": "Same CSV crash", "state": "closed", "labels": [{"name": "bug"}], "html_url": "u2"},
                ]
            },
        )

        client = GitHubClient(_settings(), session=session)
        matches = client.search_duplicates("CSV crash", exclude_issue_number=5, max_results=3)

        call_kwargs = session.request.call_args.kwargs
        assert "repo:student/demo-repo is:issue" in call_kwargs["params"]["q"]
        assert [m["number"] for m in matches] == [2]

    def test_list_repo_files_hides_sensitive_files(self) -> None:
        session = MagicMock()
        session.request.return_value = _fake_response(
            200,
            [
                {"name": ".env", "path": ".env", "type": "file", "size": 100},
                {"name": ".env.example", "path": ".env.example", "type": "file", "size": 120},
                {"name": "server.pem", "path": "server.pem", "type": "file", "size": 500},
                {"name": ".git", "path": ".git", "type": "dir", "size": 0},
                {"name": "main.py", "path": "src/main.py", "type": "file", "size": 450},
            ],
        )

        client = GitHubClient(_settings(), session=session)
        files = client.list_repo_files()
        paths = [f["path"] for f in files]
        assert paths == [".env.example", "src/main.py"]

    def test_read_repo_file_blocks_env_and_traversal_without_http_call(self) -> None:
        session = MagicMock()
        client = GitHubClient(_settings(), session=session)

        for bad_path in (".env", ".env.local", "../secret.txt", "/etc/passwd", "keys/id_rsa"):
            with pytest.raises(SecurityError):
                client.read_repo_file(bad_path)
        session.request.assert_not_called()

    def test_read_repo_file_decodes_base64_and_redacts_secrets(self) -> None:
        session = MagicMock()
        content = "def run():\n    # leaked AIzaFakeSecretKey1234567890123456\n    pass\n"
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        session.request.return_value = _fake_response(
            200,
            {"type": "file", "size": len(content), "encoding": "base64", "content": encoded},
        )

        client = GitHubClient(_settings(), session=session)
        result = client.read_repo_file("src/run.py")
        assert result["path"] == "src/run.py"
        assert "def run():" in result["content"]
        assert "AIzaFakeSecretKey" not in result["content"]

    def test_blocks_access_to_other_repo(self) -> None:
        session = MagicMock()
        client = GitHubClient(_settings(repo="student/demo-repo"), session=session)
        with pytest.raises(SecurityError):
            client.read_repo_file("README.md", repo="other/repo")
        with pytest.raises(SecurityError):
            client.fetch_open_issues(repo="other/repo")
        session.request.assert_not_called()

    def test_write_methods_require_approval_and_respect_dry_run(self) -> None:
        session = MagicMock()
        dry_client = GitHubClient(_settings(dry_run=True), session=session)

        # Without approval -> PermissionError
        with pytest.raises(PermissionError):
            dry_client.apply_labels(7, ["bug"], approved=False)
        with pytest.raises(PermissionError):
            dry_client.post_comment(7, "Thanks for reporting!", approved=False)

        # With approval, but dry_run=True -> no HTTP call
        label_res = dry_client.apply_labels(7, ["bug"], approved=True)
        comment_res = dry_client.post_comment(7, "Thanks for reporting!", approved=True)
        assert label_res["dry_run"] is True and label_res["applied"] is False
        assert comment_res["dry_run"] is True and comment_res["applied"] is False
        session.request.assert_not_called()

    def test_write_methods_post_only_when_approved_and_not_dry_run(self) -> None:
        session = MagicMock()
        session.request.side_effect = [
            _fake_response(200, [{"name": "bug"}]),
            _fake_response(201, {"id": 99, "html_url": "https://github.com/student/demo-repo/issues/7#issuecomment-99"}),
        ]
        live_client = GitHubClient(_settings(dry_run=False), session=session)

        label_res = live_client.apply_labels(7, ["bug"], approved=True)
        comment_res = live_client.post_comment(7, "We're looking into this!", approved=True)

        assert label_res["applied"] is True
        assert label_res["labels"] == ["bug"]
        assert comment_res["applied"] is True
        assert comment_res["comment_id"] == 99
        assert session.request.call_count == 2

    def test_api_error_message_is_redacted(self) -> None:
        session = MagicMock()
        session.request.return_value = _fake_response(
            401,
            {"message": "Bad token ghp_1234567890abcdefghijklmnop"},
        )
        client = GitHubClient(_settings(), session=session)
        with pytest.raises(GitHubClientError) as exc_info:
            client.fetch_open_issues()
        assert "ghp_1234567890" not in str(exc_info.value)


class TestTriageDatabase:
    def test_logs_runs_tool_calls_tokens_and_redacts_secrets(self, tmp_path: Path) -> None:
        db = TriageDatabase(tmp_path / "test_triage.db")

        run_id = db.start_run(
            repo="student/demo-repo",
            issue_number=12,
            issue_title="Crash with api_key=topsecret12345",
            model="gemini-3.8-flash",
            dry_run=True,
        )
        db.log_tool_call(
            run_id=run_id,
            step_number=1,
            tool_name="read_issue",
            arguments={"issue_number": 12, "debug": "Bearer verysecrettoken123456"},
            result={"body": "Leaked AIzaFakeGoogleKey1234567890123456"},
            success=True,
            latency_ms=145.6,
        )
        db.finish_run(
            run_id=run_id,
            status="completed",
            latency_ms=620.4,
            input_tokens=300,
            output_tokens=120,
            steps_used=2,
        )

        runs = db.list_runs()
        assert len(runs) == 1
        assert runs[0]["status"] == "completed"
        assert runs[0]["total_tokens"] == 420
        assert runs[0]["steps_used"] == 2
        assert "topsecret12345" not in runs[0]["issue_title"]

        calls = db.get_tool_calls(run_id)
        assert len(calls) == 1
        assert calls[0]["tool_name"] == "read_issue"
        assert calls[0]["success"] is True
        assert "verysecrettoken123456" not in calls[0]["arguments_json"]
        assert "AIzaFakeGoogleKey" not in calls[0]["result_json"]

        metrics = db.get_run_metrics()
        assert metrics["total_runs"] == 1
        assert metrics["avg_tokens"] == 420.0

    def test_suggestion_review_workflow(self, tmp_path: Path) -> None:
        db = TriageDatabase(tmp_path / "review.db")
        run_id = db.start_run(repo="student/demo-repo", issue_number=3, model="gemini-3.8-flash")
        suggestion_id = db.save_suggestion(
            run_id=run_id,
            issue_number=3,
            labels=["bug", "good first issue"],
            priority="medium",
            duplicate_of=1,
            rationale="Matches issue #1 symptoms.",
            draft_comment="Thanks! This looks similar to #1.",
        )

        pending = db.list_suggestions(status="pending")
        assert len(pending) == 1
        assert pending[0]["suggested_labels"] == ["bug", "good first issue"]
        assert pending[0]["duplicate_of"] == 1
        assert pending[0]["applied_to_github"] is False

        db.update_suggestion_status(suggestion_id, "approved", applied_to_github=False)
        assert db.list_suggestions(status="pending") == []
        approved = db.list_suggestions(status="approved")
        assert len(approved) == 1
        assert approved[0]["reviewed_at"] is not None

        with pytest.raises(ValueError):
            db.update_suggestion_status(suggestion_id, "invalid-status")
