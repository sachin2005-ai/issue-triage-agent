"""GitHub REST API client locked to one configured repo with dry-run & approval gates."""

from __future__ import annotations

import base64
from typing import Any
from urllib.parse import quote

import requests

from src.config import Settings, validate_repo_format
from src.duplicate_search import rank_duplicate_candidates
from src.security import (
    SecurityError,
    assert_repo_allowed,
    assert_safe_repo_path,
    is_sensitive_path,
    redact_secrets,
)

GITHUB_API_BASE = "https://api.github.com"
MAX_FILE_BYTES = 100_000
REQUEST_TIMEOUT_SECONDS = 15


class GitHubClientError(RuntimeError):
    """Raised when a GitHub API request fails."""


class GitHubClient:
    """Thin wrapper around the GitHub REST API.

    Safety guarantees:
    - All requests target only the single repo configured in Settings.github_repo.
    - File listing hides secret files and file reading blocks them (plus traversal/URLs).
    - Write actions (apply_labels, post_comment) require BOTH approved=True AND dry_run=False.
    """

    def __init__(
        self,
        settings: Settings,
        session: requests.Session | None = None,
        timeout: int = REQUEST_TIMEOUT_SECONDS,
        embedder: Any | None = None,
    ) -> None:
        self.repo = validate_repo_format(settings.require_github_repo())
        self.dry_run = settings.dry_run
        self._token = settings.github_token.strip() if settings.has_github_token() else ""
        self._timeout = timeout
        self.session = session or requests.Session()
        self.embedder = embedder

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "issue-triage-agent/0.1",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _check_repo(self, repo: str | None) -> str:
        if repo is None:
            return self.repo
        return assert_repo_allowed(repo, self.repo)

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{GITHUB_API_BASE}{path}"
        try:
            response = self.session.request(
                method=method,
                url=url,
                headers=self._headers(),
                params=params,
                json=json_body,
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            raise GitHubClientError(redact_secrets(f"GitHub request failed: {exc}")) from exc

        if response.status_code >= 400:
            detail = ""
            try:
                payload = response.json()
                detail = str(payload.get("message", ""))
            except ValueError:
                detail = response.text[:200]
            raise GitHubClientError(
                redact_secrets(f"GitHub API error ({response.status_code}): {detail}")
            )

        if response.status_code == 204 or not response.text:
            return {}
        return response.json()

    def fetch_open_issues(self, limit: int = 20, repo: str | None = None) -> list[dict[str, Any]]:
        """Fetch open issues (excluding pull requests) from the configured repository."""
        target_repo = self._check_repo(repo)
        safe_limit = max(1, min(limit, 100))
        data = self._request(
            "GET",
            f"/repos/{target_repo}/issues",
            params={"state": "open", "per_page": safe_limit, "sort": "created", "direction": "desc"},
        )
        issues: list[dict[str, Any]] = []
        for item in data:
            # GitHub's /issues endpoint also returns pull requests; skip them.
            if "pull_request" in item:
                continue
            issues.append(
                {
                    "number": int(item["number"]),
                    "title": str(item.get("title", "")),
                    "body": str(item.get("body") or ""),
                    "state": str(item.get("state", "open")),
                    "labels": [str(lbl["name"]) for lbl in item.get("labels", []) if isinstance(lbl, dict)],
                    "html_url": str(item.get("html_url", "")),
                    "comments_count": int(item.get("comments", 0)),
                    "created_at": str(item.get("created_at", "")),
                }
            )
        return issues

    def read_issue(self, issue_number: int, repo: str | None = None) -> dict[str, Any]:
        """Read one issue and up to 20 of its comments from the configured repository."""
        target_repo = self._check_repo(repo)
        if issue_number < 1:
            raise ValueError("issue_number must be >= 1")

        issue = self._request("GET", f"/repos/{target_repo}/issues/{issue_number}")
        comments_raw = self._request(
            "GET",
            f"/repos/{target_repo}/issues/{issue_number}/comments",
            params={"per_page": 20},
        )
        comments = [
            {
                "author": str((c.get("user") or {}).get("login", "unknown")),
                "body": redact_secrets(str(c.get("body") or "")),
                "created_at": str(c.get("created_at", "")),
            }
            for c in comments_raw
            if isinstance(c, dict)
        ]

        return {
            "number": int(issue["number"]),
            "title": redact_secrets(str(issue.get("title", ""))),
            "body": redact_secrets(str(issue.get("body") or "")),
            "state": str(issue.get("state", "")),
            "labels": [str(lbl["name"]) for lbl in issue.get("labels", []) if isinstance(lbl, dict)],
            "author": str((issue.get("user") or {}).get("login", "unknown")),
            "html_url": str(issue.get("html_url", "")),
            "comments": comments,
        }

    def _fetch_repo_issue_candidates(self, target_repo: str, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch existing issues (open & closed, excluding PRs) inside the configured repo for ranking."""
        data = self._request(
            "GET",
            f"/repos/{target_repo}/issues",
            params={"state": "all", "per_page": max(1, min(limit, 100)), "sort": "updated", "direction": "desc"},
        )
        candidates: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict) or "pull_request" in item:
                continue
            candidates.append(
                {
                    "number": int(item["number"]),
                    "title": redact_secrets(str(item.get("title", ""))),
                    "body": redact_secrets(str(item.get("body") or "")),
                    "state": str(item.get("state", "open")),
                    "labels": [str(lbl["name"]) for lbl in item.get("labels", []) if isinstance(lbl, dict)],
                    "html_url": str(item.get("html_url", "")),
                }
            )
        return candidates

    def search_duplicates(
        self,
        query: str,
        *,
        exclude_issue_number: int | None = None,
        max_results: int = 5,
        repo: str | None = None,
        query_text: str = "",
    ) -> list[dict[str, Any]]:
        """Search issues inside the configured repo using keyword search + embedding ranking."""
        target_repo = self._check_repo(repo)
        cleaned_query = query.strip()
        if not cleaned_query and not query_text.strip():
            return []

        safe_limit = max(1, min(max_results, 10))
        keyword_matches: list[dict[str, Any]] = []
        if cleaned_query:
            scoped_query = f"repo:{target_repo} is:issue {cleaned_query}"
            data = self._request(
                "GET",
                "/search/issues",
                params={"q": scoped_query, "per_page": safe_limit + 1},
            )
            for item in data.get("items", []):
                num = int(item["number"])
                if exclude_issue_number is not None and num == exclude_issue_number:
                    continue
                keyword_matches.append(
                    {
                        "number": num,
                        "title": redact_secrets(str(item.get("title", ""))),
                        "state": str(item.get("state", "")),
                        "labels": [str(lbl["name"]) for lbl in item.get("labels", []) if isinstance(lbl, dict)],
                        "html_url": str(item.get("html_url", "")),
                    }
                )
                if len(keyword_matches) >= safe_limit:
                    break

        if self.embedder is None:
            return keyword_matches

        candidates = self._fetch_repo_issue_candidates(target_repo)
        semantic_query = query_text.strip() or cleaned_query
        return rank_duplicate_candidates(
            semantic_query,
            candidates,
            keyword_matches=keyword_matches,
            embedder=self.embedder,
            exclude_issue_number=exclude_issue_number,
            top_k_semantic=5,
        )

    def list_repo_files(self, path: str = "", repo: str | None = None) -> list[dict[str, Any]]:
        """List files/folders inside the configured repo, hiding sensitive files."""
        target_repo = self._check_repo(repo)
        safe_path = assert_safe_repo_path(path, allow_empty=True)
        encoded = quote(safe_path, safe="/")
        endpoint = f"/repos/{target_repo}/contents/{encoded}" if encoded else f"/repos/{target_repo}/contents"

        data = self._request("GET", endpoint)
        entries = data if isinstance(data, list) else [data]

        results: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            entry_path = str(entry.get("path", ""))
            if not entry_path or is_sensitive_path(entry_path):
                continue
            results.append(
                {
                    "name": str(entry.get("name", "")),
                    "path": entry_path,
                    "type": str(entry.get("type", "")),
                    "size": int(entry.get("size", 0)),
                }
            )
        return results

    def read_repo_file(self, path: str, repo: str | None = None) -> dict[str, Any]:
        """Read a single non-sensitive text file inside the configured repo."""
        target_repo = self._check_repo(repo)
        safe_path = assert_safe_repo_path(path, allow_empty=False)
        encoded = quote(safe_path, safe="/")
        data = self._request("GET", f"/repos/{target_repo}/contents/{encoded}")

        if not isinstance(data, dict) or data.get("type") != "file":
            raise SecurityError(f"Path '{safe_path}' is not a readable file.")

        size = int(data.get("size", 0))
        if size > MAX_FILE_BYTES:
            raise SecurityError(f"File '{safe_path}' exceeds the {MAX_FILE_BYTES}-byte safety limit.")

        encoding = str(data.get("encoding", ""))
        raw_content = str(data.get("content", ""))
        if encoding == "base64":
            try:
                decoded = base64.b64decode(raw_content).decode("utf-8", errors="replace")
            except ValueError as exc:
                raise GitHubClientError(f"Could not decode file '{safe_path}'.") from exc
        else:
            decoded = raw_content

        return {
            "path": safe_path,
            "size": size,
            "content": redact_secrets(decoded),
        }

    def apply_labels(
        self,
        issue_number: int,
        labels: list[str],
        *,
        approved: bool = False,
        repo: str | None = None,
    ) -> dict[str, Any]:
        """Apply labels to an issue. Blocked unless approved=True AND dry_run=False."""
        target_repo = self._check_repo(repo)
        if issue_number < 1:
            raise ValueError("issue_number must be >= 1")
        if not approved:
            raise PermissionError("Human approval is required before applying labels to GitHub.")
        if self.dry_run:
            return {
                "dry_run": True,
                "applied": False,
                "action": "apply_labels",
                "repo": target_repo,
                "issue_number": issue_number,
                "labels": list(labels),
                "message": "Dry-run is enabled; no changes were made on GitHub.",
            }

        data = self._request(
            "POST",
            f"/repos/{target_repo}/issues/{issue_number}/labels",
            json_body={"labels": list(labels)},
        )
        applied = [str(lbl["name"]) for lbl in data if isinstance(lbl, dict)] if isinstance(data, list) else list(labels)
        return {
            "dry_run": False,
            "applied": True,
            "action": "apply_labels",
            "repo": target_repo,
            "issue_number": issue_number,
            "labels": applied,
        }

    def post_comment(
        self,
        issue_number: int,
        body: str,
        *,
        approved: bool = False,
        repo: str | None = None,
    ) -> dict[str, Any]:
        """Post a comment on an issue. Blocked unless approved=True AND dry_run=False."""
        target_repo = self._check_repo(repo)
        if issue_number < 1:
            raise ValueError("issue_number must be >= 1")
        if not approved:
            raise PermissionError("Human approval is required before posting a comment to GitHub.")
        if self.dry_run:
            return {
                "dry_run": True,
                "applied": False,
                "action": "post_comment",
                "repo": target_repo,
                "issue_number": issue_number,
                "body_preview": redact_secrets(body[:200]),
                "message": "Dry-run is enabled; no comment was posted on GitHub.",
            }

        data = self._request(
            "POST",
            f"/repos/{target_repo}/issues/{issue_number}/comments",
            json_body={"body": body},
        )
        return {
            "dry_run": False,
            "applied": True,
            "action": "post_comment",
            "repo": target_repo,
            "issue_number": issue_number,
            "comment_id": data.get("id"),
            "html_url": str(data.get("html_url", "")),
        }
