"""Allowlisted agent tools with Pydantic validation, untrusted-data wrapping, and write guards."""

from __future__ import annotations

from typing import Any

from google.genai import types
from pydantic import ValidationError

from src.duplicate_search import issue_text_for_embedding
from src.github_client import GitHubClient, GitHubClientError
from src.schemas import (
    ALLOWED_LABELS,
    ALLOWED_TOOLS,
    Priority,
    TOOL_ARG_SCHEMAS,
    WRITE_TOOLS,
)
from src.security import SecurityError, redact_secrets, wrap_untrusted_data


class ToolExecutionError(RuntimeError):
    """Raised when a tool is disallowed, fails validation, or is blocked by guardrails."""


def build_gemini_tools() -> list[types.Tool]:
    """Return Gemini FunctionDeclarations for the 8 allowlisted tools only."""
    label_enum = list(ALLOWED_LABELS)
    priority_enum = [p.value for p in Priority]

    declarations = [
        types.FunctionDeclaration(
            name="read_issue",
            description="Read a GitHub issue's title, body, labels, and comments from the configured repo.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "issue_number": {
                        "type": "integer",
                        "description": "The GitHub issue number (>= 1).",
                    }
                },
                "required": ["issue_number"],
            },
        ),
        types.FunctionDeclaration(
            name="search_duplicates",
            description="Search existing issues in the configured repo for possible duplicates.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short keywords describing the issue.",
                    },
                    "exclude_issue_number": {
                        "type": "integer",
                        "description": "Optional issue number to omit from results.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum matches to return (1 to 10).",
                    },
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="list_repo_files",
            description="List files and folders inside the configured repo (secret files are hidden).",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Optional folder path inside the configured repo. Empty string for repo root.",
                    }
                },
            },
        ),
        types.FunctionDeclaration(
            name="read_repo_file",
            description="Read a non-sensitive text file from the configured repo (blocks .env, keys, and traversal).",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the configured repo.",
                    }
                },
                "required": ["path"],
            },
        ),
        types.FunctionDeclaration(
            name="suggest_labels_and_priority",
            description="Save validated label, priority, and optional duplicate suggestions for human review.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "issue_number": {"type": "integer"},
                    "labels": {
                        "type": "array",
                        "items": {"type": "string", "enum": label_enum},
                        "description": "1 to 5 labels from the allowed list.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": priority_enum,
                        "description": "Issue priority level.",
                    },
                    "duplicate_of": {
                        "type": "integer",
                        "description": "Issue number if this is a duplicate, otherwise omit.",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Short explanation grounded in the issue and repo context.",
                    },
                },
                "required": ["issue_number", "labels", "priority", "rationale"],
            },
        ),
        types.FunctionDeclaration(
            name="draft_comment",
            description="Save a helpful, polite draft reply comment for human review before posting.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "issue_number": {"type": "integer"},
                    "body": {
                        "type": "string",
                        "description": "Draft markdown comment text for the reviewer to inspect.",
                    },
                },
                "required": ["issue_number", "body"],
            },
        ),
        types.FunctionDeclaration(
            name="apply_labels",
            description="Write action: apply labels to an issue. Blocked unless human-approved and dry-run is off.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "issue_number": {"type": "integer"},
                    "labels": {
                        "type": "array",
                        "items": {"type": "string", "enum": label_enum},
                    },
                },
                "required": ["issue_number", "labels"],
            },
        ),
        types.FunctionDeclaration(
            name="post_comment",
            description="Write action: post a comment on an issue. Blocked unless human-approved and dry-run is off.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "issue_number": {"type": "integer"},
                    "body": {"type": "string"},
                },
                "required": ["issue_number", "body"],
            },
        ),
    ]
    return [types.Tool(function_declarations=declarations)]


def _format_validation_errors(exc: ValidationError) -> tuple[str, list[dict[str, Any]]]:
    """Turn a Pydantic ValidationError into plain text + JSON-safe error dicts."""
    safe_details: list[dict[str, Any]] = []
    summary_parts: list[str] = []
    for err in exc.errors(include_url=False):
        loc_text = ".".join(str(part) for part in err.get("loc", ())) or "input"
        msg_text = redact_secrets(str(err.get("msg", "Invalid value")))
        safe_details.append(
            {
                "loc": loc_text,
                "msg": msg_text,
                "type": str(err.get("type", "validation_error")),
            }
        )
        summary_parts.append(f"{loc_text}: {msg_text}")
    return "; ".join(summary_parts), safe_details


class ToolExecutor:
    """Executes only the 8 allowlisted tools with strict validation and safety gates.

    During autonomous agent runs, `allow_writes=False` guarantees that `apply_labels`
    and `post_comment` NEVER write to GitHub even if the model requests them.
    """

    def __init__(
        self,
        github_client: GitHubClient,
        *,
        allow_writes: bool = False,
        approved: bool = False,
    ) -> None:
        self.github = github_client
        self.allow_writes = allow_writes
        self.approved = approved
        self.latest_suggestion: dict[str, Any] | None = None
        self.latest_draft_comment: str = ""
        self.last_issue_title: str = ""
        self.last_issue_text: str = ""

    def reset_run_state(self) -> None:
        """Clear per-issue suggestion state before starting a new triage run."""
        self.latest_suggestion = None
        self.latest_draft_comment = ""
        self.last_issue_title = ""
        self.last_issue_text = ""

    def execute(self, tool_name: str, raw_args: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
        """Validate and run one tool call. Returns (success, result_dict)."""
        if tool_name not in ALLOWED_TOOLS:
            return (
                False,
                {
                    "error": f"Tool '{tool_name}' is not in the allowlist.",
                    "allowed_tools": list(ALLOWED_TOOLS),
                },
            )

        schema = TOOL_ARG_SCHEMAS[tool_name]
        try:
            validated = schema.model_validate(raw_args or {})
        except ValidationError as exc:
            summary, safe_details = _format_validation_errors(exc)
            return (
                False,
                {
                    "error": f"Invalid arguments for '{tool_name}': {summary}",
                    "details": safe_details,
                },
            )

        # Write tools are strictly gated during autonomous runs and require human approval.
        if tool_name in WRITE_TOOLS and (not self.allow_writes or not self.approved):
            return (
                False,
                {
                    "blocked": True,
                    "error": (
                        f"Write tool '{tool_name}' requires explicit human approval before "
                        "modifying GitHub. Use suggest_labels_and_priority or draft_comment instead."
                    ),
                },
            )

        try:
            result = self._dispatch(tool_name, validated)
            return True, result
        except (SecurityError, PermissionError, GitHubClientError, ValueError) as exc:
            return False, {"error": redact_secrets(str(exc))}

    def _dispatch(self, tool_name: str, args: Any) -> dict[str, Any]:
        if tool_name == "read_issue":
            issue = self.github.read_issue(args.issue_number)
            self.last_issue_title = str(issue.get("title", ""))
            self.last_issue_text = issue_text_for_embedding(
                str(issue.get("title", "")),
                str(issue.get("body", "")),
            )
            wrapped_comments = [
                {
                    "author": c["author"],
                    "created_at": c["created_at"],
                    "body": wrap_untrusted_data(f"issue#{args.issue_number}_comment", c["body"], max_chars=2000),
                }
                for c in issue.get("comments", [])
            ]
            return {
                "number": issue["number"],
                "state": issue["state"],
                "labels": issue["labels"],
                "author": issue["author"],
                "html_url": issue["html_url"],
                "title": wrap_untrusted_data(f"issue#{args.issue_number}_title", issue["title"], max_chars=400),
                "body": wrap_untrusted_data(f"issue#{args.issue_number}_body", issue["body"], max_chars=6000),
                "comments": wrapped_comments,
            }

        if tool_name == "search_duplicates":
            matches = self.github.search_duplicates(
                args.query,
                exclude_issue_number=args.exclude_issue_number,
                max_results=args.max_results,
                query_text=self.last_issue_text,
            )
            formatted_matches: list[dict[str, Any]] = []
            for m in matches:
                entry: dict[str, Any] = {
                    "number": m["number"],
                    "state": m["state"],
                    "labels": m["labels"],
                    "html_url": m["html_url"],
                    "title": wrap_untrusted_data(f"issue#{m['number']}_title", m["title"], max_chars=300),
                }
                if "match_source" in m:
                    entry["match_source"] = m["match_source"]
                if "similarity_score" in m:
                    entry["similarity_score"] = m["similarity_score"]
                formatted_matches.append(entry)
            return {"matches": formatted_matches}

        if tool_name == "list_repo_files":
            entries = self.github.list_repo_files(args.path)
            return {"path": args.path, "entries": entries}

        if tool_name == "read_repo_file":
            file_info = self.github.read_repo_file(args.path)
            return {
                "path": file_info["path"],
                "size": file_info["size"],
                "content": wrap_untrusted_data(f"file:{file_info['path']}", file_info["content"], max_chars=8000),
            }

        if tool_name == "suggest_labels_and_priority":
            suggestion = {
                "issue_number": args.issue_number,
                "labels": list(args.labels),
                "priority": args.priority.value,
                "duplicate_of": args.duplicate_of,
                "rationale": redact_secrets(args.rationale),
            }
            self.latest_suggestion = suggestion
            return {"saved": True, "suggestion": suggestion}

        if tool_name == "draft_comment":
            safe_body = redact_secrets(args.body)
            self.latest_draft_comment = safe_body
            return {
                "saved": True,
                "issue_number": args.issue_number,
                "draft_comment_length": len(safe_body),
            }

        if tool_name == "apply_labels":
            return self.github.apply_labels(
                args.issue_number,
                args.labels,
                approved=self.approved,
            )

        if tool_name == "post_comment":
            return self.github.post_comment(
                args.issue_number,
                args.body,
                approved=self.approved,
            )

        raise ToolExecutionError(f"Unhandled tool: {tool_name}")
