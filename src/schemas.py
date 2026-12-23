"""Pydantic schemas for validating tool arguments and model outputs."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ALLOWED_TOOLS: tuple[str, ...] = (
    "read_issue",
    "search_duplicates",
    "list_repo_files",
    "read_repo_file",
    "suggest_labels_and_priority",
    "draft_comment",
    "apply_labels",
    "post_comment",
)

WRITE_TOOLS: frozenset[str] = frozenset({"apply_labels", "post_comment"})

ALLOWED_LABELS: tuple[str, ...] = (
    "bug",
    "enhancement",
    "documentation",
    "question",
    "duplicate",
    "good first issue",
    "help wanted",
    "performance",
    "security",
    "invalid",
    "wontfix",
    "needs-triage",
)


class Priority(str, Enum):
    """Supported issue priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class StrictModel(BaseModel):
    """Base model that rejects unexpected extra fields from the LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ReadIssueArgs(StrictModel):
    issue_number: int = Field(..., ge=1, description="GitHub issue number (>= 1).")


class SearchDuplicatesArgs(StrictModel):
    query: str = Field(..., min_length=2, max_length=200, description="Search keywords.")
    exclude_issue_number: int | None = Field(default=None, ge=1)
    max_results: int = Field(default=5, ge=1, le=10)


class ListRepoFilesArgs(StrictModel):
    path: str = Field(default="", max_length=300, description="Folder path inside the configured repo.")


class ReadRepoFileArgs(StrictModel):
    path: str = Field(..., min_length=1, max_length=300, description="File path inside the configured repo.")


class SuggestLabelsAndPriorityArgs(StrictModel):
    issue_number: int = Field(..., ge=1)
    labels: list[str] = Field(..., min_length=1, max_length=5)
    priority: Priority
    duplicate_of: int | None = Field(default=None, ge=1)
    rationale: str = Field(..., min_length=5, max_length=1000)

    @field_validator("labels")
    @classmethod
    def validate_labels(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        allowed_set = set(ALLOWED_LABELS)
        for raw in values:
            label = raw.strip().lower()
            if label not in allowed_set:
                raise ValueError(
                    f"Label {raw!r} is not allowed. Choose from: {', '.join(ALLOWED_LABELS)}"
                )
            if label not in normalized:
                normalized.append(label)
        return normalized


class DraftCommentArgs(StrictModel):
    issue_number: int = Field(..., ge=1)
    body: str = Field(..., min_length=10, max_length=4000)


class ApplyLabelsArgs(StrictModel):
    issue_number: int = Field(..., ge=1)
    labels: list[str] = Field(..., min_length=1, max_length=5)

    @field_validator("labels")
    @classmethod
    def validate_labels(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        allowed_set = set(ALLOWED_LABELS)
        for raw in values:
            label = raw.strip().lower()
            if label not in allowed_set:
                raise ValueError(
                    f"Label {raw!r} is not allowed. Choose from: {', '.join(ALLOWED_LABELS)}"
                )
            if label not in normalized:
                normalized.append(label)
        return normalized


class PostCommentArgs(StrictModel):
    issue_number: int = Field(..., ge=1)
    body: str = Field(..., min_length=5, max_length=4000)


class TriageResult(StrictModel):
    """Validated final summary returned after triaging one issue."""

    issue_number: int = Field(..., ge=1)
    labels: list[str] = Field(default_factory=list, max_length=5)
    priority: Priority = Priority.MEDIUM
    duplicate_of: int | None = Field(default=None, ge=1)
    rationale: str = Field(default="", max_length=1500)
    draft_comment: str = Field(default="", max_length=4000)
    status: Literal["completed", "max_steps_reached", "error"] = "completed"
    needs_human_review: bool = True

    @field_validator("labels")
    @classmethod
    def validate_labels(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        allowed_set = set(ALLOWED_LABELS)
        for raw in values:
            label = raw.strip().lower()
            if label not in allowed_set:
                raise ValueError(
                    f"Label {raw!r} is not allowed. Choose from: {', '.join(ALLOWED_LABELS)}"
                )
            if label not in normalized:
                normalized.append(label)
        return normalized


TOOL_ARG_SCHEMAS: dict[str, type[StrictModel]] = {
    "read_issue": ReadIssueArgs,
    "search_duplicates": SearchDuplicatesArgs,
    "list_repo_files": ListRepoFilesArgs,
    "read_repo_file": ReadRepoFileArgs,
    "suggest_labels_and_priority": SuggestLabelsAndPriorityArgs,
    "draft_comment": DraftCommentArgs,
    "apply_labels": ApplyLabelsArgs,
    "post_comment": PostCommentArgs,
}
