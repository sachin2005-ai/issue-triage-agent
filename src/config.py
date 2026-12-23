"""Safe configuration loader reading settings from environment / .env."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
HARD_MAX_STEPS = 8
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_DATABASE_PATH = "data/triage.db"


def _parse_bool(raw: str | None, default: bool = True) -> bool:
    """Parse common boolean strings safely, defaulting to a safe value."""
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_max_steps(raw: str | None) -> int:
    """Parse MAX_STEPS and clamp it to [1, HARD_MAX_STEPS]."""
    if raw is None or raw.strip() == "":
        return HARD_MAX_STEPS
    try:
        steps = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"MAX_STEPS must be an integer, got {raw!r}") from exc
    if steps < 1:
        return 1
    if steps > HARD_MAX_STEPS:
        return HARD_MAX_STEPS
    return steps


def validate_repo_format(repo: str) -> str:
    """Validate that a repository string looks like 'owner/repo'."""
    cleaned = repo.strip()
    if not cleaned or not REPO_PATTERN.match(cleaned) or ".." in cleaned:
        raise ValueError(
            "GITHUB_REPO must be in 'owner/repo' format (e.g., 'octocat/hello-world')."
        )
    return cleaned


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the issue triage agent.

    Secrets use repr=False so they are never accidentally printed in logs or tracebacks.
    """

    github_repo: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_embedding_model: str = DEFAULT_GEMINI_EMBEDDING_MODEL
    dry_run: bool = True
    max_steps: int = HARD_MAX_STEPS
    database_path: Path = Path(DEFAULT_DATABASE_PATH)
    gemini_api_key: str = field(default="", repr=False)
    github_token: str = field(default="", repr=False)

    def require_github_repo(self) -> str:
        """Return the configured GitHub repo or raise if missing/invalid."""
        return validate_repo_format(self.github_repo)

    def has_gemini_key(self) -> bool:
        """Return True when a Gemini API key appears to be configured."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    def has_github_token(self) -> bool:
        """Return True when a GitHub token appears to be configured."""
        token = self.github_token.strip()
        return bool(token) and token != "your_github_token_here"


def load_settings(env_path: str | Path | None = None, override: bool = False) -> Settings:
    """Load settings from an optional .env file and the current environment."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=override)
    else:
        load_dotenv(override=override)

    repo_raw = os.getenv("GITHUB_REPO", "").strip()
    if repo_raw:
        repo_raw = validate_repo_format(repo_raw)

    model_raw = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    embed_model_raw = (
        os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL).strip()
        or DEFAULT_GEMINI_EMBEDDING_MODEL
    )
    db_raw = os.getenv("DATABASE_PATH", DEFAULT_DATABASE_PATH).strip() or DEFAULT_DATABASE_PATH

    return Settings(
        github_repo=repo_raw,
        gemini_model=model_raw,
        gemini_embedding_model=embed_model_raw,
        dry_run=_parse_bool(os.getenv("DRY_RUN"), default=True),
        max_steps=_parse_max_steps(os.getenv("MAX_STEPS")),
        database_path=Path(db_raw),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        github_token=os.getenv("GITHUB_TOKEN", "").strip(),
    )
