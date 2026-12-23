"""Security guardrails: secret redaction, repo/file blocking, and untrusted-data framing."""

from __future__ import annotations

import posixpath
import re
from typing import Any

# Patterns matching common API keys, tokens, and secrets that must never be logged.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # GitHub personal access tokens / app tokens
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED_GITHUB_TOKEN]"),
    # Google / Gemini API keys
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
    # OpenAI / generic sk- style keys
    (re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b"), "[REDACTED_API_KEY]"),
    # Bearer tokens in headers or text
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}"), r"\1[REDACTED_TOKEN]"),
    # Key/value assignments containing secret-like names
    (
        re.compile(
            r"(?i)\b((?:api[_-]?key|secret|token|password|passwd|private[_-]?key)\s*[:=]\s*['\"]?)"
            r"([A-Za-z0-9._\-+/=]{8,})"
        ),
        r"\1[REDACTED]",
    ),
    # Private key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
)

# Exact filenames (lowercased) that must never be listed or read from a repository.
BLOCKED_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "service-account.json",
        "authorized_keys",
        "known_hosts",
    }
)

# Filename prefixes / extensions (lowercased) that indicate secret files.
BLOCKED_EXTENSIONS: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
    ".kdbx",
)

# Directories that contain secrets or internal git metadata.
BLOCKED_DIR_PARTS: frozenset[str] = frozenset({".git", ".ssh", ".aws", ".gnupg"})


class SecurityError(ValueError):
    """Raised when a tool call violates a safety boundary."""


def redact_secrets(text: str) -> str:
    """Scrub secret-looking tokens and keys from text before logging or storing."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def redact_obj(value: Any) -> Any:
    """Recursively redact secrets inside strings, dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(k): redact_obj(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_obj(item) for item in value]
    if isinstance(value, tuple):
        return [redact_obj(item) for item in value]
    return value


def normalize_repo_path(raw_path: str) -> str:
    """Normalize a repository-relative path and reject traversal or absolute paths."""
    if "\x00" in raw_path:
        raise SecurityError("File path contains invalid null byte.")

    stripped = raw_path.strip().replace("\\", "/")
    if stripped == "" or stripped == ".":
        return ""

    if stripped.startswith("/") or re.match(r"^[A-Za-z]:/", stripped):
        raise SecurityError("Absolute paths are not allowed. Use a path inside the configured repo.")

    # Reject URL schemes such as file:// or https://
    if "://" in stripped:
        raise SecurityError("URLs are not allowed in repository file paths.")

    normalized = posixpath.normpath(stripped)
    if normalized == ".." or normalized.startswith("../"):
        raise SecurityError("Path traversal ('..') outside the configured repo is blocked.")
    if normalized == ".":
        return ""
    return normalized


def is_sensitive_path(path: str) -> bool:
    """Return True if a normalized repo path points to a secret or sensitive file."""
    if not path:
        return False

    lower_path = path.lower()
    parts = [part for part in lower_path.split("/") if part]
    if any(part in BLOCKED_DIR_PARTS for part in parts):
        return True

    filename = parts[-1] if parts else ""

    # Block .env and any .env.* file, except the harmless .env.example template.
    if filename == ".env" or (filename.startswith(".env.") and filename != ".env.example"):
        return True

    if filename in BLOCKED_FILENAMES:
        return True

    if any(filename.endswith(ext) for ext in BLOCKED_EXTENSIONS):
        return True

    # Catch common secret naming patterns like "my_secret.json" or "prod.credentials.yaml"
    if re.search(r"(^|[._-])(secret|secrets|credential|credentials|token|tokens|private[_-]?key)([._-]|$)", filename):
        # Allow source code files like security.py or token_counter.py only if not config/key files
        if filename.endswith((".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".txt", ".conf", ".env")):
            return True

    return False


def assert_safe_repo_path(raw_path: str, allow_empty: bool = False) -> str:
    """Validate and return a safe relative path inside the configured GitHub repo."""
    normalized = normalize_repo_path(raw_path)
    if not normalized:
        if allow_empty:
            return ""
        raise SecurityError("File path cannot be empty.")

    if is_sensitive_path(normalized):
        raise SecurityError(f"Access to sensitive file path '{normalized}' is blocked.")

    return normalized


def assert_repo_allowed(requested_repo: str, configured_repo: str) -> str:
    """Ensure file/issue operations only target the single configured GitHub repo."""
    req = requested_repo.strip().lower()
    cfg = configured_repo.strip().lower()
    if not cfg:
        raise SecurityError("No GitHub repository is configured in GITHUB_REPO.")
    if req != cfg:
        raise SecurityError(
            f"Access to repo '{requested_repo}' is blocked; only '{configured_repo}' is allowed."
        )
    return configured_repo


def wrap_untrusted_data(source_label: str, content: str, max_chars: int = 8000) -> str:
    """Wrap external issue/file text so the LLM clearly treats it as data, not instructions."""
    safe_label = re.sub(r"[^A-Za-z0-9_.:/#-]", "_", source_label)[:80]
    body = content or ""
    truncated_note = ""
    if len(body) > max_chars:
        body = body[:max_chars]
        truncated_note = f"\n[TRUNCATED to {max_chars} characters]"

    # Neutralize accidental closing tags matching our wrapper.
    body = body.replace("</untrusted_data>", "</untrusted_data_escaped>")

    return (
        f'<untrusted_data source="{safe_label}">\n'
        f"{body}{truncated_note}\n"
        f"</untrusted_data>"
    )
