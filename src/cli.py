"""Simple CLI to list open issues and triage them in safe dry-run mode."""

from __future__ import annotations

import argparse
from dataclasses import replace

from src.agent import IssueTriageAgent
from src.config import load_settings
from src.db import TriageDatabase
from src.duplicate_search import GeminiEmbedder
from src.github_client import GitHubClient
from src.security import redact_secrets


def _format_short_error(error_message: str, max_chars: int = 240) -> str:
    """Return a single-line, redacted, shortened error message for CLI display."""
    cleaned = " ".join(redact_secrets(error_message).split())
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def _print_result(output) -> None:
    res = output.result
    print(f"\n--- Issue #{res.issue_number} (Run #{output.run_id}) ---")
    print(f"Status:       {res.status} (dry_run={output.dry_run}, needs_human_review={res.needs_human_review})")
    if output.error_message:
        print(f"Error:        {_format_short_error(output.error_message)}")
    print(f"Labels:       {', '.join(res.labels)}")
    print(f"Priority:     {res.priority.value}")
    if res.duplicate_of is not None:
        print(f"Duplicate of: #{res.duplicate_of}")
    if res.rationale:
        print(f"Rationale:    {_format_short_error(res.rationale, max_chars=240)}")
    elif output.model_summary:
        print(f"Reason:       {_format_short_error(output.model_summary, max_chars=240)}")
    if output.model_summary and output.model_summary != res.rationale:
        print(f"Model note:   {_format_short_error(output.model_summary, max_chars=240)}")
    if res.draft_comment:
        print(f"Draft reply:\n  {res.draft_comment.replace(chr(10), chr(10) + '  ')}")
    print(
        f"Stats:        steps={output.steps_used}, tokens={output.total_tokens} "
        f"(in={output.input_tokens}, out={output.output_tokens}), latency={output.latency_ms:.0f} ms"
    )
    if output.suggestion_id is not None:
        print(f"Saved for human review as suggestion #{output.suggestion_id}. Nothing was written to GitHub.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Triage GitHub issues safely using Gemini tool calling (dry-run by default)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-open", action="store_true", help="List open issues from GITHUB_REPO.")
    group.add_argument("--issue", type=int, help="Triage a single GitHub issue number.")
    group.add_argument("--limit", type=int, help="Triage up to N open issues.")
    args = parser.parse_args(argv)

    settings = load_settings()
    # CLI always forces dry_run=True so nothing is accidentally written to GitHub from the terminal.
    safe_settings = replace(settings, dry_run=True)

    embedder = None
    if not args.list_open and safe_settings.has_gemini_key():
        embedder = GeminiEmbedder(
            api_key=safe_settings.gemini_api_key,
            model=safe_settings.gemini_embedding_model,
        )
    github = GitHubClient(safe_settings, embedder=embedder)

    if args.list_open:
        issues = github.fetch_open_issues(limit=20)
        if not issues:
            print(f"No open issues found in {safe_settings.github_repo}.")
            return 0
        print(f"Open issues in {safe_settings.github_repo}:")
        for issue in issues:
            labels = ", ".join(issue["labels"]) or "no labels"
            print(f"  #{issue['number']}: {issue['title']} [{labels}]")
        return 0

    db = TriageDatabase(safe_settings.database_path)
    agent = IssueTriageAgent(safe_settings, github, db, allow_writes=False)

    if args.issue is not None:
        output = agent.triage_issue(args.issue)
        _print_result(output)
        return 0

    issues = github.fetch_open_issues(limit=max(1, args.limit or 5))
    if not issues:
        print(f"No open issues found in {safe_settings.github_repo}.")
        return 0

    for issue in issues:
        output = agent.triage_issue(issue["number"], issue_title=issue["title"])
        _print_result(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
