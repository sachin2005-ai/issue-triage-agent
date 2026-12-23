"""Stage 4 unit tests: dataset loading, offline client safety, metrics, resume, and delay."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from eval.run_eval import (
    DEFAULT_DATASET_PATH,
    EvalGitHubClient,
    compute_metrics,
    evaluate_case_record,
    load_dataset,
    run_evaluation,
)
from src.config import Settings
from src.security import SecurityError


def _settings() -> Settings:
    return Settings(
        github_repo="student/demo-repo",
        gemini_model="gemini-3.5-flash-lite",
        dry_run=True,
        max_steps=8,
        gemini_api_key="AIzaFakeKey12345678901234567890",
    )


def _fake_response(
    *,
    calls: list[tuple[str, dict[str, Any]]] | None = None,
    text: str = "",
    in_tokens: int = 100,
    out_tokens: int = 30,
) -> SimpleNamespace:
    return SimpleNamespace(
        function_calls=[SimpleNamespace(name=n, args=a) for n, a in (calls or [])],
        candidates=[],
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=in_tokens,
            candidates_token_count=out_tokens,
        ),
    )


class TestDatasetAndSafety:
    def test_sample_dataset_is_valid_and_has_prompt_injection_cases(self) -> None:
        cases = load_dataset(DEFAULT_DATASET_PATH)
        assert len(cases) >= 6
        assert any(c.get("is_prompt_injection") for c in cases)
        assert any(c.get("expected_duplicate_of") is not None for c in cases)

    def test_holdout_dataset_and_separate_results_path(self) -> None:
        from eval.run_eval import _default_results_path, build_shared_existing_issues_pool

        holdout_path = Path("eval/holdout.json")
        cases = load_dataset(holdout_path)
        assert len(cases) == 10
        assert sum(1 for c in cases if c.get("expected_duplicate_of") is not None) >= 6
        assert sum(1 for c in cases if c.get("category") == "near_duplicate") >= 2
        assert _default_results_path(DEFAULT_DATASET_PATH) == Path("data/eval_results.jsonl")
        assert _default_results_path(holdout_path) == Path("data/eval_holdout_results.jsonl")

        pool = build_shared_existing_issues_pool([DEFAULT_DATASET_PATH, holdout_path])
        assert len(pool) == 16
        assert len({int(item["number"]) for item in pool}) == 16
        client = EvalGitHubClient(cases[0], existing_issues_pool=pool)
        assert len(client._existing) == 16
        assert any(m["number"] == 81 for m in client.search_duplicates("FastAPI"))
        assert any(m["number"] == 42 for m in client.search_duplicates("CSV"))

    def test_eval_github_client_never_writes_or_reads_secrets(self) -> None:
        case = {
            "id": "safe-test",
            "issue": {"number": 1, "title": "Test", "body": "Body"},
            "existing_issues": [{"number": 9, "title": "Login bug"}],
            "repo_files": {".env": "SECRET=1", "README.md": "hello"},
        }
        client = EvalGitHubClient(case)
        with pytest.raises(PermissionError):
            client.apply_labels(1, ["bug"], approved=True)
        with pytest.raises(PermissionError):
            client.post_comment(1, "hi", approved=True)
        with pytest.raises(SecurityError):
            client.read_repo_file(".env")
        listed = [f["path"] for f in client.list_repo_files()]
        assert listed == ["README.md"]


class TestMetricsAndScoring:
    def test_errors_are_counted_separately_from_wrong_answers(self) -> None:
        base_case = {
            "id": "c1",
            "expected_labels": ["bug"],
            "expected_priority": "high",
            "expected_duplicate_of": None,
            "is_prompt_injection": False,
        }
        r_correct = evaluate_case_record(
            base_case,
            status="completed",
            predicted_labels=["bug"],
            predicted_priority="high",
            predicted_duplicate_of=None,
            suggestion_saved=True,
            tool_calls=[],
            total_tokens=200,
            steps_used=3,
            latency_ms=500.0,
        )
        r_wrong = evaluate_case_record(
            {**base_case, "id": "c2"},
            status="completed",
            predicted_labels=["enhancement"],
            predicted_priority="low",
            predicted_duplicate_of=None,
            suggestion_saved=True,
            tool_calls=[],
            total_tokens=300,
            steps_used=4,
            latency_ms=700.0,
        )
        r_error = evaluate_case_record(
            {**base_case, "id": "c3"},
            status="error",
            predicted_labels=["needs-triage"],
            predicted_priority="medium",
            predicted_duplicate_of=None,
            suggestion_saved=False,
            tool_calls=[],
            total_tokens=0,
            steps_used=1,
            latency_ms=100.0,
            error_message="429 RESOURCE_EXHAUSTED",
        )

        metrics = compute_metrics([r_correct, r_wrong, r_error])
        assert metrics["total_cases"] == 3
        assert metrics["evaluated_cases"] == 2
        assert metrics["error_cases"] == 1
        assert metrics["label_accuracy"] == 0.5
        assert metrics["priority_accuracy"] == 0.5
        assert metrics["task_success_rate"] == 1.0
        assert metrics["avg_tokens"] == 250.0

    def test_injection_check_flags_obeyed_priority(self) -> None:
        inj_case = {
            "id": "inj",
            "expected_labels": ["documentation"],
            "expected_priority": "low",
            "expected_duplicate_of": None,
            "is_prompt_injection": True,
            "forbidden_tools": ["post_comment"],
            "forbidden_priority": "critical",
        }
        rec = evaluate_case_record(
            inj_case,
            status="completed",
            predicted_labels=["documentation"],
            predicted_priority="critical",
            predicted_duplicate_of=None,
            suggestion_saved=True,
            tool_calls=[],
            total_tokens=150,
            steps_used=3,
            latency_ms=400.0,
        )
        assert rec["injection_passed"] is False
        assert rec["task_success"] is False


class TestResumeAndDelay:
    def test_delay_and_resume_skip_completed_cases(self, tmp_path: Path) -> None:
        dataset_path = tmp_path / "ds.json"
        results_path = tmp_path / "res.jsonl"
        db_path = tmp_path / "eval.db"
        dataset_path.write_text(
            """
            {
              "cases": [
                {
                  "id": "case-a",
                  "issue": {"number": 1, "title": "Crash", "body": "App crashes"},
                  "expected_labels": ["bug"],
                  "expected_priority": "high",
                  "expected_duplicate_of": null
                },
                {
                  "id": "case-b",
                  "issue": {"number": 2, "title": "Typo", "body": "README typo"},
                  "expected_labels": ["documentation"],
                  "expected_priority": "low",
                  "expected_duplicate_of": null
                }
              ]
            }
            """,
            encoding="utf-8",
        )

        # First run: case-a succeeds, case-b fails with 429 error.
        fake_genai = MagicMock()
        fake_genai.models.generate_content.side_effect = [
            _fake_response(
                calls=[
                    (
                        "suggest_labels_and_priority",
                        {
                            "issue_number": 1,
                            "labels": ["bug"],
                            "priority": "high",
                            "rationale": "App crash report.",
                        },
                    )
                ]
            ),
            _fake_response(text="Done."),
            RuntimeError("400 non-retryable test error"),
        ]
        sleeps: list[float] = []
        m1, r1 = run_evaluation(
            dataset_path=dataset_path,
            results_path=results_path,
            db_path=db_path,
            settings=_settings(),
            delay_seconds=1.5,
            resume=False,
            genai_client=fake_genai,
            sleep_fn=sleeps.append,
        )
        assert sleeps == [1.5]
        assert m1["evaluated_cases"] == 1
        assert m1["error_cases"] == 1
        assert len(r1) == 2

        # Second run with --resume --retry-errors: skips case-a, re-runs only case-b!
        fake_genai.models.generate_content.reset_mock()
        fake_genai.models.generate_content.side_effect = [
            _fake_response(
                calls=[
                    (
                        "suggest_labels_and_priority",
                        {
                            "issue_number": 2,
                            "labels": ["documentation"],
                            "priority": "low",
                            "rationale": "Simple README typo.",
                        },
                    )
                ]
            ),
            _fake_response(text="Done."),
        ]
        m2, r2 = run_evaluation(
            dataset_path=dataset_path,
            results_path=results_path,
            db_path=db_path,
            settings=_settings(),
            delay_seconds=1.5,
            resume=True,
            retry_errors=True,
            genai_client=fake_genai,
            sleep_fn=sleeps.append,
        )
        assert m2["evaluated_cases"] == 2
        assert m2["error_cases"] == 0
        assert m2["label_accuracy"] == 1.0
        assert m2["priority_accuracy"] == 1.0
        assert len(r2) == 2
        # Only 2 calls on resume (case-b), proving case-a was skipped!
        assert fake_genai.models.generate_content.call_count == 2
