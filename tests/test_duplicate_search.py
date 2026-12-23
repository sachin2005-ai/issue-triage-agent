"""Unit tests for shared embedding + keyword duplicate ranking and cache."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from eval.run_eval import EvalGitHubClient
from src.config import Settings
from src.duplicate_search import (
    EmbeddingCache,
    GeminiEmbedder,
    cosine_similarity,
    rank_duplicate_candidates,
)
from src.github_client import GitHubClient


class _FakeEmbedder:
    """Deterministic toy embedder mapping keywords to 3D vectors."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_texts(self, texts: list[str], *, task_type: str = "SEMANTIC_SIMILARITY") -> list[list[float]]:
        self.calls += 1
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            if any(w in low for w in ("jwt", "token", "sign-in", "re-authenticate", "session")):
                vecs.append([1.0, 0.0, 0.0])
            elif any(w in low for w in ("ram", "memory", "polling", "unmount")):
                vecs.append([0.0, 1.0, 0.0])
            elif any(w in low for w in ("css", "margin", "button")):
                vecs.append([0.0, 0.0, 1.0])
            else:
                vecs.append([0.2, 0.2, 0.2])
        return vecs


class TestDuplicateSearch:
    def test_cosine_similarity_basic(self) -> None:
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
        assert cosine_similarity([], []) == 0.0

    def test_embedding_cache_avoids_repeat_api_calls(self, tmp_path: Path) -> None:
        fake_client = MagicMock()
        fake_client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.5, 0.5]),
                SimpleNamespace(values=[0.1, 0.9]),
            ]
        )
        cache = EmbeddingCache(tmp_path / "cache.db")
        embedder = GeminiEmbedder(genai_client=fake_client, cache=cache, sleep_fn=lambda _: None)

        v1 = embedder.embed_texts(["issue one", "issue two"])
        assert len(v1) == 2
        assert fake_client.models.embed_content.call_count == 1

        # Second call with same texts hits memory/SQLite cache -> zero extra API calls.
        v2 = embedder.embed_texts(["issue one", "issue two"])
        assert v2 == v1
        assert fake_client.models.embed_content.call_count == 1

        # Fresh instance backed by same SQLite file also hits disk cache!
        embedder2 = GeminiEmbedder(genai_client=fake_client, cache=EmbeddingCache(tmp_path / "cache.db"))
        v3 = embedder2.embed_texts(["issue one"])
        assert v3 == [[0.5, 0.5]]
        assert fake_client.models.embed_content.call_count == 1

    def test_shared_ranker_combines_top_five_semantic_and_keyword_matches(self) -> None:
        candidates = [
            {"number": 1, "title": "JWT access token expires prematurely", "state": "open", "labels": ["bug"]},
            {"number": 2, "title": "Footer typo one", "state": "open", "labels": ["documentation"]},
            {"number": 3, "title": "Footer typo two", "state": "open", "labels": ["documentation"]},
            {"number": 4, "title": "Footer typo three", "state": "open", "labels": ["documentation"]},
            {"number": 5, "title": "Footer typo four", "state": "open", "labels": ["documentation"]},
            {"number": 6, "title": "Footer typo five", "state": "open", "labels": ["documentation"]},
            {"number": 7, "title": "CSS button margin keyword match", "state": "closed", "labels": []},
        ]
        # Candidate #7 has sim=0.0 (outside top 5 semantic) and is included via keyword_matches.
        ranked = rank_duplicate_candidates(
            "Getting kicked back to sign-in page while typing",
            candidates,
            keyword_matches=[candidates[6]],
            embedder=_FakeEmbedder(),
            exclude_issue_number=999,
            top_k_semantic=5,
        )
        numbers = [r["number"] for r in ranked]
        assert numbers[0] == 1
        assert ranked[0]["match_source"] == "semantic"
        assert ranked[0]["similarity_score"] == pytest.approx(1.0)
        assert 7 in numbers
        assert next(r for r in ranked if r["number"] == 7)["match_source"] == "keyword"
        # Top 5 semantic + 1 extra keyword hit = 6 unique merged items.
        assert len(ranked) == 6

    def test_shared_ranker_falls_back_to_keywords_on_embed_error(self) -> None:
        broken_embedder = MagicMock()
        broken_embedder.embed_texts.side_effect = RuntimeError("503 UNAVAILABLE")
        cand = {"number": 42, "title": "CSV export crash", "state": "open", "labels": ["bug"]}
        ranked = rank_duplicate_candidates(
            "CSV crash",
            [cand],
            keyword_matches=[cand],
            embedder=broken_embedder,
        )
        assert len(ranked) == 1
        assert ranked[0]["number"] == 42
        assert ranked[0]["match_source"] == "keyword"

    def test_eval_and_github_clients_both_use_shared_ranker(self) -> None:
        embedder = _FakeEmbedder()
        case = {
            "id": "dup",
            "issue": {"number": 118, "title": "Kicked back to sign-in", "body": "Must re-authenticate"},
            "existing_issues": [
                {"number": 71, "title": "JWT access token expires prematurely", "state": "open", "labels": ["bug"]},
                {"number": 72, "title": "CSS button margin wrong", "state": "open", "labels": ["bug"]},
            ],
        }
        eval_client = EvalGitHubClient(case, embedder=embedder)
        eval_matches = eval_client.search_duplicates("kicked back", exclude_issue_number=118)
        assert eval_matches[0]["number"] == 71
        assert eval_matches[0]["match_source"] == "semantic"

        # Real GitHubClient with mocked HTTP session uses the exact same shared ranker.
        session = MagicMock()
        search_resp = MagicMock(status_code=200, text="ok")
        search_resp.json.return_value = {"items": []}
        list_resp = MagicMock(status_code=200, text="ok")
        list_resp.json.return_value = [
            {"number": 118, "title": "Kicked back to sign-in", "body": "Must re-authenticate", "state": "open", "labels": [], "html_url": "u118"},
            {"number": 71, "title": "JWT access token expires prematurely", "body": "", "state": "open", "labels": [{"name": "bug"}], "html_url": "u71"},
            {"number": 72, "title": "CSS button margin wrong", "body": "", "state": "open", "labels": [{"name": "bug"}], "html_url": "u72"},
        ]
        session.request.side_effect = [search_resp, list_resp]

        settings = Settings(github_repo="student/demo-repo", dry_run=True)
        gh_client = GitHubClient(settings, session=session, embedder=embedder)
        gh_matches = gh_client.search_duplicates(
            "kicked back",
            exclude_issue_number=118,
            query_text="Kicked back to sign-in\nMust re-authenticate",
        )
        assert gh_matches[0]["number"] == 71
        assert gh_matches[0]["match_source"] == "semantic"
        # Read-only GET requests only (no writes to GitHub).
        assert all(call.kwargs["method"] == "GET" for call in session.request.call_args_list)
