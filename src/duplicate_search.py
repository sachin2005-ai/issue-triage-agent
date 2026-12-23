"""Shared semantic + keyword duplicate ranking with persistent SQLite embedding cache.

Used by both GitHubClient (live repo) and EvalGitHubClient (offline eval) so
both share the exact same cosine-similarity and merging logic.
The model still makes the final decision on whether a candidate is truly a duplicate.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from src.security import redact_secrets

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_CACHE_PATH = Path("data/embedding_cache.db")
DEFAULT_EMBEDDING_DIM = 768
DEFAULT_TOP_K_SEMANTIC = 5
MAX_EMBED_TEXT_CHARS = 2000


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def issue_text_for_embedding(title: str, body: str = "") -> str:
    """Build a compact text string representing an issue for embedding."""
    combined = f"{title.strip()}\n{body.strip()}".strip()
    return combined[:MAX_EMBED_TEXT_CHARS]


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_retryable_error(exc: Exception) -> bool:
    for attr in ("code", "status_code"):
        if getattr(exc, attr, None) in (429, 503):
            return True
    upper = str(exc).upper()
    return any(m in upper for m in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


class EmbeddingCache:
    """Caches embedding vectors in memory and SQLite keyed by (model, sha256(text))."""

    def __init__(self, cache_path: str | Path = DEFAULT_EMBEDDING_CACHE_PATH) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._memory: dict[tuple[str, str], list[float]] = {}
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.cache_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    model TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    PRIMARY KEY (model, text_hash)
                )
                """
            )

    def get(self, model: str, text: str) -> list[float] | None:
        key = (model, _text_hash(text))
        if key in self._memory:
            return self._memory[key]
        with self._connect() as conn:
            row = conn.execute(
                "SELECT vector_json FROM embeddings WHERE model = ? AND text_hash = ?",
                key,
            ).fetchone()
        if row is None:
            return None
        vec = [float(x) for x in json.loads(row[0])]
        self._memory[key] = vec
        return vec

    def put_many(self, model: str, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        rows = []
        for text, vec in items:
            h = _text_hash(text)
            self._memory[(model, h)] = vec
            rows.append((model, h, json.dumps(vec)))
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (model, text_hash, vector_json)
                VALUES (?, ?, ?)
                """,
                rows,
            )


class GeminiEmbedder:
    """Embeds issue texts with Gemini embeddings, caching results and retrying 429/503."""

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = DEFAULT_EMBEDDING_MODEL,
        output_dimensionality: int = DEFAULT_EMBEDDING_DIM,
        cache: EmbeddingCache | None = None,
        genai_client: Any | None = None,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.model = model.strip() or DEFAULT_EMBEDDING_MODEL
        self.output_dimensionality = int(output_dimensionality)
        self.cache = cache or EmbeddingCache()
        self.max_retries = max(0, min(int(max_retries), 3))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self._sleep = sleep_fn

        if genai_client is not None:
            self._client = genai_client
        else:
            if not api_key or api_key == "your_gemini_api_key_here":
                raise ValueError("GEMINI_API_KEY is required to compute embeddings.")
            self._client = genai.Client(api_key=api_key)

    def embed_texts(self, texts: list[str], *, task_type: str = "SEMANTIC_SIMILARITY") -> list[list[float]]:
        """Return embedding vectors for texts, fetching only cache misses from Gemini."""
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indices: dict[str, list[int]] = {}

        cache_key_model = f"{self.model}:{self.output_dimensionality}:{task_type}"
        for idx, raw in enumerate(texts):
            cleaned = (raw or "").strip()[:MAX_EMBED_TEXT_CHARS]
            if not cleaned:
                results[idx] = []
                continue
            cached = self.cache.get(cache_key_model, cleaned)
            if cached is not None:
                results[idx] = cached
            else:
                if cleaned not in missing_indices:
                    missing_indices[cleaned] = []
                    missing_texts.append(cleaned)
                missing_indices[cleaned].append(idx)

        if missing_texts:
            new_vectors = self._call_embed_with_retry(missing_texts, task_type=task_type)
            to_cache: list[tuple[str, list[float]]] = []
            for text_val, vec in zip(missing_texts, new_vectors):
                to_cache.append((text_val, vec))
                for idx in missing_indices[text_val]:
                    results[idx] = vec
            self.cache.put_many(cache_key_model, to_cache)

        return [vec if vec is not None else [] for vec in results]

    def _call_embed_with_retry(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        attempt = 0
        while True:
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.output_dimensionality,
                    ),
                )
                return [[float(v) for v in emb.values] for emb in response.embeddings]
            except Exception as exc:
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                delay = self.retry_base_delay * (2 ** attempt)
                attempt += 1
                self._sleep(delay)


def keyword_match_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    exclude_issue_number: int | None = None,
    max_results: int = 5,
) -> list[dict[str, Any]]:
    """Simple keyword overlap matcher used by EvalGitHubClient (and local tests)."""
    terms = [t.lower() for t in query.split() if len(t) >= 2]
    if not terms:
        return []
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in candidates:
        num = int(item["number"])
        if exclude_issue_number is not None and num == exclude_issue_number:
            continue
        haystack = f"{item.get('title', '')} {item.get('body', '')}".lower()
        score = sum(1 for t in terms if t in haystack)
        if score > 0:
            scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:max_results]]


def rank_duplicate_candidates(
    query_text: str,
    candidates: list[dict[str, Any]],
    *,
    keyword_matches: list[dict[str, Any]] | None = None,
    embedder: Any | None = None,
    exclude_issue_number: int | None = None,
    top_k_semantic: int = DEFAULT_TOP_K_SEMANTIC,
) -> list[dict[str, Any]]:
    """Combine top-K cosine-similarity matches with keyword matches in one shared place.

    Both GitHubClient and EvalGitHubClient call this function.
    The returned list contains candidate metadata only — the model decides
    whether any candidate is actually a duplicate.
    """
    filtered_candidates = [
        item
        for item in candidates
        if exclude_issue_number is None or int(item["number"]) != int(exclude_issue_number)
    ]
    keyword_list = [
        item
        for item in (keyword_matches or [])
        if exclude_issue_number is None or int(item["number"]) != int(exclude_issue_number)
    ]

    keyword_by_num: dict[int, dict[str, Any]] = {int(item["number"]): item for item in keyword_list}
    semantic_scores: dict[int, float] = {}
    top_semantic_items: list[tuple[float, dict[str, Any]]] = []

    if embedder is not None and query_text.strip() and filtered_candidates:
        try:
            texts = [query_text.strip()] + [
                issue_text_for_embedding(str(c.get("title", "")), str(c.get("body", "")))
                for c in filtered_candidates
            ]
            vectors = embedder.embed_texts(texts, task_type="SEMANTIC_SIMILARITY")
            if len(vectors) == len(texts) and vectors[0]:
                query_vec = vectors[0]
                scored_all: list[tuple[float, dict[str, Any]]] = []
                for cand, cand_vec in zip(filtered_candidates, vectors[1:]):
                    sim = cosine_similarity(query_vec, cand_vec)
                    num = int(cand["number"])
                    semantic_scores[num] = sim
                    scored_all.append((sim, cand))
                scored_all.sort(key=lambda pair: pair[0], reverse=True)
                top_semantic_items = scored_all[: max(1, int(top_k_semantic))]
        except Exception:
            # Graceful fallback to keyword matches if embedding API fails temporarily.
            top_semantic_items = []

    merged: dict[int, dict[str, Any]] = {}

    def _normalize_item(raw: dict[str, Any], source: str, sim: float | None) -> dict[str, Any]:
        num = int(raw["number"])
        entry: dict[str, Any] = {
            "number": num,
            "title": redact_secrets(str(raw.get("title", ""))),
            "state": str(raw.get("state", "open")),
            "labels": list(raw.get("labels", [])),
            "html_url": str(raw.get("html_url", "")),
            "match_source": source,
        }
        if sim is not None:
            entry["similarity_score"] = round(float(sim), 4)
        return entry

    # Add top-K semantic candidates first.
    for sim, cand in top_semantic_items:
        num = int(cand["number"])
        source = "both" if num in keyword_by_num else "semantic"
        merged[num] = _normalize_item(cand, source, sim)

    # Merge any keyword matches not already included in the top-K semantic list.
    for num, cand in keyword_by_num.items():
        if num in merged:
            merged[num]["match_source"] = "both"
        else:
            merged[num] = _normalize_item(cand, "keyword", semantic_scores.get(num))

    # Sort by cosine similarity descending (using "both" as a tie-breaker), keeping keyword-only hits included.
    ordered = sorted(
        merged.values(),
        key=lambda item: (
            round(float(item.get("similarity_score", -1.0)), 6),
            1 if item["match_source"] == "both" else 0,
        ),
        reverse=True,
    )
    return ordered
