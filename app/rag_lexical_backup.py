"""Minimal in-memory RAG: chunking, lexical retrieval, context assembly."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import requests
import fitz
from pypdf import PdfReader

SOURCE_TITLES_PATH = Path("data/papers/source_titles.json")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class RAGResult:
    query: str
    chunks: list[Chunk]
    scores: list[float]

    @property
    def context_block(self) -> str:
        parts: list[str] = []
        for ch, score in zip(self.chunks, self.scores, strict=True):
            parts.append(f"[{ch.id}] (score={score:.4f})\n{ch.text}")
        return "\n\n".join(parts)


def _cosine_dense(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _term_freq(tokens: list[str]) -> dict[str, float]:
    if not tokens:
        return {}
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    n = len(tokens)
    return {k: v / n for k, v in counts.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a.get(k, 0.0) * v for k, v in b.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def chunk_text(
    text: str,
    *,
    chunk_size: int = 500,
    overlap: int = 50,
    source_id: str = "doc",
    metadata: dict[str, str] | None = None,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    step = max(1, chunk_size - overlap)
    out: list[Chunk] = []
    pos = 0
    idx = 0
    n = len(text)
    while pos < n:
        piece = text[pos : pos + chunk_size].strip()
        if piece:
            out.append(Chunk(id=f"{source_id}:{idx}", text=piece, metadata=metadata or {}))
            idx += 1
        pos += step
    return out


class LexicalIndex:
    """Tiny bag-of-words index; good enough for demos without embedding models."""

    def __init__(self, chunks: Sequence[Chunk] | None = None) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[dict[str, float]] = []
        if chunks:
            self.add_chunks(chunks)

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        for c in chunks:
            self._chunks.append(c)
            self._vectors.append(_term_freq(tokenize(c.text)))

    def search(self, query: str, k: int = 5) -> RAGResult:
        qv = _term_freq(tokenize(query))
        scored: list[tuple[Chunk, float]] = [
            (self._chunks[i], _cosine(qv, self._vectors[i]))
            for i in range(len(self._chunks))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[: max(0, k)]
        chunks = [c for c, _ in top]
        scores = [s for _, s in top]
        return RAGResult(query=query, chunks=chunks, scores=scores)


def build_index_from_text(
    text: str,
    *,
    source_id: str = "doc",
    chunk_size: int = 500,
    overlap: int = 50,
) -> LexicalIndex:
    return LexicalIndex(chunk_text(text, chunk_size=chunk_size, overlap=overlap, source_id=source_id))


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


@lru_cache(maxsize=1)
def load_source_title_overrides(path: str = str(SOURCE_TITLES_PATH)) -> dict[str, str]:
    """Load optional source title overrides keyed by filename stem."""
    titles_path = Path(path)
    if not titles_path.exists() or not titles_path.is_file():
        return {}
    try:
        raw = json.loads(titles_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    overrides: dict[str, str] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, str) and value.strip():
            overrides[key] = value.strip()
    return overrides


def resolve_source_title(stem: str, overrides: dict[str, str]) -> str:
    """Map filename stem to human-readable citation label."""
    if stem in overrides:
        return overrides[stem]
    pretty = stem.replace("_", " ").replace("-", " ").strip()
    pretty = re.sub(r"\s+", " ", pretty)
    return pretty or "unknown source"


def load_notes(folder: str = "data/papers/notes") -> str:
    """Load curated markdown notes and return one combined text block."""
    base = Path(folder)
    if not base.exists() or not base.is_dir():
        return ""
    texts: list[str] = []
    for note_path in sorted(base.glob("*.md")):
        content = _read_text_file(note_path)
        if content:
            texts.append(content)
    return "\n\n".join(texts)


def load_note_documents(folder: str = "data/papers/notes") -> list[tuple[str, str]]:
    """Return list of (title, text) loaded from markdown notes."""
    base = Path(folder)
    if not base.exists() or not base.is_dir():
        return []
    title_overrides = load_source_title_overrides()
    docs: list[tuple[str, str]] = []
    for note_path in sorted(base.glob("*.md")):
        content = _read_text_file(note_path)
        if content:
            docs.append((resolve_source_title(note_path.stem, title_overrides), content))
    return docs


@lru_cache(maxsize=1)
def load_raw_documents(folder: str = "data/papers/raw") -> list[tuple[str, str]]:
    """Load text from PDF files in raw papers folder (recursive)."""
    base = Path(folder)
    if not base.exists() or not base.is_dir():
        return []
    title_overrides = load_source_title_overrides()
    docs: list[tuple[str, str]] = []
    for pdf_path in sorted(base.rglob("*.pdf")):
        page_chunks: list[str] = []
        try:
            with fitz.open(str(pdf_path)) as doc:
                for page in doc:
                    page_text = page.get_text("text").strip()
                    if page_text:
                        page_chunks.append(page_text)
        except Exception:
            try:
                reader = PdfReader(str(pdf_path))
            except Exception:
                continue
            for page in reader.pages:
                try:
                    page_text = page.extract_text() or ""
                except Exception:
                    page_text = ""
                page_text = page_text.strip()
                if page_text:
                    page_chunks.append(page_text)
        if page_chunks:
            docs.append(
                (resolve_source_title(pdf_path.stem, title_overrides), "\n\n".join(page_chunks))
            )
    return docs


def build_index_from_documents(
    documents: Sequence[tuple[str, str]],
    *,
    source_id: str,
    chunk_size: int,
    overlap: int,
) -> LexicalIndex:
    return LexicalIndex(
        build_chunks_from_documents(
            documents,
            source_id=source_id,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    )


def build_chunks_from_documents(
    documents: Sequence[tuple[str, str]],
    *,
    source_id: str,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for title, text in documents:
        chunks.extend(
            chunk_text(
                text,
                chunk_size=chunk_size,
                overlap=overlap,
                source_id=source_id,
                metadata={"title": title},
            )
        )
    return chunks


@lru_cache(maxsize=4096)
def _embed_text_ollama_cached(model: str, text: str) -> tuple[float, ...] | None:
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    url = f"{host}/api/embeddings"
    payload = {"model": model, "prompt": text}
    try:
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException:
        return None
    emb = data.get("embedding")
    if not isinstance(emb, list) or not emb:
        return None
    try:
        return tuple(float(x) for x in emb)
    except (TypeError, ValueError):
        return None


def search_with_embeddings(
    chunks: Sequence[Chunk],
    query: str,
    *,
    model: str,
    k: int,
) -> RAGResult | None:
    qv = _embed_text_ollama_cached(model, query)
    if not qv:
        return None
    scored: list[tuple[Chunk, float]] = []
    for ch in chunks:
        cv = _embed_text_ollama_cached(model, ch.text)
        if not cv:
            continue
        scored.append((ch, _cosine_dense(qv, cv)))
    if not scored:
        return None
    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[: max(0, k)]
    return RAGResult(
        query=query,
        chunks=[c for c, _ in top],
        scores=[s for _, s in top],
    )


DEFAULT_CORPUS = """
LEO and Earth observation. Low Earth Orbit (LEO) missions study our planet from a few hundred
kilometers altitude. Instruments measure land cover, oceans, atmosphere, ice sheets, and human
activity. LEO satellites support weather prediction, disaster response, and climate monitoring by
revisiting the same regions frequently. Science teams combine multispectral imagery with ground
truth to track deforestation, urban growth, and agricultural stress.

Soil formation and microbes. Soil forms as rock weathers and organic matter accumulates. Microbial
colonization is central: bacteria and fungi break down plant litter, release nutrients, and produce
sticky compounds that bind mineral particles into aggregates. Those aggregates improve porosity and
water retention, which stabilizes habitats for further microbial communities. Over time, repeated
cycles of growth, death, and decomposition build humus and structure typical of fertile topsoil.
""".strip()


@dataclass
class RagSource:
    id: str
    title: str
    text: str
    score: float


@dataclass
class RagAnswer:
    answer: str
    sources: list[RagSource]
    uncertainty: float
    model_used: str
    generation_mode: str


def _uncertainty_from_scores(scores: list[float]) -> float:
    if not scores:
        return 1.0
    top = max(scores)
    return round(max(0.0, min(1.0, 1.0 - top)), 4)


def _synthesize_answer(result: RAGResult) -> str:
    if not result.chunks:
        return "No passages in the knowledge base matched this query."
    parts: list[str] = []
    for ch, score in zip(result.chunks, result.scores, strict=True):
        if score <= 0.0:
            continue
        t = ch.text.strip()
        if t and t not in parts:
            parts.append(t)
    if not parts:
        return "No confident lexical overlap with the knowledge base."
    text = " ".join(parts[:3])
    if len(text) > 900:
        text = text[:897] + "..."
    return text


def _build_grounded_prompt(query: str, sources: list[RagSource]) -> str:
    if not sources:
        return (
            "You are Leo Mind, a helpful scientific assistant.\n"
            "No supporting context was retrieved. Be transparent that evidence is missing.\n\n"
            f"Question: {query}\n\n"
            "Return a concise answer in 3-6 sentences."
        )
    context_lines = [
        f"[{s.title} | {s.id}] score={s.score:.4f}\n{s.text}" for s in sources if s.score > 0.0
    ]
    if not context_lines:
        context_lines = [f"[{s.title} | {s.id}] score={s.score:.4f}\n{s.text}" for s in sources]
    context = "\n\n".join(context_lines)
    return (
        "You are Leo Mind, a grounded scientific assistant.\n"
        "Use only the provided context.\n"
        "If the context supports the answer, state that directly.\n"
        "Only say the evidence is insufficient if the retrieved snippets truly do not address the question.\n"
        "Do not contradict the provided sources.\n"
        "Do not invent citations.\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{context}\n\n"
        "Return this exact structure:\n"
        "1) A concise answer in 2-4 sentences\n"
        "2) 2 evidence bullets with source title and chunk id\n"
        "3) One short uncertainty note only if needed."
    )


def _generate_with_ollama(prompt: str, *, model: str) -> str | None:
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    url = f"{host}/api/generate"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
        },
    }
    try:
        response = requests.post(url, json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException:
        return None
    answer = str(data.get("response", "")).strip()
    return answer or None


def answer_query(
    query: str,
    top_k: int = 3,
    *,
    corpus: str | None = None,
    chunk_size: int = 500,
    overlap: int = 50,
) -> RagAnswer:
    """Retrieve chunks and generate a grounded answer via Ollama (fallback to extractive text)."""
    chunks: list[Chunk]
    notes_docs = load_note_documents()
    raw_docs = load_raw_documents()
    if corpus and corpus.strip():
        chunks = chunk_text(
            corpus.strip(),
            source_id="input",
            chunk_size=chunk_size,
            overlap=overlap,
        )
    elif notes_docs:
        chunks = build_chunks_from_documents(
            notes_docs,
            source_id="notes",
            chunk_size=chunk_size,
            overlap=overlap,
        )
    elif raw_docs:
        chunks = build_chunks_from_documents(
            raw_docs,
            source_id="raw",
            chunk_size=chunk_size,
            overlap=overlap,
        )
    else:
        chunks = chunk_text(
            DEFAULT_CORPUS,
            source_id="kb",
            chunk_size=chunk_size,
            overlap=overlap,
        )
    retrieval_backend = os.getenv("RETRIEVAL_BACKEND", "embedding").lower()
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma")
    result: RAGResult | None = None
    if retrieval_backend != "lexical":
        result = search_with_embeddings(
            chunks,
            query,
            model=embed_model,
            k=max(0, top_k),
        )
    if result is None:
        result = LexicalIndex(chunks).search(query, k=max(0, top_k))
    sources = [
        RagSource(
            id=c.id,
            title=c.metadata.get("title", "unknown"),
            text=c.text,
            score=s,
        )
        for c, s in zip(result.chunks, result.scores, strict=True)
    ]
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    prompt = _build_grounded_prompt(query, sources)
    answer = _generate_with_ollama(prompt, model=model)
    generation_mode = "ollama" if answer else "fallback"
    model_used = model if answer else "extractive-fallback"
    if not answer:
        answer = _synthesize_answer(result)
    uncertainty = _uncertainty_from_scores(result.scores)
    return RagAnswer(
        answer=answer,
        sources=sources,
        uncertainty=uncertainty,
        model_used=model_used,
        generation_mode=generation_mode,
    )
