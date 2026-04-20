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
CACHE_PATH = Path("data/cache/embeddings.json")
CSV_DIR = Path(os.getenv("LEO_CSV_DIR", "data/csv"))
CSV_INDEX_PATH = Path(os.getenv("LEO_CSV_INDEX_PATH", "data/cache/csv_index.json"))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
GEN_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma")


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
    chunk_size: int = 1200,
    overlap: int = 150,
    source_id: str = "doc",
    metadata: dict[str, str] | None = None,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    section_split = re.split(r"\n(?=#{1,6}\s)", normalized)
    sections = [s.strip() for s in section_split if s.strip()] or [normalized]

    out: list[Chunk] = []
    idx = 0
    meta = metadata or {}

    for section in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section) if p.strip()]
        if not paragraphs:
            paragraphs = [section]
        current = ""

        for para in paragraphs:
            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= chunk_size:
                current = candidate
                continue

            if current:
                out.append(Chunk(id=f"{source_id}:{idx}", text=current, metadata=meta))
                idx += 1
                current = ""

            if len(para) <= chunk_size:
                current = para
                continue

            # Fallback: paragraph exceeds chunk size; split into overlapping windows.
            step = max(1, chunk_size - max(0, overlap))
            pos = 0
            while pos < len(para):
                piece = para[pos : pos + chunk_size].strip()
                if piece:
                    out.append(Chunk(id=f"{source_id}:{idx}", text=piece, metadata=meta))
                    idx += 1
                pos += step

        if current:
            out.append(Chunk(id=f"{source_id}:{idx}", text=current, metadata=meta))
            idx += 1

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


class EmbeddingIndex:
    """Embedding-backed in-memory index for semantic retrieval."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    def add_chunks(self, chunks: list[Chunk], *, embed_model: str) -> None:
        for chunk in chunks:
            vec = _ollama_embed(chunk.text, model=embed_model)
            if not vec:
                continue
            self._chunks.append(chunk)
            self._vectors.append(vec)

    def search(self, query: str, *, k: int, embed_model: str) -> RAGResult:
        qv = _ollama_embed(query, model=embed_model)
        if not qv:
            return RAGResult(query=query, chunks=[], scores=[])
        scored: list[tuple[Chunk, float]] = [
            (self._chunks[i], _cosine_dense(qv, self._vectors[i]))
            for i in range(len(self._chunks))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[: max(0, k)]
        return RAGResult(
            query=query,
            chunks=[c for c, _ in top],
            scores=[s for _, s in top],
        )


def build_index_from_text(
    text: str,
    *,
    source_id: str = "doc",
    chunk_size: int = 1200,
    overlap: int = 150,
) -> LexicalIndex:
    return LexicalIndex(chunk_text(text, chunk_size=chunk_size, overlap=overlap, source_id=source_id))


def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def clean_text(text: str) -> str:
    text = text.replace("-\n", "")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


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


def _notes_signature(
    folder: str,
    *,
    chunk_size: int,
    overlap: int,
) -> dict[str, float | int | str]:
    base = Path(folder)
    sig: dict[str, float | int | str] = {
        "__chunker_version__": "section-paragraph-v2-unique-ids",
        "__prompt_style_version__": "grounded-natural-v2",
        "__chunk_size__": chunk_size,
        "__overlap__": overlap,
    }
    if SOURCE_TITLES_PATH.exists():
        try:
            sig["__titles_mtime__"] = SOURCE_TITLES_PATH.stat().st_mtime
        except OSError:
            pass
    if not base.exists():
        pass
    else:
        for f in sorted(base.glob("*.md")):
            sig[str(f)] = f.stat().st_mtime
    if CSV_DIR.exists():
        for f in sorted(CSV_DIR.rglob("*.csv")):
            sig[f"csv:{f}"] = f.stat().st_mtime
    if CSV_INDEX_PATH.exists():
        try:
            sig["__csv_index_mtime__"] = CSV_INDEX_PATH.stat().st_mtime
        except OSError:
            pass
    return sig


def save_index_cache(index: EmbeddingIndex, signature: dict[str, float | int | str]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "signature": signature,
        "chunks": [
            {
                "id": chunk.id,
                "text": chunk.text,
                "metadata": chunk.metadata,
                "embedding": vec,
            }
            for chunk, vec in zip(index._chunks, index._vectors, strict=True)
        ],
    }
    CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")


def load_index_cache(expected_signature: dict[str, float | int | str]) -> EmbeddingIndex | None:
    if not CACHE_PATH.exists():
        return None
    try:
        payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("signature") != expected_signature:
        return None
    index = EmbeddingIndex()
    for item in payload.get("chunks", []):
        try:
            index._chunks.append(
                Chunk(
                    id=item["id"],
                    text=item["text"],
                    metadata=item.get("metadata", {}),
                )
            )
            index._vectors.append([float(x) for x in item["embedding"]])
        except (KeyError, TypeError, ValueError):
            return None
    return index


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
            # Primary extractor: PyMuPDF (fitz)
            with fitz.open(str(pdf_path)) as doc:
                for page in doc:
                    page_text = page.get_text("text").strip()
                    if page_text:
                        page_chunks.append(page_text)
        except Exception:
            # Fallback extractor: pypdf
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


def _ollama_embed(text: str, *, model: str) -> list[float]:
    url = f"{OLLAMA_HOST}/api/embeddings"
    payload: dict[str, Any] = {"model": model, "prompt": text}
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException:
        return []
    emb = data.get("embedding")
    if not isinstance(emb, list):
        return []
    try:
        return [float(x) for x in emb]
    except (TypeError, ValueError):
        return []


def build_embedding_index_from_text(
    text: str,
    *,
    source_id: str = "doc",
    chunk_size: int = 1200,
    overlap: int = 150,
) -> EmbeddingIndex:
    index = EmbeddingIndex()
    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap,
        source_id=source_id,
        metadata={"title": source_id},
    )
    index.add_chunks(chunks, embed_model=EMBED_MODEL)
    return index


def build_index_from_notes(
    folder: str,
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> EmbeddingIndex:
    signature = _notes_signature(
        folder,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    cached = load_index_cache(signature)
    if cached is not None:
        return cached

    index = EmbeddingIndex()
    docs = load_note_documents(folder)
    global_idx = 0
    for title, text in docs:
        raw_chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
            source_id="notes",
            metadata={"title": title},
        )
        chunks: list[Chunk] = []
        for chunk in raw_chunks:
            chunks.append(
                Chunk(
                    id=f"notes:{global_idx}",
                    text=chunk.text,
                    metadata=chunk.metadata,
                )
            )
            global_idx += 1
        index.add_chunks(chunks, embed_model=EMBED_MODEL)
    try:
        from app.csv_chunker import build_csv_chunks

        csv_chunks = build_csv_chunks(CSV_DIR)
        if csv_chunks:
            index.add_chunks(csv_chunks, embed_model=EMBED_MODEL)
    except Exception:
        pass
    save_index_cache(index, signature)
    return index


_GLOBAL_INDEX: EmbeddingIndex | None = None


def reset_global_index() -> None:
    """Clear in-memory embedding index so the next query rebuilds from disk cache or notes+CSV."""
    global _GLOBAL_INDEX
    _GLOBAL_INDEX = None


def get_global_index(
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> EmbeddingIndex:
    global _GLOBAL_INDEX
    if _GLOBAL_INDEX is not None:
        return _GLOBAL_INDEX

    notes_index = build_index_from_notes(
        "data/papers/notes",
        chunk_size=chunk_size,
        overlap=overlap,
    )
    if notes_index._chunks:
        _GLOBAL_INDEX = notes_index
    else:
        _GLOBAL_INDEX = build_embedding_index_from_text(
            DEFAULT_CORPUS,
            source_id="default",
            chunk_size=chunk_size,
            overlap=overlap,
        )
        try:
            from app.csv_chunker import build_csv_chunks

            csv_chunks = build_csv_chunks(CSV_DIR)
            if csv_chunks:
                _GLOBAL_INDEX.add_chunks(csv_chunks, embed_model=EMBED_MODEL)
        except Exception:
            pass
    return _GLOBAL_INDEX


def search_with_embeddings(
    index: EmbeddingIndex,
    query: str,
    *,
    k: int,
    embed_model: str,
) -> RAGResult:
    return index.search(query, k=k, embed_model=embed_model)


DEFAULT_CORPUS = """
The Landscape Evolution Observatory studies how inert rock transforms over time through erosion,
microbial colonization, soil formation, and ecological development. These processes help researchers
understand how life can emerge and reshape barren environments, with analogs to the Moon and Mars.

Early-stage weathering breaks down rock surfaces physically and chemically. Microbial communities can
colonize mineral surfaces, alter geochemistry, and contribute organic matter. Over time, these changes
support soil development and broader biome formation.

LEO helps researchers study interactions among geology, biology, climate, and time as barren
substrates evolve into living systems.
""".strip()


@dataclass
class RagSource:
    id: str
    title: str
    citation: str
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
    normalized = (top + 1.0) / 2.0
    return round(max(0.0, min(1.0, 1.0 - normalized)), 4)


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


def short_citation(title: str, chunk_id: str) -> str:
    tl = title.lower()
    if "csv_sql" in tl:
        return f"B2 SQL, {chunk_id}"
    if "biosphere 2 oracle csv" in tl or tl.startswith("b2 csv"):
        return f"B2 CSV, {chunk_id}"
    if "leo weathering notes" in tl or tl.strip() == "leo weathering":
        return f"Leo Weathering Notes, {chunk_id}"
    if "volkmann" in title.lower():
        return f"Volkmann 2018, {chunk_id}"
    if "pointing" in title.lower() or "belnap" in title.lower():
        return f"Pointing & Belnap 2012, {chunk_id}"
    return f"{title}, {chunk_id}"


def _is_soil_mechanism_query(query: str) -> bool:
    q = query.lower()
    has_soil = "soil" in q
    has_mechanism = any(
        token in q
        for token in ("mechanism", "mechanisms", "how", "formation", "pedogenesis", "weathering")
    )
    return has_soil and has_mechanism


def _is_main_goals_query(query: str) -> bool:
    q = query.lower()
    has_goal_intent = any(token in q for token in ("main goal", "main goals", "primary goal", "summarize"))
    has_leo_context = any(token in q for token in ("landscape evolution observatory", "leo"))
    return has_goal_intent and has_leo_context


def _prefer_mechanism_chunks(result: RAGResult, query: str) -> RAGResult:
    if not result.chunks or not _is_soil_mechanism_query(query):
        return result
    ranked: list[tuple[Chunk, float]] = []
    for chunk, score in zip(result.chunks, result.scores, strict=True):
        boost = 0.0
        title_lower = chunk.metadata.get("title", "").lower()
        if "volkmann" in title_lower:
            boost += 0.12
        text_lower = chunk.text.lower()
        if any(
            kw in text_lower
            for kw in ("weathering", "nutrient", "carbon", "microbial", "pedogenesis")
        ):
            boost += 0.05
        ranked.append((chunk, score + boost))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return RAGResult(
        query=result.query,
        chunks=[c for c, _ in ranked],
        scores=[s for _, s in ranked],
    )


def _is_low_signal_chunk(chunk: Chunk) -> bool:
    text = chunk.text.strip().lower()
    if not text:
        return True
    # Avoid bibliography/header-only notes that often degrade reasoning quality.
    if text.startswith("## citation") or text.startswith("# landscape evolution observatory"):
        return True
    if "doi: to-be-added" in text:
        return True
    return False


def _query_aware_rerank(result: RAGResult, query: str) -> RAGResult:
    if not result.chunks:
        return result
    q = query.lower()
    ranked: list[tuple[Chunk, float]] = []
    for chunk, score in zip(result.chunks, result.scores, strict=True):
        boost = 0.0
        title_lower = chunk.metadata.get("title", "").lower()
        text_lower = chunk.text.lower()
        if _is_low_signal_chunk(chunk):
            boost -= 0.35
        if "hydrology" in q and "microb" in q:
            if "volkmann" in title_lower or "pangle" in title_lower:
                boost += 0.1
            if any(
                kw in text_lower
                for kw in ("water residence", "infiltration", "nutrient", "movement of microbes")
            ):
                boost += 0.1
        ranked.append((chunk, score + boost))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return RAGResult(
        query=result.query,
        chunks=[c for c, _ in ranked],
        scores=[s for _, s in ranked],
    )


def _clean_generated_answer(text: str) -> str:
    lines = [ln.rstrip() for ln in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    # Strip orphan empty bullet lines between "Answer:" and real content (legacy hack
    # used to replace "Answer:\nEvidence:" and broke numbered Evidence lists).
    cleaned = re.sub(
        r"(^Answer:\s*\n)(?:[ \t]*[-*•][ \t]*\n)+",
        r"\1",
        cleaned,
        count=1,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    cleaned = re.sub(r"(\[[^\]]+\])(?=[A-Za-z])", r"\1 ", cleaned)
    cleaned = re.sub(r"[ \t]*score=\d+(?:\.\d+)?[ \t]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[\s*([^\]]+)\s*\|\s*([^,\]]+),\s*([^\]]+)\]\s*score=[0-9.]+", r"[\1, \3]", cleaned)
    cleaned = _fill_empty_answer_section(cleaned)
    cleaned = _dedupe_identical_answer_synthesis(cleaned)
    cleaned = _append_evidence_citations_to_answer(cleaned)
    cleaned = _drop_repeated_section_headers(cleaned)
    return _normalize_section_spacing(cleaned)


def _normalize_section_spacing(text: str) -> str:
    """Use one blank line between major sections for cleaner output."""
    for section in ("Evidence:", "Synthesis:", "Uncertainty:"):
        text = re.sub(rf"\n{{3,}}(?=\s*{re.escape(section)})", "\n\n", text)
    return text.strip()


def _drop_repeated_section_headers(text: str) -> str:
    """Remove repeated major section headers while preserving body lines."""
    headers = {"Answer:", "Evidence:", "Synthesis:", "Uncertainty:"}
    seen: set[str] = set()
    out: list[str] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if ln in headers:
            if ln in seen:
                continue
            seen.add(ln)
        out.append(raw_ln)
    return "\n".join(out)


def _append_evidence_citations_to_answer(text: str) -> str:
    """Append bracket cites from the first two Evidence bullets to Answer if not already present."""
    ans_m = re.search(
        r"(?is)^Answer:\s*\n(.+?)(?=^\s*Evidence:)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    ev_m = re.search(
        r"(?is)^Evidence:\s*\n(.+?)(?=^\s*Synthesis:)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not ans_m or not ev_m:
        return text
    body = ans_m.group(1).rstrip()
    cites: list[str] = []
    for raw_ln in ev_m.group(1).splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith(("- ", "* ")):
            ln = ln[2:].strip()
        elif ln.startswith("•"):
            ln = ln[1:].strip()
        br = re.search(r"(\[[^\]]+\])", ln)
        if br:
            cites.append(br.group(1))
        if len(cites) >= 2:
            break
    if not cites:
        return text
    uniq: list[str] = []
    seen: set[str] = set()
    for c in cites:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    to_append = [c for c in uniq if c not in body]
    if not to_append:
        return text
    new_body = f"{body} {' '.join(to_append)}".rstrip()
    return re.sub(
        r"(?is)^Answer:\s*\n.+?(?=^\s*Evidence:)",
        f"Answer:\n{new_body}\n\n",
        text,
        count=1,
        flags=re.MULTILINE | re.DOTALL,
    )


def _fill_empty_answer_section(text: str) -> str:
    """If Answer: is immediately followed by Evidence: with no body, reuse Synthesis (small models skip Answer)."""
    if not re.search(r"(?is)^Answer:\s*\n(?=\s*^Evidence:)", text, flags=re.MULTILINE):
        return text
    syn_m = re.search(
        r"(?is)^Synthesis:\s*\n(.+?)(?=^\s*Uncertainty:|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    body = syn_m.group(1).strip() if syn_m else ""
    if not body:
        return text
    return re.sub(
        r"(?is)^Answer:\s*\n(?=\s*^Evidence:)",
        f"Answer:\n{body}\n\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )


def _dedupe_identical_answer_synthesis(text: str) -> str:
    """Replace Synthesis when it duplicates Answer (common after _fill_empty_answer_section or small-model repetition)."""
    ans_m = re.search(
        r"(?is)^Answer:\s*\n(.+?)(?=^\s*Evidence:)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    syn_m = re.search(
        r"(?is)^Synthesis:\s*\n(.+?)(?=^\s*Uncertainty:|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not ans_m or not syn_m:
        return text

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip())

    if _norm(ans_m.group(1)) != _norm(syn_m.group(1)):
        return text
    replacement = (
        "Synthesis:\n"
        "The cited evidence converges on LEO's central goal: controlled, integrative study of landscape change to improve predictive Earth-system modeling.\n\n"
    )
    return re.sub(
        r"(?is)^Synthesis:\s*\n.+?(?=^\s*Uncertainty:|\Z)",
        replacement,
        text,
        count=1,
        flags=re.MULTILINE | re.DOTALL,
    )


def _retrieval_fetch_k(top_k: int, n_chunks: int) -> int:
    """Retrieve extra candidates before low-signal filtering so we can still return ``top_k``."""
    if top_k <= 0 or n_chunks <= 0:
        return max(0, top_k)
    margin = int(os.getenv("RAG_RETRIEVAL_MARGIN", "10"))
    return min(top_k + margin, n_chunks)


def _build_grounded_prompt(query: str, sources: list[RagSource]) -> str:
    if not sources:
        return (
            "You are Leo Mind, a helpful scientific assistant.\n"
            "No supporting context was retrieved. Be transparent that evidence is missing.\n\n"
            f"Question: {query}\n\n"
            "Return a concise answer in 3-6 sentences."
        )
    context_lines = [
        f"[{s.title} | {s.id} | cite: {s.citation}] score={s.score:.4f}\n{s.text}"
        for s in sources
        if s.score > 0.0
    ]
    if not context_lines:
        context_lines = [
            f"[{s.title} | {s.id} | cite: {s.citation}] score={s.score:.4f}\n{s.text}"
            for s in sources
        ]
    context = "\n\n".join(context_lines)
    strongest = max(sources, key=lambda s: s.score)
    mechanism_mode = _is_soil_mechanism_query(query)
    goals_mode = _is_main_goals_query(query)
    shared_head = (
        "You are Leo Mind, a grounded scientific assistant.\n"
        "Use only the provided context.\n"
        "You may combine information across sources,\n"
        "but ONLY if each part is supported by at least one cited source.\n"
        "Do NOT invent mechanisms, numbers, or citations.\n"
        "Do NOT introduce claims that cannot be cited.\n"
        "If the context supports the answer, state that directly.\n"
        "Only say the evidence is insufficient if the retrieved snippets truly do not address the question.\n"
        "Do not contradict the provided sources.\n"
        "Use inline citations in square brackets after each major claim.\n"
        "Format citations exactly as [Author Year, chunk-id] using the provided cite labels.\n"
        "Only cite from the provided context.\n"
        "Do not copy raw context headers, score lines, or source metadata into the answer.\n"
        "Every scientific claim MUST include at least one inline citation.\n"
        "If a claim cannot be cited from the provided context, do not include that claim.\n"
        "Prefer higher-scoring sources when forming the main explanation.\n"
        "At least one claim in the answer must come from the highest-scoring source.\n"
    )
    if mechanism_mode:
        query_focus = (
            "When forming the answer:\n"
            "- prioritize the highest-scoring sources\n"
            "- extract specific mechanisms (e.g., weathering, nutrient transport, microbial movement, carbon cycling)\n"
            "- do not give generic descriptions when mechanisms are available in the context\n"
            "- prefer deeper scientific explanation over general summaries when the question asks how processes work\n"
            "Write in a tight scientific style: short, direct, non-redundant sentences.\n"
            "In the first sentence, cite the strongest evidence source (highest score) if relevant.\n"
            "Prioritize direct mechanisms of soil formation mentioned in the context, such as:\n"
            "- weathering\n"
            "- nutrient release or availability\n"
            "- carbon deposition or stabilization\n"
            "- microbial colonization\n"
            "- pedogenesis\n"
            "Do not overemphasize secondary details if more direct mechanisms are present.\n"
            "When selecting evidence, prioritize snippets that most directly mention nutrient availability, "
            "weathering rate, carbon deposition or stabilization, or pedogenesis when those apply to the question.\n"
            "Do not claim evidence is missing if these are explicitly present in the context.\n"
            "Do not invent citations.\n\n"
            "Synthesis must:\n"
            "- combine at least two sources\n"
            "- explain HOW hydrology and microbial processes interact when both appear in the context\n"
            "- clearly indicate which source supports which claim\n"
            "Distinguish between:\n"
            "1) direct evidence from LEO studies\n"
            "2) broader supporting evidence from related literature\n"
            "3) remaining uncertainty (only as it relates to the question)\n\n"
        )
    else:
        if goals_mode:
            query_focus = (
                "When forming the answer for LEO main-goal summaries:\n"
                "- prioritize core scientific goals first: coupled water/carbon/energy-earth-surface processes, controlled experiments, and model improvement/prediction\n"
                "- present collaboration, facility access, cyber-infrastructure, and outreach as secondary/enabling goals\n"
                "- if both appear in context, put core scientific goals in the first sentence and enabling goals in later sentence(s)\n"
                "- keep the summary grounded strictly in snippets and avoid overemphasizing governance/program details\n"
                "Write in a tight scientific style: short, direct, non-redundant sentences.\n"
                "In the first sentence, cite the strongest evidence source (highest score) when relevant.\n"
                "Do not invent citations.\n\n"
                "Synthesis must be one sentence that combines at least two sources, responds directly to the question, "
                "and must NOT repeat or lightly rephrase the Answer.\n\n"
            )
        else:
            query_focus = (
                "When forming the answer:\n"
                "- prioritize the highest-scoring sources and material that directly answers this question\n"
                "- include mechanisms, quantities, or definitions only when the question asks for them and they appear in the context\n"
                "- otherwise give an accurate, well-cited summary grounded strictly in the snippets\n"
                "Write in a tight scientific style: short, direct, non-redundant sentences.\n"
                "In the first sentence, cite the strongest evidence source (highest score) when it is relevant.\n"
                "Do not steer the answer toward soil-microbe topics unless the question or the snippets are clearly about them.\n"
                "Do not invent citations.\n\n"
                "Synthesis must be one sentence that combines at least two sources, responds directly to the question, "
                "and must NOT repeat or lightly rephrase the Answer — add a distinct angle "
                "(e.g. hillslope coevolution, community data access, forecasting landscape change) if those appear in the context.\n\n"
            )
    format_tail = (
        f"Highest-scoring source to prioritize early: [{strongest.citation}] (score={strongest.score:.4f})\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{context}\n\n"
        "Return exactly with these section headers and only their content (no text before Answer:):\n"
        "Answer:\n"
        "Evidence:\n"
        "Synthesis:\n"
        "Uncertainty:\n"
        "Requirements:\n"
        "- Answer: 2-4 prose sentences with inline citations (no bullet or numbered list under Answer:); "
        "never leave Answer empty — it must appear before Evidence\n"
        "- Evidence: exactly 2 lines; each line starts with `-` or `*` and quotes or paraphrases a distinct strong source\n"
        "- Synthesis: one sentence combining at least two sources; do not copy the Answer\n"
        "- Uncertainty: one short sentence about limitations relevant to THIS question only\n"
    )
    if mechanism_mode:
        format_tail += (
            "- In Uncertainty, name only gaps not already covered by cited snippets; "
            "tie them to soil/hydrology/microbial aspects when those are in scope.\n"
        )
    else:
        format_tail += (
            "- In Uncertainty, comment only on what the question asked for that the excerpts still leave unclear "
            "(e.g., time span, missing variables, or scope of the passages). "
            "If the snippets substantially answer the question, say so briefly "
            "(e.g., limited to excerpt depth) instead of inventing unrelated future-work topics.\n"
            "- Do not claim that ecosystem services, prediction goals, or monitoring duration are wholly absent "
            "if any snippet names them (even qualitatively); instead note finer operational detail the excerpts omit.\n"
        )
    return shared_head + query_focus + format_tail


def _generate_with_ollama(prompt: str, *, model: str) -> str | None:
    url = f"{OLLAMA_HOST}/api/generate"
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
    chunk_size: int = 1200,
    overlap: int = 150,
) -> RagAnswer:
    """Retrieve chunks and generate a grounded answer via Ollama (fallback to extractive text)."""
    if corpus and corpus.strip():
        index = build_embedding_index_from_text(
            corpus.strip(),
            source_id="adhoc",
            chunk_size=chunk_size,
            overlap=overlap,
        )
    else:
        index = get_global_index(
            chunk_size=chunk_size,
            overlap=overlap,
        )
    retrieval_backend = os.getenv("RETRIEVAL_BACKEND", "embedding").lower()
    embed_model = EMBED_MODEL
    result: RAGResult | None = None
    retrieval_used = "embedding"
    n_index = len(index._chunks)
    fetch_k = _retrieval_fetch_k(top_k, n_index)
    if retrieval_backend != "lexical":
        result = search_with_embeddings(
            index,
            query,
            k=max(0, fetch_k),
            embed_model=embed_model,
        )
    if result is None or not result.chunks:
        retrieval_used = "lexical"
        result = LexicalIndex(index._chunks).search(query, k=max(0, fetch_k))
    result = _prefer_mechanism_chunks(result, query)
    result = _query_aware_rerank(result, query)
    filtered = [
        (c, s)
        for c, s in zip(result.chunks, result.scores, strict=True)
        if not _is_low_signal_chunk(c)
    ]
    if filtered:
        limit = max(0, top_k)
        result = RAGResult(
            query=result.query,
            chunks=[c for c, _ in filtered[:limit]],
            scores=[s for _, s in filtered[:limit]],
        )
    sources = [
        RagSource(
            id=c.id,
            title=c.metadata.get("title", "unknown"),
            citation=short_citation(c.metadata.get("title", "unknown"), c.id),
            text=c.text,
            score=s,
        )
        for c, s in zip(result.chunks, result.scores, strict=True)
    ]
    sql_sources: list[RagSource] = []
    if corpus is None:
        try:
            from app.csv_query import is_analytical_query, run_csv_query

            if is_analytical_query(query):
                sql_sources = run_csv_query(query)
        except Exception:
            sql_sources = []
    if sql_sources:
        merged_sources = list(sql_sources) + sources
        merged_scores = [1.0] * len(sql_sources) + list(result.scores)
        sources = merged_sources[: max(top_k + len(sql_sources), 8)]
        merged_scores = merged_scores[: len(sources)]
        uncertainty = _uncertainty_from_scores(merged_scores)
    else:
        uncertainty = _uncertainty_from_scores(result.scores)
        if top_k > 0 and len(result.scores) < top_k:
            shortfall = (top_k - len(result.scores)) / top_k
            uncertainty = round(min(1.0, uncertainty + 0.06 * shortfall), 4)
    prompt = _build_grounded_prompt(query, sources)
    answer = _generate_with_ollama(prompt, model=GEN_MODEL)
    if answer:
        answer = _clean_generated_answer(answer)
    generation_mode = f"{retrieval_used}+ollama" if answer else f"{retrieval_used}+fallback"
    if sql_sources:
        generation_mode += "+csv_sql"
    model_used = GEN_MODEL if answer else "extractive-fallback"
    if not answer:
        answer = _synthesize_answer(result)
    return RagAnswer(
        answer=answer,
        sources=sources,
        uncertainty=uncertainty,
        model_used=model_used,
        generation_mode=generation_mode,
    )
