"""Leo Mind application entry."""

import os
import time
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.rag import answer_query, build_index_from_text, get_global_index, reset_global_index

app = FastAPI(
    title="Leo Mind",
    description="Leo Mind API",
    version="0.1.0",
)


@app.get("/")
def read_root() -> dict[str, str]:
    return {"message": "Leo Mind"}


class HealthResponse(BaseModel):
    status: str = "ok"
    mind: str = "leo"


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"query": "What does LEO study?", "top_k": 3},
                {
                    "query": "How does microbial colonization help soil formation?",
                    "top_k": 3,
                },
            ],
        },
    )

    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=50)
    corpus: str | None = Field(
        default=None,
        description="Optional text to search; omit to use the built-in Leo Mind knowledge base.",
    )


class ChatSource(BaseModel):
    id: str
    title: str
    text: str
    score: float


class ChatResponse(BaseModel):
    query: str
    top_k: int
    answer: str
    sources: list[ChatSource]
    uncertainty: float
    model_used: str
    generation_mode: str


def _chat_from_rag(query: str, top_k: int, corpus: str | None) -> ChatResponse:
    rag = answer_query(query, top_k, corpus=corpus)
    return ChatResponse(
        query=query,
        top_k=top_k,
        answer=rag.answer,
        sources=[
            ChatSource(id=s.id, title=s.title, text=s.text, score=s.score)
            for s in rag.sources
        ],
        uncertainty=rag.uncertainty,
        model_used=rag.model_used,
        generation_mode=rag.generation_mode,
    )


@app.get("/chat", response_model=ChatResponse)
def chat_example() -> ChatResponse:
    return _chat_from_rag("What does LEO study?", 3, corpus=None)


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest) -> ChatResponse:
    return _chat_from_rag(body.query, body.top_k, corpus=body.corpus)


class RAGQueryBody(BaseModel):
    query: str = Field(min_length=1)
    corpus: str = Field(min_length=1, description="Text to chunk, index, and search.")
    k: int = Field(default=5, ge=1, le=50)
    chunk_size: int = Field(default=500, ge=50, le=10_000)
    overlap: int = Field(default=50, ge=0, le=2000)
    source_id: str = Field(default="doc", max_length=256)


class ChunkHit(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict[str, str]


class RAGQueryResponse(BaseModel):
    query: str
    hits: list[ChunkHit]
    context_block: str


@app.post("/rag/query", response_model=RAGQueryResponse)
def rag_query(body: RAGQueryBody) -> RAGQueryResponse:
    index = build_index_from_text(
        body.corpus,
        source_id=body.source_id,
        chunk_size=body.chunk_size,
        overlap=body.overlap,
    )
    result = index.search(body.query, k=body.k)
    hits = [
        ChunkHit(id=c.id, text=c.text, score=s, metadata=c.metadata)
        for c, s in zip(result.chunks, result.scores, strict=True)
    ]
    return RAGQueryResponse(
        query=result.query,
        hits=hits,
        context_block=result.context_block,
    )


class CsvIngestResponse(BaseModel):
    files_synced: int
    chunks_added: int
    duration_seconds: float


class CsvStatusResponse(BaseModel):
    indexed_files: int
    total_chunks: int
    last_synced: str | None
    db_tables: list[str]


@app.post("/csv/ingest", response_model=CsvIngestResponse)
def csv_ingest() -> CsvIngestResponse:
    """Sync CSVs from Box (if configured), rebuild global embedding index (notes + CSV)."""
    from pathlib import Path

    from app.csv_chunker import CSV_DIR
    from app.csv_loader import get_unprocessed_csvs, sync_from_box

    t0 = time.perf_counter()
    paths: list[Path] = []
    if (
        os.getenv("BOX_ACCESS_TOKEN", "").strip()
        or os.getenv("BOX_DEVELOPER_TOKEN", "").strip()
        or os.getenv("BOX_FOLDER_ID", "").strip()
    ):
        folder = os.getenv(
            "BOX_CSV_FOLDER_NAME",
            "Biosphere 2 Oracle DB Data (Spring 2026)",
        )
        try:
            paths = sync_from_box(folder)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Box sync failed: {e}") from e
    else:
        paths = get_unprocessed_csvs(CSV_DIR)

    reset_global_index()
    idx = get_global_index()
    csv_n = sum(1 for c in idx._chunks if c.id.startswith("csv:"))
    return CsvIngestResponse(
        files_synced=len(paths),
        chunks_added=csv_n,
        duration_seconds=round(time.perf_counter() - t0, 3),
    )


@app.get("/csv/status", response_model=CsvStatusResponse)
def csv_status() -> CsvStatusResponse:
    from app.csv_chunker import CSV_DIR, SQLITE_PATH
    from app.csv_loader import CSV_INDEX_PATH
    from app.csv_query import list_db_tables

    csv_paths = sorted(CSV_DIR.rglob("*.csv")) if CSV_DIR.exists() else []
    last: str | None = None
    if CSV_INDEX_PATH.exists():
        try:
            last = datetime.fromtimestamp(
                CSV_INDEX_PATH.stat().st_mtime, tz=timezone.utc
            ).isoformat()
        except OSError:
            last = None
    elif csv_paths:
        try:
            last = datetime.fromtimestamp(
                max(p.stat().st_mtime for p in csv_paths), tz=timezone.utc
            ).isoformat()
        except (OSError, ValueError):
            last = None

    idx = get_global_index()
    return CsvStatusResponse(
        indexed_files=len(csv_paths),
        total_chunks=len(idx._chunks),
        last_synced=last,
        db_tables=list_db_tables() if SQLITE_PATH.exists() else [],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
