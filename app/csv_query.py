"""Analytical path: NL -> SQL via Ollama, execute on biosphere2.db, return RagSource rows."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any

import requests

from app.csv_chunker import SQLITE_PATH

GEN_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

_ANALYTICAL_TERMS = (
    "average",
    "mean",
    "median",
    "sum",
    "total",
    "count",
    "min",
    "max",
    "lowest",
    "highest",
    "trend",
    "compare",
    "between",
    "how much",
    "how many",
    "per day",
    "per week",
    "per month",
    "group by",
    "distinct",
    "sql",
    "database",
    "table",
)


def is_analytical_query(query: str) -> bool:
    q = query.lower()
    return any(t in q for t in _ANALYTICAL_TERMS)


def _sqlite_schema(conn: sqlite3.Connection) -> str:
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    tables = [r[0] for r in cur.fetchall()]
    parts: list[str] = []
    for t in tables:
        info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
        cols = ", ".join(f"{row[1]} {row[2]}" for row in info)
        parts.append(f"TABLE {t} ({cols})")
    return "\n".join(parts) if parts else "(no tables — ingest CSVs first)"


def _extract_sql(text: str) -> str | None:
    fence = re.search(r"```(?:sql)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().upper().startswith("SELECT")]
    return lines[0] if lines else None


def _validate_read_only(sql: str) -> bool:
    s = sql.strip().rstrip(";").strip()
    upper = s.upper()
    if not upper.startswith("SELECT"):
        return False
    forbidden = (
        "INSERT ",
        "UPDATE ",
        "DELETE ",
        "DROP ",
        "ATTACH ",
        "DETACH ",
        "PRAGMA ",
        "REPLACE ",
        "CREATE ",
        "ALTER ",
        "TRUNCATE ",
    )
    return not any(x in upper for x in forbidden)


def _ollama_sql_prompt(query: str, schema: str) -> str:
    return (
        "You are a SQLite analyst for Biosphere 2 sensor and lab CSV tables.\n"
        "Generate exactly ONE read-only SELECT statement that answers the question.\n"
        "Rules:\n"
        "- Use only tables and columns listed in the schema.\n"
        "- SELECT only. No DDL/DML.\n"
        "- Prefer aggregates (AVG, COUNT, MIN, MAX) when the question asks for summaries.\n"
        "- Limit large scans: add LIMIT 100 when returning raw rows.\n"
        "Return ONLY a markdown code block:\n```sql\n...\n```\n\n"
        f"Schema:\n{schema}\n\nQuestion: {query}\n"
    )


def _generate_sql(prompt: str) -> str | None:
    url = f"{OLLAMA_HOST}/api/generate"
    payload: dict[str, Any] = {
        "model": GEN_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException:
        return None
    return str(data.get("response", "")).strip() or None


def run_csv_query(query: str, schema: str | None = None) -> list:
    """Ask Ollama for SQL, run it on SQLITE_PATH, return rows as RagSource objects."""
    from app.rag import RagSource

    if not SQLITE_PATH.exists():
        return []

    conn = sqlite3.connect(str(SQLITE_PATH))
    try:
        schema = schema or _sqlite_schema(conn)
        raw = _generate_sql(_ollama_sql_prompt(query, schema))
        if not raw:
            return []
        sql = _extract_sql(raw) or raw
        if not _validate_read_only(sql):
            return []
        cur = conn.execute(sql)
        rows = cur.fetchall()
        colnames = [d[0] for d in cur.description] if cur.description else []
    except Exception:
        return []
    finally:
        conn.close()

    if not rows:
        return [
            RagSource(
                id="csv_sql:0",
                title="csv_sql (Biosphere 2)",
                citation="Biosphere 2 SQL, csv_sql:0",
                text="(query returned no rows)",
                score=1.0,
            )
        ]

    preview: list[str] = []
    for i, row in enumerate(rows[:50]):
        preview.append(json.dumps(dict(zip(colnames, row)), default=str))
    body = "\n".join(preview)
    if len(rows) > 50:
        body += f"\n... ({len(rows) - 50} more rows)"

    return [
        RagSource(
            id="csv_sql:0",
            title="csv_sql (Biosphere 2)",
            citation="Biosphere 2 SQL, csv_sql:0",
            text=body[:12000],
            score=1.0,
        )
    ]


def list_db_tables() -> list[str]:
    if not SQLITE_PATH.exists():
        return []
    conn = sqlite3.connect(str(SQLITE_PATH))
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return [r[0] for r in cur.fetchall()]
    except Exception:
        return []
    finally:
        conn.close()
