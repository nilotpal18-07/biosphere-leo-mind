# Leo Mind — build steps and reference

This document records how the Leo Mind API was put together: files created, endpoints added, and how to run and test it. You can keep it in-repo as onboarding or a lab notebook.

---

## 1. Environment

- **Python 3.12** virtualenv at `venv/`
- **Core packages**: see `requirements.txt` (`fastapi`, `uvicorn`, `pydantic`, `requests`, `pymupdf`, `pypdf`, etc.)

Create/activate the venv (if you start fresh elsewhere):

```bash
cd /path/to/leo-mind
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Application package (`app/`)

| Step | What we did |
|------|----------------|
| 2.1 | Added **`app/main.py`** — FastAPI app, `GET /`, `GET /health`, dev entry with `uvicorn.run(app, …)`. |
| 2.2 | Added **`app/rag.py`** — In-memory **lexical RAG**: tokenize, bag-of-words vectors, cosine similarity, `chunk_text`, `LexicalIndex`, `build_index_from_text`. |
| 2.3 | Added **`app/__init__.py`** — Makes `app` a normal Python package. |
| 2.4 | Extended **`app/main.py`** — `POST /rag/query` with Pydantic body (`query`, `corpus`, `k`, chunking params) returning hits + `context_block`. |
| 2.5 | **`/health`** — Response model with `status: "ok"` and `mind: "leo"`. |
| 2.6 | **`/chat`** — `GET /chat` demo + **`POST /chat`** wired to **`answer_query()`** in `rag.py`. Response includes `query`, `top_k`, `answer`, `sources`, `uncertainty`. Optional request field **`corpus`** overrides the built-in knowledge text. |

---

## 3. Retrieval layer (`rag.py`) — concepts

- **`DEFAULT_CORPUS`**: Short bundled text (LEO / Earth observation + soil / microbes) so demo questions have something to retrieve.
- **`answer_query(query, top_k, corpus=None)`**: Builds an index from the corpus (or default), runs search, builds an extractive **`answer`**, lists **`sources`** (id, text, score), sets **`uncertainty`** ≈ `1 − max(score)` (clamped to `[0, 1]`).
- **`/rag/query`**: Stateless “bring your own `corpus`” retrieval for experiments; returns `hits` and `context_block`.

No embedding model or external LLM is required for this baseline.

---

## 4. How to run the API

From the **repository root** (the directory that contains `app/`):

```bash
cd /path/to/leo-mind
./venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- **`--reload`** — Pick up code changes without restarting manually.
- If **`/chat`** or schemas are missing in Swagger, an **old** uvicorn process or **wrong working directory** is almost always the cause: stop the server (Ctrl+C), `cd` to this repo, start again, then hard-refresh **`/docs`** (Ctrl+Shift+R).

---

## 5. Endpoints (quick reference)

| Method | Path | Purpose |
|--------|------|--------|
| GET | `/` | Simple welcome JSON. |
| GET | `/health` | Liveness: `status`, `mind`. |
| GET | `/chat` | Demo: fixed question, full RAG-shaped JSON (good for a quick browser check). |
| POST | `/chat` | Your `query` + `top_k` (+ optional `corpus`); RAG response with `answer`, `sources`, `uncertainty`. |
| POST | `/rag/query` | Index a provided `corpus` and return ranked `hits` + `context_block`. |
| POST | `/csv/ingest` | Box sync (if configured) or local `data/csv/`; resets global index so notes+CSV embeddings rebuild. |
| GET | `/csv/status` | CSV file count, total embedding chunks, last sync hint, SQLite table names. |

**Swagger UI**: `http://127.0.0.1:8000/docs`  
**OpenAPI JSON**: `http://127.0.0.1:8000/openapi.json`

---

## 6. How to test **`POST /chat`**

1. Open **`/docs`** → **POST /chat** → **Try it out**.
2. Example body:

   ```json
   {
     "query": "What does LEO study?",
     "top_k": 3
   }
   ```

3. Another example:

   ```json
   {
     "query": "How does microbial colonization help soil formation?",
     "top_k": 3
   }
   ```

4. **Execute** — Confirm **`answer`**, **`sources`**, **`uncertainty`** in the response.

**curl:**

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"What does LEO study?","top_k":3}' | python3 -m json.tool
```

**Without HTTP (calls the same handler as the route):**

```bash
cd /path/to/leo-mind
./venv/bin/python -c "
from app.main import chat, ChatRequest
print(chat(ChatRequest(query='What does LEO study?', top_k=3)).model_dump_json(indent=2))
"
```

---

## 7. Troubleshooting we hit along the way

| Symptom | Cause / fix |
|---------|-------------|
| Browser cannot connect to `127.0.0.1:8000` | Server not running — start `uvicorn` as above. |
| **`/chat`** not in Swagger | Stale server or wrong cwd — restart from repo root; hard-refresh `/docs`. |
| `curl` returns `Not Found` for `/chat` | Another app on port 8000 or old code — same fix as above. |
| **`GET /chat`** in Firefox shows one fixed question | By design — use **POST /chat** in Swagger for arbitrary queries. |

---

## 8. Optional next steps (not done in this pass)

- Add **`httpx`** and use **`TestClient`** for automated tests.
- Filter out **zero-score** sources or tune **`chunk_size` / overlap`** for cleaner rankings.
- Plug in **real embeddings** + a **vector store**, and an **LLM** for generation instead of extractive `answer`.

---

## 9. File map

```
leo-mind/
├── app/
│   ├── __init__.py      # package marker
│   ├── main.py          # FastAPI routes (includes /csv/ingest, /csv/status)
│   ├── rag.py           # RAG core: embeddings, answer_query, cache
│   ├── csv_loader.py    # Box sync -> data/csv + csv_index.json
│   ├── csv_chunker.py   # CSV -> Chunk + SQLite biosphere2.db
│   └── csv_query.py     # analytical NL -> SQL -> RagSource
├── data/
│   ├── csv/             # downloaded / local CSVs (Box or manual)
│   ├── biosphere2.db    # SQLite (created by csv_chunker)
│   └── cache/
│       ├── embeddings.json   # vector cache (notes + CSV chunks)
│       └── csv_index.json    # {filename: sha256} for Box skip logic
├── scripts/
│   └── extract_pdfs.py  # PDF -> notes (PyMuPDF primary, pypdf fallback)
├── requirements.txt     # includes pandas, boxsdk
├── venv/                # local virtual environment (optional to commit)
└── docs/
    └── leo-mind-build-steps.md   # this file
```

---

*Generated to match the Leo Mind work session: FastAPI shell, lexical RAG, `/rag/query`, `/health`, `/chat` + `answer_query()`, run/test notes, and Swagger behavior.*

---

## 10. Step 2 upgrade: Ollama + Qwen

Leo Mind is now wired for grounded generation:

1. Retrieve top chunks.
2. Build a grounding prompt from the retrieved sources.
3. Call Ollama at `http://127.0.0.1:11434/api/generate`.
4. Use model `qwen2.5:3b` by default (`OLLAMA_MODEL` override supported).
5. Fall back to extractive answer if Ollama is unavailable.

### Install Ollama

Linux quick install:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Start service (if not auto-started):

```bash
ollama serve
```

### Pull and run the model

```bash
ollama pull qwen2.5:3b
```

Optional env var (defaults to this model anyway):

```bash
export OLLAMA_MODEL=qwen2.5:3b
```

### Verify model locally

```bash
ollama run qwen2.5:3b "Explain soil formation in two sentences."
```

### Verify API uses the LLM

With Leo Mind running:

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"How does microbial colonization help soil formation?","top_k":3}' \
  | python3 -m json.tool
```

If Ollama is online, `answer` will be generated by Qwen from retrieved context. If Ollama is offline, Leo Mind still returns a fallback answer from retrieved text.

---

## 11. Step 3 upgrade: notes-first RAG with embeddings

After the Ollama generation upgrade, we moved retrieval from lexical-only search to embedding-based search over your note files, while keeping the `/chat` API contract unchanged.

### 11.1 Notes and title mapping

- Notes are loaded from `data/papers/notes/*.md` via `load_note_documents()`.
- Human-readable titles are resolved using `data/papers/source_titles.json`.
- Added a specific mapping for:
  - `"leo_weathering": "Leo Weathering Notes"`

### 11.2 Embedding retrieval backend

- Added `EmbeddingIndex` in `app/rag.py` for dense vector retrieval.
- Added Ollama embedding calls via `/api/embeddings` with model:
  - default `embeddinggemma` (`OLLAMA_EMBED_MODEL` override supported)
- `answer_query()` now tries embedding retrieval first and falls back to lexical retrieval when needed.

### 11.3 Caching and performance improvements

We optimized major latency bottlenecks by avoiding per-request rebuilds.

- Added disk cache file:
  - `data/cache/embeddings.json`
- Added cache helpers:
  - `_notes_signature(...)`
  - `save_index_cache(...)`
  - `load_index_cache(...)`
- Added global in-memory singleton:
  - `_GLOBAL_INDEX`
  - `get_global_index(...)`
- Added `build_index_from_notes(...)` to load cache when valid, otherwise rebuild and save.
- Added `build_embedding_index_from_text(...)` for ad-hoc `corpus` usage in `/chat`.

Result:

- Normal `/chat` requests no longer re-read/re-chunk/re-embed all notes.
- Query embedding is computed at request time; chunk embeddings are reused.
- Cache signature includes chunking parameters/version to force safe rebuild when chunking behavior changes.

---

## 12. Step 4 upgrade: chunk quality, citations, and reasoning quality

We then improved evidence quality and output trustworthiness in this order.

### 12.1 Section/paragraph-aware chunking

`chunk_text(...)` was upgraded from fixed sliding windows to meaning-preserving chunking:

1. Normalize text/newlines.
2. Split by Markdown headings when present.
3. Split by paragraphs.
4. Pack paragraphs up to `chunk_size`.
5. Only split inside a paragraph when it is too long (with overlap fallback).

This gives cleaner chunks for retrieval and grounding.

### 12.2 Inline citation support

- `RagSource` now includes `citation`.
- Added `short_citation(title, chunk_id)` helper for labels like:
  - `Volkmann 2018, notes:108`
  - `Pointing & Belnap 2012, notes:31`
  - `Leo Weathering Notes, notes:<id>`
- Prompt context now includes cite labels and explicitly requires inline citations:
  - `[Author Year, chunk-id]`

### 12.3 Reasoning and synthesis prompt refinement

`_build_grounded_prompt(...)` was refined to improve faithfulness and synthesis:

- Use only provided context.
- Avoid contradictory “missing evidence” claims when evidence is present.
- Prioritize direct soil-formation mechanisms:
  - weathering, nutrient availability, carbon stabilization, microbial colonization, pedogenesis.
- Encourage cross-paper synthesis when multiple sources exist.
- Updated from rigid “exact structure” wording to a more natural “preferred response style” while keeping citation expectations strict.

### 12.4 Mechanism-specific reranking tweak

Added lightweight post-retrieval reranking for soil-mechanism questions:

- Detects mechanism-oriented soil queries with `_is_soil_mechanism_query(...)`.
- Applies `_prefer_mechanism_chunks(...)` boost:
  - explicit boost for `notes:108`
  - smaller boost for chunks mentioning core mechanism terms

This keeps retrieval flexible while nudging evidence toward the most relevant mechanism chunks.

---

## 13. Current behavior snapshot

As of now, the `/chat` pipeline is:

1. Load global embedding index from cache (or build once) for notes.
2. Embed query and retrieve top chunks semantically.
3. Apply mechanism-aware rerank for relevant soil-formation questions.
4. Build grounded prompt with citation labels.
5. Generate with Ollama `qwen2.5:3b` (or fallback extractive answer).
6. Return `answer`, `sources`, `uncertainty`, `model_used`, `generation_mode`.

The `/rag/query` endpoint remains available as a lexical “bring your own corpus” retrieval test endpoint.

---

## 14. Step 5 upgrade: faithfulness hardening and answer-quality stabilization

After iterative Swagger testing, we added another quality pass focused on: (1) avoiding hallucinated mechanisms, (2) improving source usage quality, and (3) stabilizing final answer formatting.

### 14.1 Stronger grounding constraints (controlled reasoning)

`_build_grounded_prompt(...)` now enforces:

- use only provided context
- combine across sources only when each part is cited
- no new mechanisms and no uncitable claims
- every scientific claim must have inline citation
- at least one claim must come from the highest-scoring source
- prioritize mechanistic explanations over generic summaries

This keeps reasoning useful while reducing over-interpretation.

### 14.2 Structured response requirement

Prompt now requests fixed headers:

- `Answer:`
- `Evidence:`
- `Synthesis:`
- `Uncertainty:`

And explicitly constrains content:

- answer in 2-4 cited sentences
- exactly 2 evidence bullets
- one synthesis sentence across at least two sources
- one short uncertainty note

### 14.3 Citation/title polish

- Citation labels were normalized with `short_citation(...)` to keep style consistent:
  - `Volkmann 2018, notes:<id>`
  - `Pointing & Belnap 2012, notes:<id>`
  - `Leo Weathering Notes, notes:<id>`
- `source_titles.json` includes:
  - `"leo_weathering": "Leo Weathering Notes"`

### 14.4 Unique chunk IDs across all notes

One important bug was fixed in `build_index_from_notes(...)`:

- chunk IDs are now globally unique across the full notes corpus (`notes:<global_idx>`)
- this prevents ID collisions between different source documents that previously reused `notes:<local_idx>`

Cache signature version was bumped so embeddings rebuild with the corrected ID scheme.

### 14.5 Retrieval quality filters and query-aware reranking

To improve evidence quality in top chunks, we added:

- `_is_low_signal_chunk(...)` to identify low-information chunks (citation/header-only snippets, placeholder DOI notes)
- `_query_aware_rerank(...)` for query-specific boosting (especially hydrology + microbiology mechanism queries)
- retained mechanism-aware rerank (`_prefer_mechanism_chunks(...)`) with source/mechanism weighting

`answer_query(...)` now applies:

1. embedding retrieval (or lexical fallback)
2. mechanism-aware rerank
3. query-aware rerank
4. low-signal filtering
5. top_k trimming

### 14.6 Output cleanup guardrail

Added `_clean_generated_answer(...)` post-processing to reduce prompt/template leakage in model output:

- removes accidental metadata-style citation/score artifacts
- fixes one common malformed section pattern (`Answer:` immediately followed by `Evidence:` with no content)

### 14.7 Current known status

- Retrieval quality is strong and generally surfaces relevant mechanism-heavy chunks.
- Faithfulness improved significantly (fewer unsupported mechanism claims).
- Remaining iteration focus is mostly on generation style polish (concise but informative section content), not core retrieval architecture.

---

## 15. PDF extraction (PyMuPDF primary)

PDF text extraction uses **PyMuPDF** (`import fitz`) as the **primary** extractor:

- **`scripts/extract_pdfs.py`** — builds markdown notes under `data/papers/notes/` from PDFs under `data/papers/raw/`.
- **`app/rag.py`** — `load_raw_documents()` uses the same primary path when loading raw PDFs (optional / future use).

**Fallback:** if PyMuPDF fails on a file, **`pypdf`** (`PdfReader`) is used so ingestion still works.

Install:

```bash
pip install pymupdf pypdf
```

---

## 16. Biosphere 2 CSV + Box integration

This step adds **tabular data** from Biosphere 2 (Box.com folder *“Biosphere 2 Oracle DB Data (Spring 2026)”* or local `data/csv/`) into the same **embedding index** as paper notes, plus an **SQLite analytical path** for aggregation-style questions.

### 16.1 Architecture (summary)

1. **`csv_loader.py`** — Authenticates to Box, downloads `*.csv` into **`data/csv/<SCHEMA>/`** (Oracle export layout: SENSORDB, LEO_CENTER, …) by default, or a **flat** single folder if `BOX_CSV_LAYOUT=flat`. Maintains `data/cache/csv_index.json` (keys like `SENSORDB/file.csv` → sha256) so unchanged files are skipped. Skips **`DATAVALUES.csv`** and **`EXPERIMENTLOG.csv`** and files over **`BOX_CSV_MAX_DOWNLOAD_MB`** (default 500 MB).
2. **`csv_chunker.py`** — Classifies each CSV (time-series vs event vs metadata), builds natural-language **`Chunk`** rows (`csv:0`, …), embeds them with the rest of the index, and loads tables into **`data/biosphere2.db`** (SQLite).
3. **`csv_query.py`** — For **analytical** questions (e.g. average, trend, total), asks Ollama for a read-only **`SELECT`**, runs it on SQLite, returns **`RagSource`** rows merged ahead of vector hits in **`answer_query()`**.
4. **`rag.py`** — `_notes_signature()` includes CSV mtimes + csv index mtime so **`embeddings.json`** invalidates when CSVs change; **`build_index_from_notes()`** merges CSV chunks before saving cache; **`reset_global_index()`** clears the in-memory singleton after ingest.
5. **`main.py`** — **`POST /csv/ingest`** and **`GET /csv/status`** for operator workflow.

### 16.2 Dependencies

From repo root (venv recommended):

```bash
pip install -r requirements.txt
```

Relevant packages: **`pandas`**, **`boxsdk`**, plus existing FastAPI / Ollama stack.

### 16.3 Environment variables

| Variable | Purpose |
|----------|---------|
| `BOX_ACCESS_TOKEN` or `BOX_DEVELOPER_TOKEN` | Box access / developer token for downloads. |
| `BOX_CLIENT_ID`, `BOX_CLIENT_SECRET` | Optional; passed to Box OAuth2 alongside the token when set. |
| `BOX_CSV_LAYOUT` | `oracle_schemas` (default): sync configured schema subfolders into `data/csv/<SCHEMA>/`. `flat`: single-folder sync (see `BOX_FOLDER_ID` / `BOX_CSV_FOLDER_NAME`). |
| `BOX_SCHEMA_FOLDERS_JSON` | Optional JSON object mapping schema name → Box folder id (overrides built-in Spring 2026 ids). |
| `BOX_B2_ORACLE_ROOT_FOLDER_ID` | Documented root id `368162384931` (not required for default schema sync). |
| `BOX_CSV_MAX_DOWNLOAD_MB` | Skip downloading files larger than this (default `500`). |
| `BOX_FOLDER_ID` | **Flat layout only:** sync this folder id; files land directly under `LEO_CSV_DIR`. |
| `BOX_CSV_FOLDER_NAME` | **Flat layout only:** search by folder name under Box root when `BOX_FOLDER_ID` unset. |
| `CSV_LARGE_FILE_BYTES` / `CSV_LARGE_FILE_NROWS` | Chunker: treat files larger than N bytes as “large” (head read for RAG; chunked SQLite load). |
| `LEO_CSV_DIR` | Override CSV directory (default: `data/csv`). |
| `LEO_CSV_INDEX_PATH` | Override hash index path (default: `data/cache/csv_index.json`). |

Ollama variables unchanged: `OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`.

### 16.4 Operator steps

**A. With Box configured**

1. In the **same terminal** used to start the API, export a Box token:

   ```bash
   export BOX_ACCESS_TOKEN="YOUR_BOX_TOKEN"
   # optional:
   # export BOX_DEVELOPER_TOKEN="YOUR_BOX_DEV_TOKEN"
   ```

   Notes:
   - Folder ID (for this dataset root): `368162384931`.
   - `368162384931` is a **folder id**, not an access token.
   - Developer tokens are short-lived; regenerate if ingest starts failing with auth errors.

2. Leave **`BOX_CSV_LAYOUT`** unset (default **`oracle_schemas`**) to sync built-in schema folder ids into `data/csv/SENSORDB/`, etc.
   - For single-folder sync, use:

   ```bash
   export BOX_CSV_LAYOUT=flat
   export BOX_FOLDER_ID=368162384931
   ```

3. Start the API (`uvicorn` as in §4).
4. Call **`POST /csv/ingest`** — downloads new/changed CSVs, refreshes SQLite, clears global index; next **`POST /chat`** rebuilds embeddings if cache signature changed.
5. Call **`GET /csv/status`** — confirms file count, chunk count, `last_synced`, and `db_tables`.

**B. Without Box (local CSV only)**

1. Copy `*.csv` files into **`data/csv/`** (optionally under subfolders such as **`data/csv/SENSORDB/`** to match the Box layout).
2. Call **`POST /csv/ingest`** (Box sync is skipped when no token / folder id is set; local files are still indexed).
3. Verify with **`GET /csv/status`**.

### 16.5 API reference (CSV)

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/csv/ingest` | Sync from Box (if configured) or use `data/csv/`; reset global index; next chat triggers rebuild. Response: `files_synced`, `chunks_added`, `duration_seconds`. |
| GET | `/csv/status` | `indexed_files`, `total_chunks`, `last_synced`, `db_tables`. |

### 16.6 Chat behavior

- **Semantic retrieval**: CSV-derived chunks live in the same **`EmbeddingIndex`** as notes; citations use titles like **“Biosphere 2 Oracle CSV: …”** and short labels **“B2 CSV”** / **“B2 SQL”** where applicable.
- **Analytical merge**: If the user question matches **`is_analytical_query()`** and the global corpus path is used (`corpus` omitted), **`run_csv_query()`** may prepend SQL result sources; **`generation_mode`** gains suffix **`+csv_sql`** when that path runs.

### 16.7 Cache invalidation

The embedding cache signature (`_notes_signature`) includes:

- note `*.md` mtimes under `data/papers/notes/`
- each **`data/csv/**/*.csv`** mtime (recursive, including `data/csv/SENSORDB/...`)
- **`data/cache/csv_index.json`** mtime (when present)

So adding or updating CSVs (or Box sync updating the index file) forces a **new** `embeddings.json` build on the next cold load, keeping vectors aligned with disk.

### 16.8 Security note (SQL path)

`csv_query.py` only allows **read-only `SELECT`**-style statements (no `INSERT` / `UPDATE` / `DELETE` / DDL). SQL is still model-generated — use a read-only DB user in production if you expose this beyond a trusted lab network.

---

## 17. Step 6 upgrade: response formatting hardening + Box operator guide refresh

After additional `/chat` tests, we added a cleanup pass in `app/rag.py` to stabilize section formatting across small-model output variations and improve reliability for user-facing responses.

### 17.1 Output post-processing guardrails

`_clean_generated_answer(...)` now chains a series of normalizers:

1. Removes orphan bullets after `Answer:` (fixes malformed `Answer` starts).
2. Strips leaked `score=...` metadata in generated text.
3. Normalizes legacy metadata citation forms.
4. Fills empty `Answer:` from `Synthesis:` when model skips answer body.
5. De-duplicates identical `Answer` and `Synthesis` content.
6. Appends citation brackets from Evidence into `Answer` when missing.
7. Removes repeated section headers (`Answer/Evidence/Synthesis/Uncertainty`) while keeping body lines.
8. Normalizes spacing between sections to one blank line.
9. Enforces spacing after citations when models emit `]word` without a space.

### 17.2 Prompt routing updates

`_build_grounded_prompt(...)` now uses query intent modes:

- **soil mechanism mode** (`_is_soil_mechanism_query`) for mechanism-heavy soil questions.
- **main goals mode** (`_is_main_goals_query`) for summary/goal prompts about LEO:
  - prioritize core scientific goals first (coupled process science + modeling/prediction),
  - keep collaboration/outreach/cyber-infrastructure as secondary enabling context.

### 17.3 Retrieval trimming resilience

To avoid returning fewer than requested sources after low-signal filtering:

- retrieval fetches with margin (`_retrieval_fetch_k(top_k, n_chunks)`),
- then filters/reranks and trims to `top_k`,
- and slightly increases uncertainty when post-filter hits are below requested `top_k`.

### 17.4 Current chat output contract (practical)

`POST /chat` now aims to consistently return:

- `Answer:` paragraph with inline citations,
- exactly two Evidence bullets (model-dependent, but stabilized by cleanup),
- one Synthesis sentence (or safe fallback sentence),
- one Uncertainty sentence tied to the asked question.

This is now robust enough for operator demos and repeated Swagger testing without manual output cleanup.
