"""Download Biosphere 2 Oracle CSV exports from Box.com into data/csv/ with hash-based skip."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

CSV_DIR = Path(os.getenv("LEO_CSV_DIR", "data/csv"))
CSV_INDEX_PATH = Path(os.getenv("LEO_CSV_INDEX_PATH", "data/cache/csv_index.json"))

# Top-level Box folder: "Biosphere 2 Oracle DB Data (Spring 2026)"
BOX_B2_ORACLE_ROOT_FOLDER_ID = os.getenv("BOX_B2_ORACLE_ROOT_FOLDER_ID", "368162384931")

# Schema subfolder IDs (Spring 2026 Oracle export layout)
DEFAULT_BOX_SCHEMA_FOLDERS: dict[str, str] = {
    "SENSORDB": "368206055543",
    "LEO_CENTER": "369439004949",
    "LEO_CHEM": "368204913247",
    "B2PODS": "368213116216",
    "BIOMS": "368212002162",
    "LEO_GENERAL": "368211604177",
}

# Targeted LEO DATAVALUES inventory (Spring 2026 snapshot).
# Includes variant filenames/schemas for HF and ocean biome feeds.
LEO_DATAVALUES_REGISTRY: list[dict[str, str]] = [
    {"schema": "LEO_CENTER", "file_id": "2155264778142", "filename": "DATAVALUES.csv", "schema_type": "standard"},
    {"schema": "LEO_EAST", "file_id": "2155687600497", "filename": "DATAVALUES.csv", "schema_type": "standard"},
    {"schema": "LEO_WEST", "file_id": "2155468350260", "filename": "DATAVALUES.csv", "schema_type": "standard"},
    {"schema": "LEO_MINI", "file_id": "2149233272498", "filename": "DATAVALUES.csv", "schema_type": "standard"},
    {"schema": "LEO_GENERAL", "file_id": "2148029197940", "filename": "DATAVALUES.csv", "schema_type": "standard"},
    {"schema": "LEO_CHEM", "file_id": "2148002739910", "filename": "DATAVALUES.csv", "schema_type": "standard"},
    {"schema": "LEO_GUEST", "file_id": "2148009918005", "filename": "DATAVALUESOCEAN.csv", "schema_type": "ocean"},
    {"schema": "LEO_CENTER_HF", "file_id": "2148039522577", "filename": "DATAVALUES_CSAT3.csv", "schema_type": "csat3_hf"},
    {"schema": "LEO_EAST_HF", "file_id": "2148014720661", "filename": "DATAVALUES_CSAT3.csv", "schema_type": "csat3_hf"},
    {"schema": "LEO_WEST_HF", "file_id": "2148019983946", "filename": "DATAVALUES_CSAT3.csv", "schema_type": "csat3_hf"},
]

# Known unusable files to skip
SKIP_FILE_NAMES = frozenset(
    {
        "EXPERIMENTLOG.csv",  # header-only in many exports
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _load_index() -> dict[str, str]:
    if not CSV_INDEX_PATH.exists():
        return {}
    try:
        raw = json.loads(CSV_INDEX_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _save_index(idx: dict[str, str]) -> None:
    CSV_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    CSV_INDEX_PATH.write_text(json.dumps(idx, indent=2, sort_keys=True), encoding="utf-8")


def _schema_folder_map() -> dict[str, str]:
    raw = os.getenv("BOX_SCHEMA_FOLDERS_JSON", "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in parsed.items()):
                return dict(parsed)
        except json.JSONDecodeError:
            pass
    return dict(DEFAULT_BOX_SCHEMA_FOLDERS)


def authenticate_box() -> Any:
    """Return an authenticated Box Client. Requires boxsdk + env configuration."""
    try:
        from boxsdk import Client
        from boxsdk.auth.oauth2 import OAuth2
    except ImportError as e:
        raise ImportError("Install boxsdk: pip install boxsdk") from e

    token = (
        os.getenv("BOX_ACCESS_TOKEN", "").strip()
        or os.getenv("BOX_DEVELOPER_TOKEN", "").strip()
    )
    client_id = os.getenv("BOX_CLIENT_ID", "").strip()
    client_secret = os.getenv("BOX_CLIENT_SECRET", "").strip()

    if token:
        auth = OAuth2(
            client_id=client_id or "unused",
            client_secret=client_secret or "unused",
            access_token=token,
        )
        return Client(auth)

    raise RuntimeError(
        "Box authentication not configured. Set BOX_ACCESS_TOKEN or BOX_DEVELOPER_TOKEN "
        "(and optionally BOX_CLIENT_ID / BOX_CLIENT_SECRET), or place CSVs under data/csv/ locally."
    )


def _find_folder_by_name(client: Any, folder_id: str, target_name: str) -> Any | None:
    folder = client.folder(folder_id).get()
    for item in folder.get_items(limit=1000):
        if item.type == "folder" and item.name == target_name:
            return client.folder(item.id).get()
        if item.type == "folder":
            found = _find_folder_by_name(client, str(item.id), target_name)
            if found is not None:
                return found
    return None


def sync_from_box_oracle_schemas(
    *,
    skip_larger_than_mb: int | None = None,
) -> list[Path]:
    """
    Download *.csv from configured Oracle schema folders into data/csv/<SCHEMA>/.

    Index keys are ``schema/filename`` so names can repeat across schemas.
    """
    limit_mb = skip_larger_than_mb
    if limit_mb is None:
        limit_mb = int(os.getenv("BOX_CSV_MAX_DOWNLOAD_MB", "500"))
    size_limit = max(1, limit_mb) * 1024 * 1024

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    client = authenticate_box()
    index = _load_index()
    touched: list[Path] = []

    for schema_name, fid in _schema_folder_map().items():
        schema_dir = CSV_DIR / schema_name
        schema_dir.mkdir(parents=True, exist_ok=True)
        folder = client.folder(fid).get()
        for item in folder.get_items(limit=5000):
            if item.type != "file":
                continue
            name = getattr(item, "name", "") or ""
            if not name.lower().endswith(".csv"):
                continue
            if name in SKIP_FILE_NAMES:
                continue
            cache_key = f"{schema_name}/{name}"
            local_path = schema_dir / name

            try:
                finfo = client.file(item.id).get()
                fsize = int(getattr(finfo, "size", 0) or 0)
            except Exception:
                fsize = 0
            if fsize > size_limit:
                continue

            if local_path.exists():
                digest_existing = _sha256_file(local_path)
                if index.get(cache_key) == digest_existing:
                    touched.append(local_path)
                    continue

            tmp_path = local_path.with_suffix(local_path.suffix + ".part")
            try:
                with tmp_path.open("wb") as out:
                    client.file(item.id).download_to(out)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                continue
            tmp_path.replace(local_path)
            index[cache_key] = _sha256_file(local_path)
            touched.append(local_path)

    _save_index(index)
    return touched


def sync_from_box_leo_datavalues(
    *,
    root_folder_id: str | None = None,
) -> list[Path]:
    """
    Download only DATAVALUES.csv from child folders whose names start with "LEO".

    Folder discovery happens dynamically under ``BOX_B2_ORACLE_ROOT_FOLDER_ID`` (default
    root: Biosphere 2 Oracle DB Data (Spring 2026)).
    """
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    client = authenticate_box()
    index = _load_index()
    touched: list[Path] = []
    schema_filter_raw = os.getenv("BOX_LEO_SCHEMAS", "").strip()
    schema_filter = {
        s.strip().upper()
        for s in schema_filter_raw.split(",")
        if s.strip()
    }

    # Optional soft cap to avoid accidental 60-80GB downloads.
    # Set BOX_CSV_MAX_DOWNLOAD_GB=0 to disable the cap.
    limit_raw = os.getenv("BOX_CSV_MAX_DOWNLOAD_GB", "5").strip()
    try:
        limit_gb = float(limit_raw)
    except ValueError:
        limit_gb = 5.0
    size_limit = float("inf") if limit_gb <= 0 else limit_gb * 1024**3

    root_id = (root_folder_id or BOX_B2_ORACLE_ROOT_FOLDER_ID).strip()
    # Direct-ID path first (fast, avoids listing giant folders).
    for entry in LEO_DATAVALUES_REGISTRY:
        schema_name = entry["schema"]
        file_id = entry["file_id"]
        filename = entry["filename"]
        if schema_filter and schema_name.upper() not in schema_filter:
            continue
        schema_dir = CSV_DIR / schema_name
        schema_dir.mkdir(parents=True, exist_ok=True)
        cache_key = f"{schema_name}/{filename}"
        local_path = schema_dir / filename

        try:
            finfo = client.file(file_id).get()
            fsize = int(getattr(finfo, "size", 0) or 0)
        except Exception:
            fsize = 0
        if fsize > size_limit:
            continue

        if local_path.exists():
            digest_existing = _sha256_file(local_path)
            if index.get(cache_key) == digest_existing:
                touched.append(local_path)
                continue

        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        try:
            with tmp_path.open("wb") as out:
                client.file(file_id).download_to(out)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            continue
        tmp_path.replace(local_path)
        index[cache_key] = _sha256_file(local_path)
        touched.append(local_path)

    # Optional dynamic fallback: discover additional LEO* folders not in fixed map.
    root = client.folder(root_id).get()
    known = {entry["schema"].upper() for entry in LEO_DATAVALUES_REGISTRY}
    for item in root.get_items(limit=5000):
        if item.type != "folder":
            continue
        folder_name = (getattr(item, "name", "") or "").strip()
        folder_upper = folder_name.upper()
        if not folder_upper.startswith("LEO") or folder_upper in known:
            continue
        if schema_filter and folder_upper not in schema_filter:
            continue

        schema_dir = CSV_DIR / folder_name
        schema_dir.mkdir(parents=True, exist_ok=True)
        folder = client.folder(item.id).get()
        for child in folder.get_items(limit=5000):
            if child.type != "file":
                continue
            name = getattr(child, "name", "") or ""
            up = name.upper()
            if not (up == "DATAVALUES.CSV" or up == "DATAVALUESOCEAN.CSV" or up.startswith("DATAVALUES_")):
                continue

            cache_key = f"{folder_name}/{name}"
            local_path = schema_dir / name
            if local_path.exists():
                digest_existing = _sha256_file(local_path)
                if index.get(cache_key) == digest_existing:
                    touched.append(local_path)
                    continue

            tmp_path = local_path.with_suffix(local_path.suffix + ".part")
            try:
                with tmp_path.open("wb") as out:
                    client.file(child.id).download_to(out)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                continue
            tmp_path.replace(local_path)
            index[cache_key] = _sha256_file(local_path)
            touched.append(local_path)

    _save_index(index)
    return touched


def sync_from_box_flat_folder(folder_name: str | None = None) -> list[Path]:
    """
    Legacy: download all *.csv from a single Box folder into CSV_DIR (flat).
    Skips files whose SHA256 matches csv_index.json (key = filename only).
    """
    folder_name = folder_name or os.getenv(
        "BOX_CSV_FOLDER_NAME",
        "Biosphere 2 Oracle DB Data (Spring 2026)",
    )
    CSV_DIR.mkdir(parents=True, exist_ok=True)

    client = authenticate_box()
    index = _load_index()

    folder_id_override = os.getenv("BOX_FOLDER_ID", "").strip()
    if folder_id_override:
        target = client.folder(folder_id_override).get()
    else:
        target = _find_folder_by_name(client, "0", folder_name)
        if target is None:
            raise FileNotFoundError(
                f'Box folder named "{folder_name}" not found under root. '
                "Set BOX_FOLDER_ID to the folder ID from Box web UI."
            )

    touched: list[Path] = []
    for item in target.get_items(limit=2000):
        if item.type != "file":
            continue
        name = getattr(item, "name", "") or ""
        if not name.lower().endswith(".csv") or name in SKIP_FILE_NAMES:
            continue
        local_path = CSV_DIR / name
        if local_path.exists():
            digest_existing = _sha256_file(local_path)
            if index.get(name) == digest_existing:
                touched.append(local_path)
                continue
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        try:
            with tmp_path.open("wb") as out:
                client.file(item.id).download_to(out)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            continue
        tmp_path.replace(local_path)
        digest = _sha256_file(local_path)
        index[name] = digest
        touched.append(local_path)

    _save_index(index)
    return touched


def sync_from_box(folder_name: str | None = None) -> list[Path]:
    """
    Box CSV sync entry point.

    - ``BOX_CSV_LAYOUT=flat`` — single folder (``BOX_FOLDER_ID`` or search by ``folder_name``).
    - ``BOX_CSV_LAYOUT=leo_datavalues`` — dynamic discovery under root: only folders
      starting with ``LEO`` and only ``DATAVALUES.csv`` from each.
    - Default **oracle_schemas** — uses ``BOX_SCHEMA_FOLDERS_JSON`` or built-in schema folder IDs
      and writes ``data/csv/<SCHEMA>/*.csv``.
    """
    layout = os.getenv("BOX_CSV_LAYOUT", "oracle_schemas").strip().lower()
    if layout == "flat":
        return sync_from_box_flat_folder(folder_name)
    if layout == "leo_datavalues":
        return sync_from_box_leo_datavalues()
    return sync_from_box_oracle_schemas()


def get_unprocessed_csvs(csv_dir: Path | None = None) -> list[Path]:
    """Return all CSV paths under csv_dir (recursively), for local ingest / status."""
    base = csv_dir or CSV_DIR
    if not base.exists():
        return []
    return sorted(base.rglob("*.csv"))
