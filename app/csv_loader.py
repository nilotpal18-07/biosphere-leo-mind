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

# Known unusable or unsafe to ingest whole-file
SKIP_FILE_NAMES = frozenset(
    {
        "EXPERIMENTLOG.csv",  # header-only in many exports
        "DATAVALUES.csv",  # can be huge (tens of GB); use dedicated pipeline if needed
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
    - Default **oracle_schemas** — uses ``BOX_SCHEMA_FOLDERS_JSON`` or built-in schema folder IDs
      and writes ``data/csv/<SCHEMA>/*.csv``.
    """
    layout = os.getenv("BOX_CSV_LAYOUT", "oracle_schemas").strip().lower()
    if layout == "flat":
        return sync_from_box_flat_folder(folder_name)
    return sync_from_box_oracle_schemas()


def get_unprocessed_csvs(csv_dir: Path | None = None) -> list[Path]:
    """Return all CSV paths under csv_dir (recursively), for local ingest / status."""
    base = csv_dir or CSV_DIR
    if not base.exists():
        return []
    return sorted(base.rglob("*.csv"))
