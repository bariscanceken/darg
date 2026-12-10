"""The offline assistant pack for the app: GET /cevrimdisi (manifest) and GET /cevrimdisi/{name} (its files).

The pack is built by `python -m src.edge.release` into data/edge/release_vN/ and copied to the server's
data/edge/release/ (git-ignored, like the indexes; the version is in the manifest): the
offline pack's texts and vectors, the phone's E5 model and tokenizer, and manifest.json with sizes, checksums and the
answer algorithm's rules. The app downloads it once (Kütüphane › Çevrimdışı asistan) and answers on the phone when
this server cannot be reached. Without a built pack these endpoints answer 404.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

RELEASE_DIR = Path("data/edge/release")
MISSING = "Çevrimdışı asistan paketi bu sunucuda yok."
MEDIA_TYPES = {".json": "application/json", ".bin": "application/octet-stream"}

router = APIRouter()
_cache: dict[str, Any] = {}


def manifest(release_dir: Path | None = None) -> dict[str, Any] | None:
    """manifest.json of the built pack (re-read when the file changes), or None."""
    path = (release_dir or RELEASE_DIR) / "manifest.json"
    try:
        stamp = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None
    if _cache.get("key") != (str(path), stamp):
        _cache["key"], _cache["value"] = (str(path), stamp), json.loads(path.read_text(encoding="utf-8"))
    return _cache["value"]


@router.get("/cevrimdisi")
def offline_manifest() -> dict[str, Any]:
    data = manifest()
    if data is None:
        raise HTTPException(status_code=404, detail=MISSING)
    return data


@router.get("/cevrimdisi/{name}")
def offline_file(name: str) -> FileResponse:
    data = manifest()
    if data is None:
        raise HTTPException(status_code=404, detail=MISSING)
    if name not in {file["ad"] for file in data["dosyalar"]}:  # only the listed files, never a path
        raise HTTPException(status_code=404, detail="Böyle bir dosya yok.")
    path = RELEASE_DIR / name
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix, "application/octet-stream"), filename=name)
