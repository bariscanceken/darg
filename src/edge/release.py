"""Put the offline assistant pack together for the phone: data/edge/release_v2/ with manifest.json.

    python -m src.edge.release --model-name "e5_darg_v1 epoch 2"

Copies pack.json, vectors.bin and cards.bin (data/edge/pack_v2, src.edge.pack + src.edge.embed_pack) and e5.bin and
tokenizer.json (data/edge/model_v4, src.edge.export_model), and writes manifest.json: a version (date + checksum),
the files with sizes and SHA-256, and the answer algorithm's rules, fixed texts and constants (offline_answer.SPEC),
so the phone runs exactly what the Python reference was measured with. The API serves the folder at /cevrimdisi
(src/api/offline.py). On the server, copy the folder to data/edge/release/ (see deploy/KURULUM.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .offline_answer import MODEL_DIR, PACK_DIR, SPEC

RELEASE_DIR = Path("data/edge/release_v2")
FILES = [(PACK_DIR, "pack.json"), (PACK_DIR, "vectors.bin"), (PACK_DIR, "cards.bin"), (MODEL_DIR, "e5.bin"),
         (MODEL_DIR, "tokenizer.json")]
# The reranker (~35 MB) goes into the release only when the answer constants use it.
if SPEC["config"].get("rerankCandidates", 0) > 0:
    FILES.append((MODEL_DIR, "reranker.bin"))
DESCRIPTION = ("{documents} AFAD belgesinden (vatandaş rehberleri, sözlükler, broşürler) {passages} bölüm, {cards} il "
               "kartı ve telefonda çalışan E5 modeli (int8). Cevaplar belgelerden seçilen cümlelerdir; güncel bilgi "
               "yoktur.")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(model_name: str, output: Path = RELEASE_DIR) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    files = []
    for folder, name in FILES:
        shutil.copyfile(folder / name, output / name)
        files.append({"ad": name, "boyut": (output / name).stat().st_size, "sha256": sha256(output / name)})
    spec_text = json.dumps(SPEC, ensure_ascii=False, sort_keys=True)
    fingerprint = hashlib.sha256((spec_text + "".join(f["sha256"] for f in files)).encode()).hexdigest()[:8]
    now = datetime.now(timezone.utc)
    pack = json.loads((output / "pack.json").read_text(encoding="utf-8"))
    description = DESCRIPTION.format(documents=len(pack["documents"]), passages=f"{len(pack['passages']):,}"
                                     .replace(",", "."), cards=len(pack["cards"]))
    manifest = {"surum": f"{now:%Y-%m-%d}-{fingerprint}", "olusturma": now.isoformat(timespec="seconds"),
                "aciklama": description, "model": model_name, "dosyalar": files, "spec": SPEC}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the offline assistant pack the app downloads.")
    parser.add_argument("--model-name", required=True, help="which E5 model e5.bin holds (shown in the manifest)")
    parser.add_argument("--output", type=Path, default=RELEASE_DIR)
    args = parser.parse_args()
    manifest = build(args.model_name, args.output)
    total = sum(f["boyut"] for f in manifest["dosyalar"])
    print(f"{manifest['surum']}: {len(manifest['dosyalar'])} files, {total / 1e6:.1f} MB -> {args.output}")


if __name__ == "__main__":
    main()
