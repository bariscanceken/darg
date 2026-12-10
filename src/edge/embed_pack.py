"""Pre-compute the offline pack's passage and sentence vectors (the phone only embeds the question).

    python -m src.edge.embed_pack --model models/e5_darg_v1/epoch_2     # data/edge/pack_v2/vectors.bin (+ cards.bin)

Passages are embedded as "passage: <header line>\\n<body>" (as in training and evaluation), sentences as
"passage: <header line>\\n<sentence>", so a short sentence keeps the context of its section ("Deprem sırasında ›
Evdeyseniz"). Only shown sentences are embedded; hidden ones get a zero row so rows stay aligned with the pack.

The ready answer cards' ways of asking are embedded as questions ("query: ...") into cards.bin, the same format
with the card questions as "passages" and no sentences.
File (little endian): b"DEVQ", u32 version, u32 dimension, u32 passages, u32 sentences, then for passages and for
sentences: int8 rows + one float32 scale per row (vector ~= int8 x scale; vectors are unit length before rounding).
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from .export_model import quantize_rows

PACK_FILE = Path("data/edge/pack_v2/pack.json")
OUTPUT_FILE = Path("data/edge/pack_v2/vectors.bin")
MAGIC = b"DEVQ"
VERSION = 1
MAX_TOKENS = 512


def sentence_text(pack: dict[str, Any], sentence: dict[str, Any]) -> str:
    return f"passage: {pack['passages'][sentence['passage']]['header']}\n{sentence['text']}"


def embed(model_name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the GPU when PyTorch sees one
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch: less padding
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=MAX_TOKENS,
                              return_tensors="pt").to(device)
            output = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            vectors[rows] = F.normalize((output * mask).sum(1) / mask.sum(1), dim=-1).cpu().numpy()
    return vectors


def write_vectors(path: Path, passages: np.ndarray, sentences: np.ndarray) -> None:
    parts = [MAGIC, struct.pack("<4I", VERSION, passages.shape[1], len(passages), len(sentences))]
    for matrix in (passages, sentences):
        quantized, scales = quantize_rows(matrix)
        parts += [quantized.tobytes(), np.ascontiguousarray(scales, dtype="<f4").tobytes()]
    path.write_bytes(b"".join(parts))


def read_vectors(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(passage vectors, sentence vectors) as float32, exactly as the phone reads them."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"{path} is not a DARG vector file")
    version, dimension, passage_count, sentence_count = struct.unpack_from("<4I", data, 4)
    if version != VERSION:
        raise ValueError(f"vector file version {version}, expected {VERSION}")
    offset = 20
    matrices = []
    for count in (passage_count, sentence_count):
        quantized = np.frombuffer(data, dtype=np.int8, count=count * dimension, offset=offset)
        offset += count * dimension
        scales = np.frombuffer(data, dtype="<f4", count=count, offset=offset)
        offset += 4 * count
        matrices.append(quantized.reshape(count, dimension).astype(np.float32) * scales[:, None])
    return matrices[0], matrices[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed the offline pack's passages and sentences.")
    parser.add_argument("--model", required=True, help="Hugging Face name or fine-tuned checkpoint folder")
    parser.add_argument("--pack", type=Path, default=PACK_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()
    started = time.time()
    pack = json.loads(args.pack.read_text(encoding="utf-8"))
    passages = embed(args.model, [f"passage: {p['text']}" for p in pack["passages"]])
    shown = [n for n, s in enumerate(pack["sentences"]) if s["shown"]]
    sentences = np.zeros((len(pack["sentences"]), passages.shape[1]), dtype=np.float32)
    sentences[shown] = embed(args.model, [sentence_text(pack, pack["sentences"][n]) for n in shown])
    write_vectors(args.output, passages, sentences)
    print(f"{len(passages)} passages, {len(shown)} of {len(sentences)} sentences -> {args.output} "
          f"({args.output.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f} s)")
    asked = [question for card in pack.get("answerCards", []) for question in card["questions"]]
    cards_file = args.output.with_name("cards.bin")
    if asked:
        write_vectors(cards_file, embed(args.model, [f"query: {q}" for q in asked]),
                      np.zeros((0, passages.shape[1]), dtype=np.float32))
        print(f"{len(asked)} ways of asking {len(pack['answerCards'])} answer cards -> {cards_file}")
    elif cards_file.exists():
        cards_file.unlink()


if __name__ == "__main__":
    main()
