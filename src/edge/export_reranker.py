"""Shrink the reranker (a cross-encoder) for the phone, like the E5 model (src.edge.export_model).

    python -m src.edge.export_reranker          # data/edge/model_v4/reranker.bin + reranker_report.json

The reranker reads a question and one sentence together and gives a relevance score: in the offline answer it orders
the sentences of the best sections (src.edge.offline_answer), which a vector search alone does poorly (a sentence
that only resembles the question wins). It is the cross-encoder the server already uses
(cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, multilingual MS MARCO); it has the same XLM-R vocabulary and the same
12 x 384 build as multilingual-e5-small, so the phone's pruned tokenizer and encoder serve both: its word
embeddings are cut to the pieces E5's export kept (same order, so the same token ids), weights to int8, and the file
is version 2 of the E5 model file (LayerNorm epsilon 1e-5, score head on the first token; src.edge.encoder).
XLM-R counts positions from 2: positions 2.. are stored as rows 0.., so the phone needs no offset.

The report compares the int8 model with the original (PyTorch, float32) on dev questions and sentences of the pack:
token ids equal to Hugging Face's, score differences, and how often both put the same sentence first.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .encoder import MAGIC, SCORE_VERSION, Encoder
from .export_model import quantize_rows
from .tokenizer import UnigramTokenizer

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MODEL_DIR = Path("data/edge/model_v4")
PACK_FILE = Path("data/edge/pack_v2/pack.json")
DEV_FILE = Path("data/edge/train_v2/dev.jsonl")
MAX_TOKENS = 160          # question + section + sentence; longer pairs are cut (encode_pair)
POSITION_OFFSET = 2       # XLM-R: padding id 1, positions start at 2


def kept_ids(tokenizer_file: Path, hf_vocab: list[list[Any]]) -> list[int]:
    """The original ids of the pieces E5's export kept, in the pruned tokenizer's order."""
    original = {piece: i for i, (piece, _) in enumerate(hf_vocab)}
    pieces = json.loads(tokenizer_file.read_text(encoding="utf-8"))["pieces"]
    return [original[piece] for piece in pieces]


def write_reranker(state: dict[str, Any], config: Any, kept: list[int], path: Path) -> None:
    def floats(array: Any) -> bytes:
        return np.ascontiguousarray(array, dtype="<f4").tobytes()

    def matrix(array: Any) -> bytes:
        quantized, scales = quantize_rows(np.asarray(array, dtype=np.float32))
        return quantized.tobytes() + floats(scales)

    get = lambda name: state[name].float().numpy()  # noqa: E731
    hidden, layers = config.hidden_size, config.num_hidden_layers
    parts = [MAGIC, struct.pack("<7I", SCORE_VERSION, len(kept), hidden, layers, config.num_attention_heads,
                                config.intermediate_size, MAX_TOKENS),
             struct.pack("<fI", config.layer_norm_eps, 1)]
    parts.append(matrix(get("roberta.embeddings.word_embeddings.weight")[kept]))
    parts.append(floats(get("roberta.embeddings.position_embeddings.weight")[POSITION_OFFSET:POSITION_OFFSET + MAX_TOKENS]))
    parts.append(floats(get("roberta.embeddings.token_type_embeddings.weight")[0]))
    parts += [floats(get("roberta.embeddings.LayerNorm.weight")), floats(get("roberta.embeddings.LayerNorm.bias"))]
    for n in range(layers):
        prefix = f"roberta.encoder.layer.{n}."
        for name in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            parts += [matrix(get(prefix + name + ".weight")), floats(get(prefix + name + ".bias"))]
        parts += [floats(get(prefix + "attention.output.LayerNorm.weight")),
                  floats(get(prefix + "attention.output.LayerNorm.bias"))]
        for name in ("intermediate.dense", "output.dense"):
            parts += [matrix(get(prefix + name + ".weight")), floats(get(prefix + name + ".bias"))]
        parts += [floats(get(prefix + "output.LayerNorm.weight")), floats(get(prefix + "output.LayerNorm.bias"))]
    parts += [matrix(get("classifier.dense.weight")), floats(get("classifier.dense.bias")),
              floats(get("classifier.out_proj.weight")[0]), floats(get("classifier.out_proj.bias"))]
    path.write_bytes(b"".join(parts))


def section_of(pack: dict[str, Any], sentence: int) -> str:
    header = pack["passages"][pack["sentences"][sentence]["passage"]]["header"]
    return header.split("›")[-1].strip() if header else ""


def check(model: Any, hf_tokenizer: Any, ours: UnigramTokenizer, reranker: Encoder, kept: list[int],
          limit: int = 40) -> dict[str, Any]:
    """Our int8 scores and token ids against the original model, on dev questions x sentences of the pack."""
    import torch

    pack = json.loads(PACK_FILE.read_text(encoding="utf-8"))
    by_chunk = {p["chunkId"]: n for n, p in enumerate(pack["passages"])}
    rows = [json.loads(line) for line in DEV_FILE.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]
    ids_equal = pairs = top_same = 0
    differences = []
    for row in rows:
        passage = by_chunk[row["chunk_id"]]
        candidates = [n for n, s in enumerate(pack["sentences"]) if s["shown"] and s["passage"] in
                      (passage - 1, passage, passage + 1)][:8]
        if len(candidates) < 2:
            continue
        texts = [f"{section_of(pack, n)}: {pack['sentences'][n]['text']}" for n in candidates]
        encoded = hf_tokenizer([row["query"]] * len(texts), texts, truncation="longest_first", max_length=MAX_TOKENS,
                               padding=True, return_tensors="pt")
        with torch.no_grad():
            original = model(**encoded).logits[:, 0].numpy()
        mine = []
        for text, hf_ids, mask in zip(texts, encoded["input_ids"], encoded["attention_mask"]):
            pair = ours.encode_pair(row["query"], text, MAX_TOKENS)
            ids_equal += [kept[i] for i in pair] == hf_ids[mask.bool()].tolist()
            pairs += 1
            mine.append(reranker.score_ids(pair))
        differences += list(np.abs(np.array(mine) - original))
        top_same += int(np.argmax(mine)) == int(np.argmax(original))
    return {"pairs": pairs, "token_ids_equal_hugging_face": ids_equal, "questions": len(rows),
            "same_first_sentence": top_same, "score_difference_mean": round(float(np.mean(differences)), 4),
            "score_difference_max": round(float(np.max(differences)), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder = Path(snapshot_download(args.model))
    model = AutoModelForSequenceClassification.from_pretrained(folder).eval()
    hf_tokenizer = AutoTokenizer.from_pretrained(folder)
    hf_vocab = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    kept = kept_ids(args.model_dir / "tokenizer.json", hf_vocab)
    path = args.model_dir / "reranker.bin"
    write_reranker(model.state_dict(), model.config, kept, path)
    report = {"model": args.model, "file": str(path), "bytes": path.stat().st_size, "vocabulary": len(kept),
              "max_tokens": MAX_TOKENS,
              **check(model, hf_tokenizer, UnigramTokenizer.load(args.model_dir / "tokenizer.json"), Encoder(path), kept)}
    (args.model_dir / "reranker_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
