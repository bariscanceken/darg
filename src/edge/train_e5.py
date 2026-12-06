"""Fine-tune multilingual-e5-small on DARG pairs (an NVIDIA GPU: a few minutes; CPU only: about 1.5 hours).

    python -m src.edge.train_e5                       # models/e5_darg_v1/epoch_1, epoch_2 + dev metrics

Runs on the GPU when PyTorch sees one (a CUDA build of torch; the RTX 50 series needs CUDA 12.8 or newer).

Contrastive training (InfoNCE with in-batch negatives, the loss E5 itself was trained with): each question must score
its own passage above the other passages of the batch. A batch never holds two pairs of the same passage, so no
correct passage is used as a negative. The word-embedding table is frozen: the training data is small, and a frozen
table keeps the vocabulary pruning of src.edge.export_model exact (rows are only removed, never changed).
Written questions are the only pairs in the user's own style, so they are repeated three times per epoch; glossary
pairs are capped (two editions of the same glossary would otherwise dominate).

After every epoch the model is scored on the dev questions (sections never seen in training): Hit@k and MRR of the
gold passage among all pack passages. The base model is scored the same way first, as the baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE_MODEL = "intfloat/multilingual-e5-small"
TRAIN_FILE = Path("data/edge/train_v1/train.jsonl")
DEV_FILE = Path("data/edge/train_v1/dev.jsonl")
PACK_FILE = Path("data/edge/pack_v1/pack.json")
OUTPUT_DIR = Path("models/e5_darg_v1")
SEED = 2026
WRITTEN_REPEATS = 3
GLOSSARY_CAP = 600
BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE = 2e-5
WARMUP_SHARE = 0.1
SCALE = 20.0  # cosine similarity x 20 = logits (sentence-transformers' default for this loss)
QUERY_MAX_TOKENS = 64
PASSAGE_MAX_TOKENS = 320
EVAL_PASSAGE_MAX_TOKENS = 512


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean_pool(model: Any, tokenizer: Any, texts: list[str], max_tokens: int) -> torch.Tensor:
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_tokens, return_tensors="pt")
    batch = batch.to(model.device)
    output = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).float()
    return F.normalize((output * mask).sum(1) / mask.sum(1), dim=-1)


@torch.no_grad()
def encode(model: Any, tokenizer: Any, texts: list[str], max_tokens: int, batch_size: int = 32) -> np.ndarray:
    model.eval()
    vectors = [mean_pool(model, tokenizer, texts[i:i + batch_size], max_tokens).cpu().numpy()
               for i in range(0, len(texts), batch_size)]
    return np.concatenate(vectors)


def evaluate(model: Any, tokenizer: Any, pack: dict[str, Any], dev: list[dict[str, Any]],
             passage_vectors: np.ndarray | None = None) -> dict[str, float]:
    if passage_vectors is None:
        passage_vectors = encode(model, tokenizer, [f"passage: {p['text']}" for p in pack["passages"]],
                                 EVAL_PASSAGE_MAX_TOKENS)
    row = {p["chunkId"]: n for n, p in enumerate(pack["passages"])}
    queries = encode(model, tokenizer, [f"query: {d['query']}" for d in dev], QUERY_MAX_TOKENS)
    ranks = []
    for query, item in zip(queries, dev):
        scores = passage_vectors @ query
        ranks.append(int((scores > scores[row[item["chunk_id"]]]).sum()) + 1)
    ranks_array = np.array(ranks)
    return {"hit@1": float((ranks_array <= 1).mean()), "hit@5": float((ranks_array <= 5).mean()),
            "hit@10": float((ranks_array <= 10).mean()), "mrr": float((1 / ranks_array).mean()), "n": len(ranks)}


def epoch_batches(pairs: list[dict[str, Any]], rng: random.Random) -> list[list[dict[str, Any]]]:
    """Shuffled batches in which every passage appears at most once."""
    pool = pairs[:]
    rng.shuffle(pool)
    batches: list[list[dict[str, Any]]] = []
    open_batches: list[tuple[list[dict[str, Any]], set[str]]] = []
    for pair in pool:
        for batch, chunks in open_batches:
            if pair["chunk_id"] not in chunks:
                batch.append(pair)
                chunks.add(pair["chunk_id"])
                if len(batch) == BATCH_SIZE:
                    batches.append(batch)
                    open_batches.remove((batch, chunks))
                break
        else:
            open_batches.append(([pair], {pair["chunk_id"]}))
    batches += [batch for batch, _ in open_batches if len(batch) >= BATCH_SIZE // 2]
    rng.shuffle(batches)
    return batches


def training_pairs(rng: random.Random) -> list[dict[str, Any]]:
    pairs = read_jsonl(TRAIN_FILE)
    written = [p for p in pairs if p["kind"] == "written"]
    glossary = [p for p in pairs if p["kind"] == "glossary"]
    rng.shuffle(glossary)
    others = [p for p in pairs if p["kind"] not in ("written", "glossary")]
    return written * WRITTEN_REPEATS + glossary[:GLOSSARY_CAP] + others


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    torch.set_num_threads(16)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(BASE_MODEL).to(device)
    print(f"device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}", flush=True)
    model.embeddings.word_embeddings.weight.requires_grad = False
    # Recompute activations in the backward pass: ~16 GB -> ~3 GB of memory (the PC has 16 GB), ~30% more time.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pack = json.loads(PACK_FILE.read_text(encoding="utf-8"))
    dev = read_jsonl(DEV_FILE)
    log: list[dict[str, Any]] = []
    started = time.time()
    baseline = evaluate(model, tokenizer, pack, dev)
    log.append({"epoch": 0, **baseline})
    print(f"base model: {baseline}  ({time.time() - started:.0f} s)", flush=True)

    pairs = training_pairs(rng)
    steps_per_epoch = len(epoch_batches(pairs, random.Random(SEED)))
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE,
                                  weight_decay=0.01)
    warmup = max(1, int(total_steps * WARMUP_SHARE))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0.0, (total_steps - step) / (total_steps - warmup))))
    print(f"{len(pairs)} pairs per epoch, {steps_per_epoch} steps per epoch, {total_steps} steps", flush=True)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in epoch_batches(pairs, rng):
            queries = mean_pool(model, tokenizer, [f"query: {p['query']}" for p in batch], QUERY_MAX_TOKENS)
            passages = mean_pool(model, tokenizer, [f"passage: {p['positive']}" for p in batch], PASSAGE_MAX_TOKENS)
            loss = F.cross_entropy(queries @ passages.T * SCALE, torch.arange(len(batch), device=queries.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 10 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {np.mean(losses[-10:]):.3f} "
                      f"({time.time() - started:.0f} s)", flush=True)
        target = args.output_dir / f"epoch_{epoch}"
        model.save_pretrained(target)
        tokenizer.save_pretrained(target)
        metrics = evaluate(model, tokenizer, pack, dev)
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), **metrics})
        print(f"epoch {epoch}: {metrics}  ({time.time() - started:.0f} s)", flush=True)
        (args.output_dir / "training_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
