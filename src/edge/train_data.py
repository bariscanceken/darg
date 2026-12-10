"""Training and development pairs for fine-tuning the phone's E5 model on DARG's own documents.

    python -m src.edge.train_data --questions <written batches...>   # once: data/training/edge_questions_v1.jsonl
    python -m src.edge.train_data                                     # data/edge/train_v1/{train,dev}.jsonl

No language-model API is used. Two kinds of pairs:

1. Written questions (data/training/edge_questions_v1.jsonl): ~540 questions written by Claude while reading the
   pack's passages, in the way people ask (colloquial, without Turkish letters, typos), each tied to the passage that
   answers it. Questions that are close to a question of the independent test set (edge_test_v1.jsonl) are removed
   by a rule fixed before training: same F5 terms for half of the words (Jaccard >= 0.5) or base-model cosine >= 0.92.
   They are split into train and dev by section, so near-identical neighbours never sit on both sides. Questions close
   to a later independent set (edge_test_v2.jsonl) are removed by the same rule after the split.
2. Pairs taken from the documents themselves (train only, never from a dev section):
   - section heading -> its passage (header line removed, so the answer is not a copy of the query);
   - glossary term -> its entry ("deprem fırtınası nedir");
   - question sentences in the guides ("Depremler genellikle geceleri mi olur?") -> the rest of the passage;
   - one sentence of a passage -> the rest of it (inverse cloze task, a standard way to adapt a retriever to a corpus).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from .text import CONTROL_RE, lexical_tokens, nfc

PACK_FILE = Path("data/edge/pack_v1/pack.json")
QUESTIONS_FILE = Path("data/training/edge_questions_v1.jsonl")
TEST_FILE = Path("data/evaluation/edge_test_v1.jsonl")
# Independent sets written later: their close questions are removed after the train/dev split, so the split (and the
# dev set the earlier measurements used) stays the same.
LATER_TEST_FILES = (Path("data/evaluation/edge_test_v2.jsonl"),)
OUTPUT_DIR = Path("data/edge/train_v2")
DEV_SHARE = 0.2
SEED = 2026
JACCARD_LIMIT = 0.5
COSINE_LIMIT = 0.92
GENERIC_HEADINGS = re.compile(r"^(giriş|sunuş|önsöz|içindekiler|kaynaklar|kaynakça|teşekkür|sonsöz|hazırlayanlar|"
                              r"eğer|not|arka|tablo|şekil|ek|ekler|özet|abstract)\b", re.IGNORECASE)
GLOSSARY_ENTRY = re.compile(r"^([a-zçğıöşüâîû][\wçğıöşüâîû\s\-’']{2,60}?)\s*\(İng\.")


def load_pack(path: Path = PACK_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def body_of(passage: dict[str, Any]) -> str:
    return passage["text"].split("\n", 1)[1] if passage["header"] else passage["text"]


def jaccard(a: str, b: str) -> float:
    x, y = set(lexical_tokens(a)), set(lexical_tokens(b))
    return len(x & y) / len(x | y) if x and y else 0.0


def write_questions(batches: list[Path], pack: dict[str, Any]) -> None:
    """Turns the written batches ("<passage number>|<question>") into chunk-id keyed records."""
    rows = []
    for batch in batches:
        for line in batch.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            number, question = line.split("|", 1)
            passage = pack["passages"][int(number)]
            rows.append({"question": question.strip(), "chunk_id": passage["chunkId"],
                         "document": pack["documents"][passage["doc"]]["file"]})
    QUESTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    QUESTIONS_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} written questions -> {QUESTIONS_FILE}")


def close_to_test(questions: list[str], test_questions: list[str]) -> list[tuple[str, str, str]]:
    """(question, test question, reason) for every written question too close to a test question."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
    a = model.encode([f"query: {q}" for q in questions], normalize_embeddings=True, show_progress_bar=False)
    b = model.encode([f"query: {q}" for q in test_questions], normalize_embeddings=True, show_progress_bar=False)
    similarity = a @ b.T
    close = []
    for i, question in enumerate(questions):
        for j, test in enumerate(test_questions):
            if jaccard(question, test) >= JACCARD_LIMIT:
                close.append((question, test, f"jaccard {jaccard(question, test):.2f}"))
                break
            if similarity[i, j] >= COSINE_LIMIT:
                close.append((question, test, f"cosine {similarity[i, j]:.3f}"))
                break
    return close


def section_key(passage: dict[str, Any]) -> str:
    return f"{passage['doc']}|{passage['header']}"


def clean_heading(header: str) -> str | None:
    if "›" not in header:
        return None
    heading = header.split("›")[-1].strip()
    heading = re.sub(r"^[IVXLC]+\.\s*|^\d+(\.\d+)*\.?\s*", "", heading).strip(" :-")
    letters = re.sub(r"[^A-Za-zÇĞİÖŞÜçğıöşüâîû]", "", heading)
    if len(letters) < 6 or len(heading) > 80 or GENERIC_HEADINGS.match(heading) or "?" in heading and len(heading) < 8:
        return None
    return heading[:1] + heading[1:].lower() if heading.isupper() else heading


def document_pairs(pack: dict[str, Any], skip_sections: set[str], rng: random.Random) -> list[dict[str, Any]]:
    by_passage: dict[int, list[dict[str, Any]]] = {}
    for sentence in pack["sentences"]:
        by_passage.setdefault(sentence["passage"], []).append(sentence)
    pairs: list[dict[str, Any]] = []
    heading_uses: dict[str, int] = {}
    for number, passage in enumerate(pack["passages"]):
        if section_key(passage) in skip_sections:
            continue
        document = pack["documents"][passage["doc"]]
        body = body_of(passage)
        heading = clean_heading(passage["header"])
        if heading and heading_uses.get(heading, 0) < 3:
            heading_uses[heading] = heading_uses.get(heading, 0) + 1
            pairs.append({"query": heading, "positive": body, "chunk_id": passage["chunkId"], "kind": "heading"})
        # The guides' own questions are not shown as answers (text.UNANSWERED_QUESTION_RE) but stay training queries.
        sentences = [s for s in by_passage.get(number, []) if s["shown"] or (
            s["text"].rstrip().endswith("?") and not CONTROL_RE.search(s["text"]))]
        if document["type"] == "sozluk":
            for sentence in sentences:
                match = GLOSSARY_ENTRY.match(sentence["text"])
                if match:
                    term = match.group(1).strip()
                    form = rng.choice(["{} nedir", "{} ne demek", "{} nedir?"])
                    pairs.append({"query": form.format(term), "positive": passage["text"],
                                  "chunk_id": passage["chunkId"], "kind": "glossary"})
            continue
        for sentence in sentences:
            if sentence["text"].rstrip().endswith("?") and len(sentence["text"].split()) >= 3:
                rest = body.replace(sentence["text"], " ").strip()
                if len(rest) > 80:
                    pairs.append({"query": sentence["text"], "positive": f"{passage['header']}\n{rest}",
                                  "chunk_id": passage["chunkId"], "kind": "question"})
        long_sentences = [s for s in sentences if len(s["text"].split()) >= 6 and not s["text"].endswith("?")]
        if long_sentences:
            sentence = rng.choice(long_sentences)
            rest = body.replace(sentence["text"], " ").strip()
            if len(rest) > 120:
                pairs.append({"query": sentence["text"], "positive": f"{passage['header']}\n{rest}",
                              "chunk_id": passage["chunkId"], "kind": "ict"})
    return pairs


def build(pack: dict[str, Any]) -> None:
    rng = random.Random(SEED)
    written = [json.loads(line) for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_questions = [json.loads(line)["question"] for line in TEST_FILE.read_text(encoding="utf-8").splitlines()
                      if line.strip()]
    removed = close_to_test([row["question"] for row in written], test_questions)
    removed_set = {question for question, _, _ in removed}
    written = [row for row in written if row["question"] not in removed_set]
    by_chunk = {p["chunkId"]: (n, p) for n, p in enumerate(pack["passages"])}
    sections = sorted({section_key(by_chunk[row["chunk_id"]][1]) for row in written})
    rng.shuffle(sections)
    dev_sections = set(sections[:round(len(sections) * DEV_SHARE)])
    train, dev = [], []
    for row in written:
        passage = by_chunk[row["chunk_id"]][1]
        record = {"query": row["question"], "positive": passage["text"], "chunk_id": row["chunk_id"], "kind": "written"}
        (dev if section_key(passage) in dev_sections else train).append(record)
    pairs = document_pairs(pack, dev_sections, rng)
    later = [json.loads(line)["question"] for path in LATER_TEST_FILES if path.exists()
             for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    removed_later = {q for q, _, _ in close_to_test([r["query"] for r in train + dev], later)} if later else set()
    train = [r for r in train if r["query"] not in removed_later]
    dev = [r for r in dev if r["query"] not in removed_later]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train + pairs),
                                            encoding="utf-8")
    (OUTPUT_DIR / "dev.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev),
                                          encoding="utf-8")
    (OUTPUT_DIR / "removed_close_to_test.json").write_text(  # the later sets' questions are not written out
        json.dumps([{"question": q, "test": t, "reason": r} for q, t, r in removed]
                   + [{"question": q, "test": "edge_test_v2"} for q in sorted(removed_later)], ensure_ascii=False,
                   indent=1), encoding="utf-8")
    kinds: dict[str, int] = {}
    for pair in pairs:
        kinds[pair["kind"]] = kinds.get(pair["kind"], 0) + 1
    print(f"written: {len(train)} train / {len(dev)} dev ({len(dev_sections)} dev sections); "
          f"removed as close to the test set: {len(removed)} (v1) + {len(removed_later)} (later sets); "
          f"document pairs: {kinds}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fine-tuning pairs for the phone's E5 model.")
    parser.add_argument("--questions", nargs="*", type=Path, help="written batches to (re)write the questions file")
    args = parser.parse_args()
    pack = load_pack()
    if args.questions:
        write_questions(args.questions, pack)
        return
    build(pack)


if __name__ == "__main__":
    main()
