"""Sentence pairs for fine-tuning E5 with the reranker as the teacher (distillation; no reranker on the phone).

    python -m src.edge.teacher_pairs            # data/edge/train_v2/teacher.jsonl

The reranker (the server's cross-encoder) chooses the answering sentence far better than the phone's vector search,
but it is too slow on a mid-range phone (~8.5 s per question on a Snapdragon 680). So it teaches E5 instead: for
every written training question (data/edge/train_v2/train.jsonl; questions close to an independent test were removed
there) the candidates are the shown sentences of the best passages the offline search finds and of the question's
own passage; the reranker scores "section: sentence"; its best sentence becomes a positive and up to three sentences
the vector search ranks high but the reranker clearly rejects ("resembles the question, does not answer it") become
hard negatives. src.edge.train_e5 --teacher uses them next to the passage pairs. Free (local, GPU when present).

It also writes every question's whole candidate list with the reranker's scores (teacher_lists.jsonl), for
src.edge.train_e5 --lists: the model then learns the reranker's order of all the candidates (listwise distillation),
not only its best sentence. Questions without a passage of their own (EXTRA_QUESTIONS, written for this) are taught
the same way, from the search's candidates. Model v4 was taught the written questions and EXTRA_QUESTIONS (with model
v3's search). Tried and not adopted (dev, key + blind pooled labels, v4 120 of 144): --documents (the documents' own
headings, guide questions and glossary/ICT queries) with the second batch of extra questions
(data/training/edge_teacher_questions_v2.jsonl): 116-117 (v5).

The dev measurements stay honest: no candidate (positive, negative or list item) comes from a section of a dev
question (src.edge.train_data splits train and dev by section), and extra questions close to a dev question or to an
independent test are removed by train_data's rule (only counts are printed).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from .offline_answer import MODEL_DIR, PACK_DIR, SPEC, OfflineAssistant
from .text import lexical_tokens
from .train_data import LATER_TEST_FILES, close_to_test, section_key

TRAIN_FILE = Path("data/edge/train_v2/train.jsonl")
OUTPUT_FILE = Path("data/edge/train_v2/teacher.jsonl")
LIST_FILE = Path("data/edge/train_v2/teacher_lists.jsonl")
EXTRA_QUESTIONS = Path("data/training/edge_teacher_questions_v1.jsonl")  # {"question": ...} per line
DEV_FILES = (Path("data/edge/train_v1/dev.jsonl"), Path("data/edge/train_v2/dev.jsonl"))
GOLD_FILES = (Path("data/training/edge_dev_gold_v1.json"), Path("data/training/edge_dev_behavior_v1.json"))
TEACHER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
PASSAGES = 6           # best passages of the offline search whose sentences are candidates
NEGATIVES = 3
REJECT_GAP = 2.0       # a hard negative scores at least this much below the positive (reranker logits)
SAME_WORDS = 0.8       # ...and is not a copy of it (share of words, as the answer's redundancy rule)
LIST_SIZE = 48         # candidates kept per question for the listwise loss (the reranker's best first)
EXTRA_MIN_TEACHER = 0.0  # an extra or document query is taught only if the reranker finds a sentence it likes
                         # (logit >= 0): unlike the written questions, nothing says the pack answers it
DOCUMENT_SAMPLE = 300    # --documents: glossary and ICT queries taken (headings and guide questions: all)
DOCUMENT_SEED = 11


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dev_questions() -> list[dict[str, Any]]:
    rows = [row for path in DEV_FILES if path.exists() for row in read_jsonl(path)]
    rows += [row for path in GOLD_FILES if path.exists() for row in json.loads(path.read_text(encoding="utf-8"))]
    return rows


def dev_sections(pack: dict[str, Any]) -> set[str]:
    """Sections (document + header) of the dev questions' passages: never taught here."""
    by_chunk = {p["chunkId"]: p for p in pack["passages"]}
    return {section_key(by_chunk[row["chunk_id"]]) for row in dev_questions() if row.get("chunk_id") in by_chunk}


def extra_questions() -> list[str]:
    """The extra questions, without those close to a dev question or an independent test (counts only)."""
    if not EXTRA_QUESTIONS.exists():
        return []
    questions = [row["question"] for row in read_jsonl(EXTRA_QUESTIONS)]
    dev = [row["query"] for row in dev_questions()]
    tests = [json.loads(line)["question"] for path in LATER_TEST_FILES if path.exists()
             for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    near_dev = {q for q, _, _ in close_to_test(questions, dev)}
    near_test = {q for q, _, _ in close_to_test(questions, tests)} if tests else set()
    kept = [q for q in dict.fromkeys(questions) if q not in near_dev | near_test]
    print(f"extra questions: {len(questions)}, close to dev {len(near_dev)}, close to a test {len(near_test)}, "
          f"kept {len(kept)}")
    return kept


def section_text(assistant: OfflineAssistant, index: int) -> tuple[str, str]:
    """("section: sentence" for the teacher, "header\\nsentence" as the phone embeds a sentence)."""
    sentence = assistant.pack["sentences"][index]
    header = assistant.pack["passages"][sentence["passage"]]["header"]
    section = header.split("›")[-1].strip() if header else ""
    return (f"{section}: {sentence['text']}" if section else sentence["text"], f"{header}\n{sentence['text']}")


def same_words(a: str, b: str) -> bool:
    x, y = set(lexical_tokens(a)), set(lexical_tokens(b))
    return bool(x | y) and len(x & y) >= SAME_WORDS * len(x | y)


def build(limit: int | None = None, documents: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from sentence_transformers import CrossEncoder

    assistant = OfflineAssistant.load(PACK_DIR, MODEL_DIR, copy.deepcopy(SPEC))
    teacher = CrossEncoder(TEACHER)
    pack = assistant.pack
    by_chunk = {p["chunkId"]: n for n, p in enumerate(pack["passages"])}
    held_out = dev_sections(pack)
    rows = [json.loads(line) for line in TRAIN_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    written = [row for row in rows if row["kind"] == "written"]
    written += [{"query": question, "chunk_id": None, "kind": "extra"} for question in extra_questions()]
    if documents:  # the documents' own queries (train sections only): headings, guide questions, some glossary/ICT
        rng = random.Random(DOCUMENT_SEED)
        written += [row for row in rows if row["kind"] in ("heading", "question")]
        for kind in ("glossary", "ict"):
            sample = [row for row in rows if row["kind"] == kind]
            rng.shuffle(sample)
            written += sample[:DOCUMENT_SAMPLE]
    found = []  # the search's candidates of every question first, then one batched pass of the reranker
    for row in written[:limit]:
        question = assistant.rules.normalize(row["query"])
        flags = assistant.rules.flags(question)
        vector = assistant.embed(question)
        scores = assistant.rank_passages(question, assistant.passage_vectors @ vector, flags["situation"], flags)
        top = [p for p in sorted(range(len(scores)), key=lambda i: (-scores[i], i))
               if section_key(pack["passages"][p]) not in held_out][:PASSAGES]
        own = [by_chunk[row["chunk_id"]]] if row["chunk_id"] in by_chunk else []
        passages = [p for p in dict.fromkeys(top + own) if section_key(pack["passages"][p]) not in held_out]
        candidates = [i for p in passages for i in assistant.sentences_of.get(p, [])
                      if not (flags.get("drill") is False and assistant.kinds[i] == "drill")]
        if len(candidates) >= 2:
            found.append((row, vector, candidates, [section_text(assistant, i) for i in candidates]))
    all_judged = teacher.predict([(row["query"], t[0]) for row, _, _, texts in found for t in texts],
                                 batch_size=128, show_progress_bar=False)
    pairs, lists, start = [], [], 0
    for row, vector, candidates, texts in found:
        judged = [float(s) for s in all_judged[start:start + len(texts)]]
        start += len(texts)
        best = max(range(len(candidates)), key=lambda j: judged[j])
        if row.get("kind") != "written" and judged[best] < EXTRA_MIN_TEACHER:
            continue
        vector_order = sorted(range(len(candidates)),
                              key=lambda j: -float(assistant.sentence_vectors[candidates[j]] @ vector))
        positive = assistant.pack["sentences"][candidates[best]]["text"]
        negatives = [texts[j][1] for j in vector_order[:10]
                     if judged[j] <= judged[best] - REJECT_GAP
                     and not same_words(assistant.pack["sentences"][candidates[j]]["text"], positive)][:NEGATIVES]
        pairs.append({"query": row["query"], "positive": texts[best][1], "negatives": negatives,
                      "chunk_id": assistant.pack["passages"][assistant.pack["sentences"][candidates[best]]["passage"]]
                      ["chunkId"], "kind": "teacher", "teacher_score": round(judged[best], 3)})
        kept = sorted(range(len(candidates)), key=lambda j: -judged[j])[:LIST_SIZE]
        lists.append({"query": row["query"], "texts": [texts[j][1] for j in kept],
                      "scores": [round(judged[j], 3) for j in kept]})
    return pairs, lists


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--lists-output", type=Path, default=LIST_FILE)
    parser.add_argument("--documents", action="store_true", help="also the documents' own queries")
    args = parser.parse_args()
    pairs, lists = build(args.limit, args.documents)
    args.output.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    args.lists_output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in lists),
                                 encoding="utf-8")
    with_negatives = sum(1 for p in pairs if p["negatives"])
    print(f"{len(pairs)} teacher pairs ({with_negatives} with hard negatives) -> {args.output}; "
          f"{len(lists)} candidate lists -> {args.lists_output}")


if __name__ == "__main__":
    main()
