"""Adoption check of the fine-tuned E5 on real questions (edge_test_v1_KRITER.md: "gerçek sorularda gerilemezse").

    python -m src.edge.compare_models pool --tuned models/e5_darg_v1/epoch_2    # blind sheet to label
    python -m src.edge.compare_models score                                     # after labelling

Real questions are the ones Claude did not write: the earlier retrieval development set
(data/evaluation/retrieval_questions.json, Q01-Q20) and the project owner's own questions to the API
(data/logs/qa_log.jsonl) that have a topic or emergency word (small talk and follow-ups such as "niye ya" are left
out by that rule, not by hand). For each question the top 5 pack passages of both models (dense search, the same
measure as the dev Hit@5 of src.edge.train_e5) are pooled and shuffled, so the labeller does not see which model found
which passage. Each pooled passage is labelled 1 (it answers the question) or 0 in real_pool_labels.json. Score:
questions with at least one relevant passage in a model's top 5; the tuned model is adopted only if it has no fewer
than the base model (and its dev Hit@5 is at least 3 points higher, see training_log.json).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .embed_pack import embed
from .offline_answer import SPEC, Rules

BASE_MODEL = "intfloat/multilingual-e5-small"
PACK_FILE = Path("data/edge/pack_v1/pack.json")
RETRIEVAL_QUESTIONS = Path("data/evaluation/retrieval_questions.json")
QA_LOG = Path("data/logs/qa_log.jsonl")
OUTPUT_DIR = Path("data/edge/eval")
POOL_FILE = OUTPUT_DIR / "real_pool.json"            # which model found what: not opened while labelling
SHEET_FILE = OUTPUT_DIR / "real_pool_sheet.md"       # what the labeller reads
LABELS_FILE = OUTPUT_DIR / "real_pool_labels.json"   # {question id: {passage number: 0 | 1}}
TOP = 5
SEED = 2026
SHOWN_CHARS = 900


def real_questions() -> list[dict[str, str]]:
    questions = [{"id": q["id"], "question": q["question"]}
                 for q in json.loads(RETRIEVAL_QUESTIONS.read_text(encoding="utf-8"))]
    rules = Rules.compile(SPEC["rules"])
    seen = {q["question"] for q in questions}
    if QA_LOG.exists():
        for line in QA_LOG.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            question = json.loads(line)["soru"].strip()
            flags = rules.flags(question)
            if question not in seen and (flags["topic_word"] or flags["emergency"]):
                seen.add(question)
                questions.append({"id": f"O{len(questions) - 19:02d}", "question": question})
    return questions


def top_passages(model: str, passages: list[str], questions: list[str]) -> list[list[int]]:
    passage_vectors = embed(model, passages)
    query_vectors = embed(model, [f"query: {q}" for q in questions])
    return [[int(i) for i in np.argsort(-(passage_vectors @ query), kind="stable")[:TOP]]
            for query in query_vectors]


def pool(tuned: str) -> None:
    pack = json.loads(PACK_FILE.read_text(encoding="utf-8"))
    passages = [f"passage: {p['text']}" for p in pack["passages"]]
    questions = real_questions()
    texts = [q["question"] for q in questions]
    base_top, tuned_top = top_passages(BASE_MODEL, passages, texts), top_passages(tuned, passages, texts)
    rng = random.Random(SEED)
    rows, sheet = [], ["# Gerçek sorular: havuzlanmış parçalar (hangi modelden geldiği gizli)", "",
                       "Her parça için: soruyu cevaplıyor mu (1) / cevaplamıyor mu (0).", ""]
    for question, base, mine in zip(questions, base_top, tuned_top):
        pooled = sorted(set(base) | set(mine))
        rng.shuffle(pooled)
        rows.append({**question, "base": base, "tuned": mine, "pool": pooled})
        sheet += [f"## {question['id']}. {question['question']}", ""]
        for passage in pooled:
            text = " ".join(pack["passages"][passage]["text"].split())
            sheet += [f"- **[{passage}]** {text[:SHOWN_CHARS]}{'…' if len(text) > SHOWN_CHARS else ''}", ""]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    POOL_FILE.write_text(json.dumps({"tuned": tuned, "questions": rows}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    SHEET_FILE.write_text("\n".join(sheet), encoding="utf-8")
    print(f"{len(rows)} questions, {sum(len(r['pool']) for r in rows)} pooled passages -> {SHEET_FILE}")


def score() -> dict[str, Any]:
    data = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    result: dict[str, Any] = {"tuned": data["tuned"], "questions": len(data["questions"]), "per_question": []}
    totals = {"base": 0, "tuned": 0}
    for row in data["questions"]:
        relevant = {int(p) for p, label in labels[row["id"]].items() if label}
        missing = set(row["pool"]) - {int(p) for p in labels[row["id"]]}
        if missing:
            raise ValueError(f"{row['id']}: passages {sorted(missing)} are not labelled")
        hits = {name: bool(relevant & set(row[name])) for name in totals}
        for name, hit in hits.items():
            totals[name] += hit
        result["per_question"].append({"id": row["id"], "question": row["question"], **hits,
                                       "relevant_in_pool": len(relevant)})
    result["hits@5"] = totals
    result["adopt_on_real_questions"] = totals["tuned"] >= totals["base"]
    (OUTPUT_DIR / "real_pool_score.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Base vs fine-tuned E5 on real (not Claude-written) questions.")
    parser.add_argument("command", choices=["pool", "score"])
    parser.add_argument("--tuned", help="fine-tuned checkpoint folder (pool)")
    args = parser.parse_args()
    if args.command == "pool":
        if not args.tuned:
            parser.error("pool needs --tuned")
        pool(args.tuned)
    else:
        result = score()
        print(f"hits@5 on {result['questions']} real questions: {result['hits@5']}; "
              f"no regression: {result['adopt_on_real_questions']}")


if __name__ == "__main__":
    main()
