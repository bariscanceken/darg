"""Development measurements of the offline assistant (never on the independent set edge_test_v1).

    python -m src.edge.evaluate_edge tune       # choose the answer constants on dev -> data/edge/eval/tuning.json
    python -m src.edge.evaluate_edge gold       # answers scored against the dev key of answering sentences
    python -m src.edge.evaluate_edge answers    # dev answers to read -> data/edge/eval/dev_answers.txt
    python -m src.edge.evaluate_edge parity     # the release's answers for mobile/test/edge_test.dart
                                                # -> data/edge/eval/parity_answers.json

Development questions:
- written dev: questions written for passages of sections never used in training (data/edge/train_v1/dev.jsonl),
  each with its gold passage; measured automatically (is the shown sentence from the gold passage?);
- the dev key (data/training/edge_dev_gold_v1.json, 106 of them; data/training/edge_dev_behavior_v1.json, "what
  should I do" questions): for each question the pack sentences that answer it, marked by Claude; an answer counts as
  hitting when it shows one of them (or another guide's copy of one: 80% of the words shared). Other sentences can
  answer too, so sentences that models showed in answers missing the key were pooled and labelled blind (which model
  showed them was hidden): data/training/edge_dev_pool_labels_v1.json, {question: {sentence: 1 answers | 0}};
- the project's earlier development sets (74 questions + 13 control questions of the faithfulness evaluation) and the
  project owner's own questions to the API (data/logs/qa_log.jsonl): read, not scored automatically.
Everything runs the phone's pipeline (int8 model, pruned tokenizer, int8 vectors) through the Python reference.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from .offline_answer import MODEL_DIR, PACK_DIR, SPEC, OfflineAssistant, format_answer
from .text import lexical_tokens

DEV_FILE = Path("data/edge/train_v1/dev.jsonl")
GOLD_FILES = (Path("data/training/edge_dev_gold_v1.json"), Path("data/training/edge_dev_behavior_v1.json"))
POOL_LABELS = Path("data/training/edge_dev_pool_labels_v1.json")
EARLIER_DEV_FILE = Path("data/evaluation/faithfulness_v2_results_cli_v5_nogate_4o.jsonl")
QA_LOG = Path("data/logs/qa_log.jsonl")
OUTPUT_DIR = Path("data/edge/eval")
GRID = {
    "bm25Weight": [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
    "passageWeight": [0.0, 0.25, 0.5, 1.0, 1.5, 2.0],
    "passages": [3, 6, 10],
    "situationPenalty": [0.0, 0.03, 0.06],
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dev_questions() -> list[dict[str, Any]]:
    return [{"question": row["query"], "chunk_id": row["chunk_id"]} for row in read_jsonl(DEV_FILE)]


def earlier_questions() -> list[dict[str, Any]]:
    questions = [{"question": row["question"], "set": row["set"]} for row in read_jsonl(EARLIER_DEV_FILE)]
    if QA_LOG.exists():
        questions += [{"question": row["soru"], "set": "owner"} for row in read_jsonl(QA_LOG)]
    return questions


class Bench:
    """The assistant with cached question vectors, so many constant settings can be compared quickly."""

    def __init__(self, assistant: OfflineAssistant):
        self.assistant = assistant
        self.vectors: dict[str, np.ndarray] = {}
        self.row = {p["chunkId"]: n for n, p in enumerate(assistant.pack["passages"])}
        original = assistant.embed

        def cached(question: str) -> np.ndarray:
            if question not in self.vectors:
                self.vectors[question] = original(question)
            return self.vectors[question]

        assistant.embed = cached  # type: ignore[method-assign]
        self.pool_labels: dict[str, dict[str, int]] = (
            json.loads(POOL_LABELS.read_text(encoding="utf-8")) if POOL_LABELS.exists() else {})

    def configure(self, **values: Any) -> None:
        self.assistant.config = {**self.assistant.config, **values}

    def written_dev(self, questions: list[dict[str, Any]]) -> dict[str, float]:
        """Share of dev questions whose first AFAD sentence (or any shown one) comes from the gold passage."""
        first = anywhere = no_answer = passage_hit5 = 0
        a = self.assistant
        for item in questions:
            gold = self.row[item["chunk_id"]]
            vector = a.embed(item["question"])
            flags = a.rules.flags(item["question"])
            scores = a.rank_passages(item["question"], a.passage_vectors @ vector, flags["situation"], flags)
            top5 = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:5]
            passage_hit5 += gold in top5
            chosen, _ = a.select_sentences(vector, scores, flags)
            if not chosen:
                no_answer += 1
                continue
            passages = [a.pack["sentences"][i]["passage"] for i in a.order(chosen)]
            first += passages[0] == gold
            anywhere += gold in passages
        n = len(questions)
        return {"first_sentence_gold": first / n, "any_sentence_gold": anywhere / n, "no_answer": no_answer / n,
                "passage_hit@5": passage_hit5 / n, "n": n}

    def gold(self, rows: list[dict[str, Any]], details: list[dict[str, Any]] | None = None) -> dict[str, float]:
        """Answers against the dev key: shows an answering sentence (any / first), share of shown AFAD sentences
        that answer, no answer, cards used."""
        hit_any = hit_first = no_answer = shown_total = gold_shown = cards = 0
        for row in rows:
            answer = self.assistant.answer(row["query"])
            shown = [s["text"] for s in answer["sentences"] if "sentence" in s]
            pooled = self.pool_labels.get(row["query"], {})
            marks = [is_gold(text, row["gold"]) or pooled.get(text) == 1 for text in shown]
            cards += answer.get("card") is not None
            if details is not None:
                details.append({"query": row["query"], "card": answer.get("card"), "marks": marks})
            if not shown:
                no_answer += 1
                continue
            hit_any += any(marks)
            hit_first += marks[0]
            shown_total += len(marks)
            gold_shown += sum(marks)
        n = len(rows)
        return {"hit_any": round(hit_any / n, 4), "hit_first": round(hit_first / n, 4),
                "precision": round(gold_shown / max(shown_total, 1), 4), "no_answer": round(no_answer / n, 4),
                "cards": round(cards / n, 4), "n": n}


def is_gold(text: str, gold: list[str]) -> bool:
    if text in gold:
        return True
    words = set(lexical_tokens(text))
    for answer in gold:
        other = set(lexical_tokens(answer))
        union = len(words | other)
        if union and len(words & other) >= 0.8 * union:
            return True
    return False


def gold_rows() -> dict[str, list[dict[str, Any]]]:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in GOLD_FILES if path.exists()}


def tune(bench: Bench) -> dict[str, Any]:
    questions = dev_questions()
    results = []
    for values in itertools.product(*GRID.values()):
        setting = dict(zip(GRID, values))
        bench.configure(**setting, minScore=0.0)
        results.append({**setting, **bench.written_dev(questions)})
    results.sort(key=lambda r: (-r["first_sentence_gold"], -r["any_sentence_gold"], -r["passage_hit@5"]))
    return {"grid": GRID, "best": results[:15], "current": next(
        r for r in results if all(r[k] == SPEC["config"][k] for k in GRID))}


def score_distribution(bench: Bench, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per question: best sentence score and best passage cosine (to place minScore and offTopicCosine)."""
    a = bench.assistant
    rows = []
    for item in questions:
        vector = a.embed(item["question"])
        flags = a.rules.flags(item["question"])
        cosines = a.passage_vectors @ vector
        scores = a.rank_passages(item["question"], cosines, flags["situation"], flags)
        _, best = a.select_sentences(vector, scores, flags)
        rows.append({**item, "best_score": round(best, 4), "best_cosine": round(float(cosines.max()), 4),
                     "topic_word": flags["topic_word"]})
    return rows


def write_parity(release_dir: Path) -> None:
    """What the Python reference answers with the built release (its files and its manifest's rules), so the phone's
    test can check that it gives the same answers: question vector, flags, place, kind, sentences, notes."""
    manifest = json.loads((release_dir / "manifest.json").read_text(encoding="utf-8"))
    assistant = OfflineAssistant.load(release_dir, release_dir, manifest["spec"])
    answers = []
    for item in earlier_questions():
        question = item["question"]
        answer = assistant.answer(question)
        answers.append({"question": question, "vector": [round(float(v), 7) for v in assistant.embed(question)],
                        "kind": answer["kind"], "province": answer["province"], "flags": answer["flags"],
                        "texts": [s["text"] for s in answer["sentences"]], "notes": answer["notes"],
                        "best_score": answer["best_score"]})
    path = OUTPUT_DIR / "parity_answers.json"
    path.write_text(json.dumps({"release": manifest["surum"], "answers": answers}, ensure_ascii=False),
                    encoding="utf-8")
    print(f"{len(answers)} answers -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["tune", "answers", "parity", "gold"])
    parser.add_argument("--pack-dir", type=Path, default=PACK_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--release-dir", type=Path, default=Path("data/edge/release_v2"))
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.command == "parity":
        write_parity(args.release_dir)
        return
    assistant = OfflineAssistant.load(args.pack_dir, args.model_dir, copy.deepcopy(SPEC))
    bench = Bench(assistant)
    if args.command == "gold":
        for name, rows in gold_rows().items():
            print(name, bench.gold(rows))
        return
    if args.command == "tune":
        report = tune(bench)
        bench.configure(**SPEC["config"])
        report["distribution_dev"] = score_distribution(bench, dev_questions())
        report["distribution_earlier"] = score_distribution(bench, earlier_questions())
        (OUTPUT_DIR / "tuning.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        for row in report["best"][:10]:
            print(row)
        print("current:", report["current"])
    else:
        lines = []
        for item in earlier_questions():
            answer = assistant.answer(item["question"])
            lines.append(f"## [{item['set']}] {item['question']}\n{answer['kind']} · score {answer['best_score']} · "
                         f"cosine {answer['best_cosine']} · {answer['province']} · {answer['flags']}\n"
                         f"{format_answer(answer)}\n")
        (OUTPUT_DIR / "dev_answers.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"{len(lines)} answers -> {OUTPUT_DIR / 'dev_answers.txt'}")


if __name__ == "__main__":
    main()
