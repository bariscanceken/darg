"""Edge Test v1: the independent test of the offline assistant (data/evaluation/edge_test_v1_KRITER.md). RUNS ONCE.

    python -m src.edge.run_edge_test_v1

The 40 questions were written before the offline pipeline existed; nothing was tuned on them. The answers are made by
the Python reference with the built release (data/edge/release_v1: the files and the manifest's rules the phone
downloads), so what is measured is what the phone runs. Free (no OpenAI). Writes
data/evaluation/edge_test_v1_results.jsonl (one row per question) and edge_test_v1_answers.txt (to read and grade);
refuses to run if the results file exists. Grading (D/K/Y/T/B) follows the criteria file and is done afterwards.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from .offline_answer import OfflineAssistant, format_answer

TEST_FILE = Path("data/evaluation/edge_test_v1.jsonl")
RESULTS_FILE = Path("data/evaluation/edge_test_v1_results.jsonl")
ANSWERS_FILE = Path("data/evaluation/edge_test_v1_answers.txt")
RELEASE_DIR = Path("data/edge/release_v1")
QUESTION_KEYS = ("soru", "question")


def question_of(row: dict[str, Any]) -> str:
    for key in QUESTION_KEYS:
        if isinstance(row.get(key), str):
            return row[key]
    raise ValueError(f"no question field ({' / '.join(QUESTION_KEYS)}) in a test row")


def main() -> None:
    if RESULTS_FILE.exists() or ANSWERS_FILE.exists():
        sys.exit(f"{RESULTS_FILE} already exists: Edge Test v1 has been run and is closed; it is not run again.")
    manifest = json.loads((RELEASE_DIR / "manifest.json").read_text(encoding="utf-8"))
    assistant = OfflineAssistant.load(RELEASE_DIR, RELEASE_DIR, manifest["spec"])
    rows = [json.loads(line) for line in TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    results, blocks = [], []
    for number, row in enumerate(rows, 1):
        question = question_of(row)
        started = time.perf_counter()
        answer = assistant.answer(question)
        seconds = time.perf_counter() - started
        results.append({**row, "release": manifest["surum"], "model": manifest["model"], "kind": answer["kind"],
                        "flags": answer["flags"], "province": answer["province"],
                        "best_score": answer["best_score"], "best_cosine": answer["best_cosine"],
                        "sentences": answer["sentences"], "sources": answer["sources"], "notes": answer["notes"],
                        "seconds": round(seconds, 3)})
        label = row.get("id", number)
        blocks.append(f"## {label}. {question}\n{answer['kind']} · {answer['province']} · {answer['flags']}\n"
                      f"{format_answer(answer)}\n")
    with RESULTS_FILE.open("x", encoding="utf-8") as handle:  # "x": never overwrite a result
        handle.writelines(json.dumps(result, ensure_ascii=False) + "\n" for result in results)
    with ANSWERS_FILE.open("x", encoding="utf-8") as handle:
        handle.write(f"Edge Test v1 · release {manifest['surum']} · {manifest['model']}\n\n" + "\n".join(blocks))
    kinds: dict[str, int] = {}
    for result in results:
        kinds[result["kind"]] = kinds.get(result["kind"], 0) + 1
    print(f"{len(results)} questions -> {RESULTS_FILE}, {ANSWERS_FILE}; {kinds}")


if __name__ == "__main__":
    main()
