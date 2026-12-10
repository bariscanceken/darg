"""Edge Test v2: the independent test of the improved offline assistant (data/evaluation/edge_test_v2_KRITER.md). RUNS ONCE.

    python -m src.edge.run_edge_test_v2

The 40 questions were written before the improvements; nothing was tuned on them. The new release
(data/edge/release_v2) and, for comparison, the release Edge Test v1 measured (data/edge/release_v1) answer every
question in the same run, each with the files and manifest rules the phone downloads. Free (no OpenAI). Writes:
- edge_test_v2_results.jsonl: one row per question with both answers;
- edge_test_v2_answers.txt: the blind sheet to grade (per question the answers as A and B in random order; one answer
  when both releases answered the same);
- edge_test_v2_key.json: which release A and B are; not opened before the grading is done.
Refuses to run if any of these exists.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from .offline_answer import OfflineAssistant, format_answer

TEST_FILE = Path("data/evaluation/edge_test_v2.jsonl")
RESULTS_FILE = Path("data/evaluation/edge_test_v2_results.jsonl")
ANSWERS_FILE = Path("data/evaluation/edge_test_v2_answers.txt")
KEY_FILE = Path("data/evaluation/edge_test_v2_key.json")
RELEASES = {"yeni": Path("data/edge/release_v2"), "eski": Path("data/edge/release_v1")}


def load(release: Path) -> tuple[OfflineAssistant, dict[str, Any]]:
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    return OfflineAssistant.load(release, release, manifest["spec"]), manifest


def record(answer: dict[str, Any], manifest: dict[str, Any], seconds: float) -> dict[str, Any]:
    return {"release": manifest["surum"], "model": manifest["model"], "kind": answer["kind"], "flags": answer["flags"],
            "province": answer["province"], "best_score": answer["best_score"], "best_cosine": answer["best_cosine"],
            "sentences": answer["sentences"], "sources": answer["sources"], "notes": answer["notes"],
            "card": answer.get("card"), "seconds": round(seconds, 3)}


def main() -> None:
    for path in (RESULTS_FILE, ANSWERS_FILE, KEY_FILE):
        if path.exists():
            sys.exit(f"{path} already exists: Edge Test v2 has been run and is closed; it is not run again.")
    assistants = {name: load(path) for name, path in RELEASES.items()}
    rows = [json.loads(line) for line in TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.SystemRandom()
    results, blocks, key = [], [], {}
    for row in rows:
        question = row["question"]
        answers, texts = {}, {}
        for name, (assistant, manifest) in assistants.items():
            started = time.perf_counter()
            answer = assistant.answer(question)
            answers[name] = record(answer, manifest, time.perf_counter() - started)
            texts[name] = format_answer(answer)
        results.append({**row, "answers": answers})
        order = list(RELEASES)
        rng.shuffle(order)
        key[row["id"]] = {"A": order[0], "B": order[1], "same": texts["yeni"] == texts["eski"]}
        if key[row["id"]]["same"]:
            body = f"(iki sürüm aynı cevabı verdi)\n{texts['yeni']}"
        else:
            body = f"### A\n{texts[order[0]]}\n### B\n{texts[order[1]]}"
        blocks.append(f"## {row['id']}. {question}\n{body}\n")
    with RESULTS_FILE.open("x", encoding="utf-8") as handle:  # "x": never overwrite a result
        handle.writelines(json.dumps(result, ensure_ascii=False) + "\n" for result in results)
    with ANSWERS_FILE.open("x", encoding="utf-8") as handle:
        handle.write("Edge Test v2 · kör puanlama sayfası (A/B sırası her soruda rastgele)\n\n" + "\n".join(blocks))
    with KEY_FILE.open("x", encoding="utf-8") as handle:
        json.dump(key, handle, ensure_ascii=False, indent=1)
    print(f"{len(results)} questions -> {RESULTS_FILE}, {ANSWERS_FILE}, {KEY_FILE} (key: open after grading)")


if __name__ == "__main__":
    main()
