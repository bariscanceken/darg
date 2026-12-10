"""Export the phone's E5 model: pruned vocabulary, int8 weights and the tokenizer file.

    python -m src.edge.export_model --model models/e5_darg_v1/epoch_2       # the fine-tuned model, if adopted
    python -m src.edge.export_model --model intfloat/multilingual-e5-small  # the base model

Writes data/edge/model_v4/ (or --output-dir): e5.bin (model, format in src.edge.encoder), tokenizer.json (src.edge.tokenizer),
parity.json (texts with the exact token ids and vectors the phone must produce) and export_report.json.

The float32 model is 470 MB; 384 MB of it is the word table of a 250,000-piece, 100-language vocabulary. The phone
keeps only the pieces DARG's texts can produce: every word of the v5 corpus, the written questions, the query
vocabulary and the gazetteer, each also lowercased, capitalised, without Turkish letters ("yapmaliyim") and with a
question mark, plus every single-character piece of the Latin alphabets and punctuation. For these words the pruned
tokenizer gives exactly Hugging Face's pieces (the best segmentation over all pieces is also the best over any subset
that contains it); other words fall back to other pieces. Rows are only removed, never changed (the word table was
frozen in fine-tuning). Weights are stored as int8 with one float32 scale per row; the phone expands them to float32
when loading. Position embeddings are cut to 128 positions: the phone embeds only questions.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import struct
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .encoder import MAGIC, VERSION, Encoder
from .text import fold, nfc, turkish_lower
from .tokenizer import COMBINING_MARKS, UnigramTokenizer

BASE_MODEL = "intfloat/multilingual-e5-small"
CHUNKS_FILE = Path("data/processed/chunks/afad_earthquake_chunks_v5.jsonl")
QUERY_VOCAB_FILE = Path("data/query_normalization/query_vocab_v1.json")
GAZETTEER_FILE = Path("data/geo/turkiye_il_ilce.json")
QUESTIONS_FILE = Path("data/training/edge_questions_v1.jsonl")
DEV_FILE = Path("data/edge/train_v2/dev.jsonl")
TRAIN_FILE = Path("data/edge/train_v2/train.jsonl")
OUTPUT_DIR = Path("data/edge/model_v4")
MAX_POSITIONS = 128
QUERY_MAX_TOKENS = 128
SEED = 2026
# Single characters always kept (with and without "▁"): Latin-1, Latin Extended-A, general punctuation, currency.
KEPT_CHARACTER_RANGES = [(0x20, 0x17F), (0x2000, 0x206F), (0x20A0, 0x20CF)]
WORD_RE = re.compile(r"\S+")
LETTERS_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)
KEEP_CASE_FOLD = str.maketrans("çğıöşüâîûÇĞİÖŞÜÂÎÛ", "cgiosuaiuCGIOSUAIU")
PUNCTUATION_SUFFIXES = ("", "?", ".", ",")
PARITY_EXTRA_TEXTS = [
    "query: Depremde asansöre binilir mi?", "query:  iki  boşluk  ", "query: …ﬁ İSTANBUL ışık ğüşiöç",
    "query: enkaz altindayim yardim edin 112!!", "query: DEPREM ÇANTASINDA NE OLMALI", "query: şimdi ne yapmaliyim",
    "query: gaz kokusu var 🙏", "query: Hatay'da toplanma alanı nerede", "query: napcam", "query: x́ \x00 ​",
]


def capitalise(word: str, turkish: bool) -> str:
    if not word:
        return word
    first = {"i": "İ", "ı": "I"}.get(word[0], word[0].upper()) if turkish else word[0].upper()
    return first + word[1:]


def word_forms(word: str) -> set[str]:
    lower = turkish_lower(word)
    folded = fold(word)
    return {form for form in (word, lower, folded, word.translate(KEEP_CASE_FOLD), capitalise(lower, True),
                              capitalise(folded, False)) if form}


def vocabulary_words() -> set[str]:
    """Every word DARG's texts and likely questions contain, with the variants people type.

    Words as written (with their punctuation) get the case and Turkish-letter variants; bare letter runs also get
    them with a question mark, full stop or comma attached, the way questions end."""
    written: set[str] = set()
    letters: set[str] = set()

    def add(text: str) -> None:
        text = nfc(text)
        written.update(WORD_RE.findall(text))
        letters.update(LETTERS_RE.findall(text))

    with CHUNKS_FILE.open(encoding="utf-8") as handle:
        for line in handle:
            add(json.loads(line)["text"])
    for path in (QUESTIONS_FILE, DEV_FILE, TRAIN_FILE):
        for record in read_jsonl(path):
            add(record.get("question") or record.get("query") or "")
    letters.update(json.loads(QUERY_VOCAB_FILE.read_text(encoding="utf-8"))["words"])
    gazetteer = json.loads(GAZETTEER_FILE.read_text(encoding="utf-8"))
    for province in gazetteer["provinces"]:
        for name in [province["name"]] + [district["name"] for district in province["districts"]]:
            add(name)
    add("query: passage:")
    forms: set[str] = set()
    for word in written:
        if len(word) <= 40:
            forms.update(word_forms(word))
    for word in letters:
        if len(word) <= 40:
            forms.update(form + suffix for form in word_forms(word) for suffix in PUNCTUATION_SUFFIXES)
    return forms


def character_map(normalizer: Any, codes: Iterable[int] | None = None
                  ) -> tuple[dict[int, str], dict[tuple[int, int], str]]:
    """The Hugging Face normalizer, run on every code point and on every letter + combining mark pair.

    With `codes`, only on those code points and pairs of them (tests: the characters of a few texts, in a second
    instead of half a minute)."""
    wanted = None if codes is None else set(codes)
    char_map: dict[int, str] = {}
    for code in range(0x110000) if wanted is None else sorted(wanted):
        if 0xD800 <= code <= 0xDFFF:
            continue
        char = chr(code)
        result = normalizer.normalize_str(char)
        if result != char:
            char_map[code] = result
    compositions: dict[tuple[int, int], str] = {}
    bases = [c for start, end in [(0x20, 0x52F), (0x1E00, 0x1EFF)] for c in range(start, end + 1)
             if wanted is None or c in wanted]
    for base in bases:
        for mark in COMBINING_MARKS:
            if wanted is not None and mark not in wanted:
                continue
            pair = chr(base) + chr(mark)
            result = normalizer.normalize_str(pair)
            separate = re.sub(" {2,}", " ", char_map.get(base, chr(base)) + char_map.get(mark, chr(mark)))
            if result != separate:
                compositions[(base, mark)] = result
    return char_map, compositions


def kept_piece_ids(hf_tokenizer: Any, vocab: list[tuple[str, float]], words: set[str]) -> list[int]:
    kept = {0, 1, 2, 3}
    batch = sorted(words)
    for start in range(0, len(batch), 20000):
        encoded = hf_tokenizer(batch[start:start + 20000], add_special_tokens=False)["input_ids"]
        for ids in encoded:
            kept.update(ids)
    for piece_id, (piece, _) in enumerate(vocab):
        text = piece[1:] if piece.startswith("▁") else piece
        if len(text) == 1 and any(low <= ord(text) <= high for low, high in KEPT_CHARACTER_RANGES):
            kept.add(piece_id)
        if piece == "▁":
            kept.add(piece_id)
    return sorted(kept)


def quantize_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 per row: value ~= int8 x scale."""
    scales = np.abs(matrix).max(axis=1) / 127.0
    scales[scales == 0] = 1.0
    quantized = np.clip(np.rint(matrix / scales[:, None]), -127, 127).astype(np.int8)
    return quantized, scales.astype(np.float32)


def write_model(state: dict[str, Any], config: Any, kept: list[int], path: Path) -> None:
    def floats(array: Any) -> bytes:
        return np.ascontiguousarray(array, dtype="<f4").tobytes()

    def matrix(array: Any) -> bytes:
        quantized, scales = quantize_rows(np.asarray(array, dtype=np.float32))
        return quantized.tobytes() + floats(scales)

    hidden, layers = config.hidden_size, config.num_hidden_layers
    parts = [MAGIC, struct.pack("<7I", VERSION, len(kept), hidden, layers, config.num_attention_heads,
                                config.intermediate_size, MAX_POSITIONS)]
    get = lambda name: state[name].numpy()  # noqa: E731
    parts.append(matrix(get("embeddings.word_embeddings.weight")[kept]))
    parts.append(floats(get("embeddings.position_embeddings.weight")[:MAX_POSITIONS]))
    parts.append(floats(get("embeddings.token_type_embeddings.weight")[0]))
    parts += [floats(get("embeddings.LayerNorm.weight")), floats(get("embeddings.LayerNorm.bias"))]
    for n in range(layers):
        prefix = f"encoder.layer.{n}."
        for name in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            parts += [matrix(get(prefix + name + ".weight")), floats(get(prefix + name + ".bias"))]
        parts += [floats(get(prefix + "attention.output.LayerNorm.weight")),
                  floats(get(prefix + "attention.output.LayerNorm.bias"))]
        for name in ("intermediate.dense", "output.dense"):
            parts += [matrix(get(prefix + name + ".weight")), floats(get(prefix + name + ".bias"))]
        parts += [floats(get(prefix + "output.LayerNorm.weight")), floats(get(prefix + "output.LayerNorm.bias"))]
    path.write_bytes(b"".join(parts))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_texts(rng: random.Random) -> list[str]:
    """Texts for the parity checks: dev questions, training questions, corpus sentences, typed variants."""
    texts = [f"query: {row['query']}" for row in read_jsonl(DEV_FILE)]
    written = [row["question"] for row in read_jsonl(QUESTIONS_FILE)]
    texts += [f"query: {question}" for question in rng.sample(written, 150)]
    texts += [f"query: {fold(row['query'])}" for row in read_jsonl(DEV_FILE)]
    sentences = []
    with CHUNKS_FILE.open(encoding="utf-8") as handle:
        for line in handle:
            if rng.random() < 0.01:
                sentences.append("passage: " + json.loads(line)["text"][:400])
    texts += sentences[:250]
    return texts + PARITY_EXTRA_TEXTS


def main() -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    parser = argparse.ArgumentParser(description="Export the phone's E5 model (pruned, int8).")
    parser.add_argument("--model", default=BASE_MODEL, help="Hugging Face name or a fine-tuned checkpoint folder")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    started = time.time()
    rng = random.Random(SEED)
    hf_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(args.model).eval()
    tokenizer_json = json.loads(hf_tokenizer.backend_tokenizer.to_str())
    vocab = [(piece, float(score)) for piece, score in tokenizer_json["model"]["vocab"]]
    unk_score = min(score for _, score in vocab) - 10.0

    char_map, compositions = character_map(hf_tokenizer.backend_tokenizer.normalizer)
    print(f"character map: {len(char_map)} code points, {len(compositions)} compositions "
          f"({time.time() - started:.0f} s)", flush=True)
    words = vocabulary_words()
    kept = kept_piece_ids(hf_tokenizer, vocab, words)
    new_id = {old: new for new, old in enumerate(kept)}
    print(f"{len(words)} word forms -> {len(kept)} of {len(vocab)} pieces kept ({time.time() - started:.0f} s)",
          flush=True)
    tokenizer = UnigramTokenizer([vocab[i][0] for i in kept], [vocab[i][1] for i in kept], unk_score, char_map,
                                 compositions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False),
                                                     encoding="utf-8")
    state = {name: tensor.detach().float() for name, tensor in model.state_dict().items()}
    write_model(state, model.config, kept, args.output_dir / "e5.bin")
    encoder = Encoder(args.output_dir / "e5.bin")

    # Checks: pruned tokenizer vs Hugging Face, int8 numpy encoder vs float32 torch.
    texts = check_texts(rng)
    token_mismatches = []
    for text in texts:
        expected = hf_tokenizer(text, truncation=True, max_length=QUERY_MAX_TOKENS)["input_ids"]
        got = tokenizer.encode(text, QUERY_MAX_TOKENS)
        if [new_id.get(i, -1) for i in expected] != got:
            token_mismatches.append(text)
    cosines = []
    with torch.no_grad():
        for text in texts:
            batch = hf_tokenizer([text], truncation=True, max_length=QUERY_MAX_TOKENS, return_tensors="pt")
            output = model(**batch).last_hidden_state[0].mean(0)
            reference = torch.nn.functional.normalize(output, dim=-1).numpy()
            cosines.append(float(reference @ encoder.encode_ids(tokenizer.encode(text, QUERY_MAX_TOKENS))))
    cosines_array = np.array(cosines)
    size = (args.output_dir / "e5.bin").stat().st_size
    report = {
        "model": args.model, "kept_pieces": len(kept), "full_pieces": len(vocab), "word_forms": len(words),
        "char_map": len(char_map), "compositions": len(compositions), "model_bytes": size,
        "tokenizer_bytes": (args.output_dir / "tokenizer.json").stat().st_size,
        "checked_texts": len(texts), "token_mismatches": len(token_mismatches),
        "token_mismatch_examples": token_mismatches[:10],
        "cosine_int8_vs_float32": {"min": float(cosines_array.min()), "mean": float(cosines_array.mean()),
                                   "p01": float(np.percentile(cosines_array, 1))},
        "seconds": round(time.time() - started),
    }
    (args.output_dir / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    parity = []
    for text in rng.sample(texts[:-len(PARITY_EXTRA_TEXTS)], 30) + PARITY_EXTRA_TEXTS:
        ids = tokenizer.encode(text, QUERY_MAX_TOKENS)
        parity.append({"text": text, "ids": ids, "vector": [round(float(v), 7) for v in encoder.encode_ids(ids)]})
    (args.output_dir / "parity.json").write_text(json.dumps(parity, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
