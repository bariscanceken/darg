"""Fixtures for the phone's tests: what the Python reference gives for the same inputs.

    python -m src.edge.fixtures        # mobile/test/fixtures/edge_fixtures.json (committed; small)

mobile/test/edge_test.dart runs the Dart code on these inputs and must get the same outputs:
- text: compose_turkish, fold, lexical_tokens;
- tokenizer: a small piece table cut from E5's vocabulary (every piece that occurs inside the test words, so the
  segmentation equals Hugging Face's, which tests/test_edge.py checks) and the expected ids;
- encoder: a tiny random model in the phone's file format (2 layers, width 8) and the vectors the numpy reference
  computes for some token sequences;
- rules: the flags and the province the offline answer reads from test questions (the real rules and gazetteer).
Needs the E5 tokenizer in the local Hugging Face cache and the offline pack (for the gazetteer).
"""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .encoder import MAGIC, SCORE_VERSION, VERSION, Encoder
from .offline_answer import PACK_DIR, SPEC, Places, Rules
from .text import compose_turkish, fold, lexical_tokens
from .tokenizer import SPACE, UnigramTokenizer

OUTPUT_FILE = Path("mobile/test/fixtures/edge_fixtures.json")
BASE_MODEL = "intfloat/multilingual-e5-small"

TEXTS = ["Sağlık OCAĞI nerede?", "İSTANBUL'da ışık", "şehir ğüzel", "İzmir i̇çin",
         "Kullanılır, kullanilir; 112!", "Çök-Kapan-Tutun", "â î û Â", ""]
TOKENIZER_TEXTS = [
    "query: Depremde asansöre binilir mi?", "query:  iki  boşluk  ", "query: …ﬁ İSTANBUL ışık ğüşiöç",
    "query: enkaz altindayim yardim edin 112!!", "query: DEPREM ÇANTASINDA NE OLMALI",
    "query: şimdi ne yapmaliyim", "query: gaz kokusu var 🙏", "query: Hatay'da toplanma alanı nerede",
    "query: napcam\tşimdi\nne", "query: x́ \x00 ​ son", "passage: Afetlerde İlk 72 Saat › Deprem\nÇök, kapan, tutun.",
    "query: " + "uzun " * 80,
]
RULE_QUESTIONS = [
    "Enkaz altındayım yardım edin", "enkaz altindayim", "Gaz kokusu alıyorum ne yapayım", "kolum kirildi",
    "acil toplanma alanı nedir", "Deprem çantasında neler olmalı?", "İstanbul depremi ne zaman olacak?",
    "Binam depremde yıkılır mı?", "evimiz saglam mi", "2023 depreminde kaç kişi öldü?", "Bana kek tarifi ver",
    "Deprem sırasında evdeysem ne yapmalıyım?", "depremden sonra nereye gitmeliyim", "Antakya'dayım toplanma alanı",
    "antakyadaayim hangi hastaneler acik", "samandagda fay var mi", "Bursa'da toplanma alanları nerede",
    "bodrum katta mıyım", "Bodrum'da tsunami riski", "Maraş'ta geçmişte hangi depremler oldu", "ağrım var",
    "Ağrı'da deprem riski", "Kahramanmaraşta çadır kent nerede", "Gölbaşı'nda deprem riski",
    # release v2 rules: spoken forms, damaged buildings, "what should I do", drills, other hazards
    "depremde napcam", "Nerde buluşalım, napmaliyim?", "hasarlı binaya girebilir miyim", "eve geri dönebilir miyim",
    "balkona çıkmalı mıyım", "tatbikat nasıl yapılır", "sel gelirse ne yapmalıyım", "evde yangın çıktı",
    "kimyasal sızıntı olursa", "sarsıntı durunca ne yapmalıyım",
    "Hatay'da deprem oldu mu hiç", "Antakya'da eve girmek tehlikeli mi", "Bursa'da daha önce büyük deprem oldu mu",
]


PAIR_CASES = [("deprem olursa", "Bina içi: Merdiven ve asansörleri kullanmayın.", 160),
              ("deprem sırasında evde ne yapmalıyım", "Çök kapan tutun hareketini yapın ve başınızı koruyun.", 12),
              ("ışık", "Yanık", 6)]


def tiny_model(seed: int = 7, score: bool = False) -> tuple[bytes, list[list[int]], list[Any]]:
    """A random model in the phone's file format and the numpy reference's vectors for three sequences; with score,
    a version 2 file (LayerNorm epsilon 1e-5, score head) and the reference's scores (the reranker's form)."""
    rng = np.random.default_rng(seed)
    vocab, hidden, layers, heads, intermediate, positions = 40, 8, 2, 2, 16, 16

    def matrix(rows: int, cols: int) -> bytes:
        values = rng.integers(-127, 128, size=(rows, cols)).astype(np.int8)
        scales = rng.uniform(0.002, 0.03, size=rows).astype("<f4")
        return values.tobytes() + scales.tobytes()

    def floats(count: int, low: float = -0.5, high: float = 0.5) -> bytes:
        return rng.uniform(low, high, size=count).astype("<f4").tobytes()

    parts = [MAGIC, struct.pack("<7I", SCORE_VERSION if score else VERSION, vocab, hidden, layers, heads,
                                intermediate, positions)]
    if score:
        parts.append(struct.pack("<fI", 1e-5, 1))
    parts += [matrix(vocab, hidden), floats(positions * hidden, -0.1, 0.1), floats(hidden, -0.1, 0.1),
             floats(hidden, 0.8, 1.2), floats(hidden, -0.1, 0.1)]
    for _ in range(layers):
        for _ in range(4):  # query, key, value, attention output
            parts += [matrix(hidden, hidden), floats(hidden, -0.1, 0.1)]
        parts += [floats(hidden, 0.8, 1.2), floats(hidden, -0.1, 0.1)]
        parts += [matrix(intermediate, hidden), floats(intermediate, -0.1, 0.1)]
        parts += [matrix(hidden, intermediate), floats(hidden, -0.1, 0.1)]
        parts += [floats(hidden, 0.8, 1.2), floats(hidden, -0.1, 0.1)]
    if score:
        parts += [matrix(hidden, hidden), floats(hidden, -0.1, 0.1), floats(hidden), floats(1)]
    data = b"".join(parts)
    sequences = [[0, 5, 17, 2], [0, 39, 1, 1, 8, 30, 2], [0, 2]]
    path = OUTPUT_FILE.with_suffix(".tmp")
    path.write_bytes(data)
    try:
        encoder = Encoder(path)
        if score:
            vectors: list[Any] = [round(encoder.score_ids(ids), 7) for ids in sequences]
        else:
            vectors = [[round(float(v), 7) for v in encoder.encode_ids(ids)] for ids in sequences]
    finally:
        path.unlink()
    return data, sequences, vectors


def small_tokenizer(texts: list[str] = TOKENIZER_TEXTS) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """E5 pieces that occur inside the test words (plus specials), the character map entries they need, cases.

    Raises AssertionError if the Python tokenizer differs from Hugging Face's on any of the texts."""
    from transformers import AutoTokenizer

    from .export_model import character_map

    hf = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    vocab = [(piece, float(score)) for piece, score in json.loads(hf.backend_tokenizer.to_str())["model"]["vocab"]]
    used_points = {ord(c) for text in texts for c in text}
    char_map, compositions = character_map(hf.backend_tokenizer.normalizer, used_points)
    full = UnigramTokenizer([p for p, _ in vocab], [s for _, s in vocab], min(s for _, s in vocab) - 10.0, char_map,
                            compositions)
    words = {word for text in texts for word in full.words(text)}
    needed = set(range(4))
    for word in words:
        for start in range(len(word)):
            for end in range(start + 1, min(len(word), start + full.max_piece_chars) + 1):
                piece = full.index.get(word[start:end])
                if piece is not None:
                    needed.add(piece)
    kept = sorted(needed)
    small = UnigramTokenizer([vocab[i][0] for i in kept], [vocab[i][1] for i in kept], full.unk_score,
                             {cp: v for cp, v in char_map.items() if cp in used_points},
                             {pair: v for pair, v in compositions.items() if pair[0] in used_points
                              and pair[1] in used_points})
    new_id = {old: new for new, old in enumerate(kept)}
    cases = []
    for text in texts:
        expected = [new_id.get(i, -1) for i in hf(text, truncation=True, max_length=64)["input_ids"]]
        got = small.encode(text, 64)
        if got != expected:
            raise AssertionError(f"python tokenizer differs from Hugging Face on {text!r}: {got} vs {expected}")
        cases.append({"text": text, "maxTokens": 64, "ids": got, "words": small.words(text)})
    return small.to_dict(), cases


def rule_cases() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pack = json.loads((PACK_DIR / "pack.json").read_text(encoding="utf-8"))
    rules = Rules.compile(SPEC["rules"])
    places = Places.from_pack(pack["gazetteer"], rules)
    cases = [{"question": q, "flags": rules.flags(q), "province": places.detect(q), "normalized": rules.normalize(q)}
             for q in RULE_QUESTIONS]
    return pack["gazetteer"], cases


def build() -> dict[str, Any]:
    model, sequences, vectors = tiny_model()
    reranker, _, scores = tiny_model(seed=11, score=True)
    tokenizer, tokenizer_cases = small_tokenizer()
    small = UnigramTokenizer.from_dict(tokenizer)
    pairs = [{"first": a, "second": b, "maxTokens": m, "ids": small.encode_pair(a, b, m)}
             for a, b, m in PAIR_CASES]
    gazetteer, rules = rule_cases()
    return {
        "text": [{"text": t, "composed": compose_turkish(t), "folded": fold(t), "lexical": lexical_tokens(t)}
                 for t in TEXTS],
        "tokenizer": tokenizer, "tokenizerCases": tokenizer_cases,
        "encoder": {"model": base64.b64encode(model).decode(), "sequences": sequences, "vectors": vectors},
        "reranker": {"model": base64.b64encode(reranker).decode(), "sequences": sequences, "scores": scores},
        "pairs": pairs,
        "spec": SPEC, "gazetteer": gazetteer, "rules": rules,
        "space": SPACE,
    }


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(build(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {OUTPUT_FILE} ({OUTPUT_FILE.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
