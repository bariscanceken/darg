"""Unigram (SentencePiece) tokenizer of multilingual-E5, written out so the phone can run the very same steps.

Hugging Face's E5 tokenizer (XLM-RoBERTa's) does, in order:
1. a precompiled NFKC-like map, per grapheme: a letter followed by one combining mark may become one letter
   ("s" + cedilla -> "ş"), otherwise every character is mapped on its own ("…" -> "...", "ﬁ" -> "fi", newline -> space,
   zero-width space -> space, DEL removed); then two or more spaces become one;
2. splitting on whitespace (empty words dropped, so leading/trailing spaces vanish);
3. "▁" in front of every word, and a split before any "▁" inside a word;
4. per word, the segmentation with the highest total piece score (Viterbi); a character with no piece becomes <unk>,
   consecutive <unk>s fused into one;
5. <s> ... </s> around the pieces.
The exported tokenizer file (src.edge.export_model) holds the pruned pieces with their scores, the character map and
the compositions; mobile/lib/edge/tokenizer.dart implements this module step by step, and both are checked against
Hugging Face (tests/test_edge.py, mobile/test/edge_tokenizer_test.dart).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SPACE = "▁"
COMBINING_MARKS = range(0x300, 0x370)
# Rust's char::is_whitespace (Unicode White_Space), used by Hugging Face's WhitespaceSplit.
WHITESPACE = re.compile("[\t\n\x0b\x0c\r \x85\xa0  -     　]+")
MULTIPLE_SPACES = re.compile(" {2,}")


@dataclass
class UnigramTokenizer:
    pieces: list[str]
    scores: list[float]
    unk_score: float
    char_map: dict[int, str]                       # code point -> replacement ("" deletes)
    compositions: dict[tuple[int, int], str]       # (letter, combining mark) -> replacement
    unk_id: int = 3
    bos_id: int = 0
    eos_id: int = 2
    special_count: int = 4                         # <s> <pad> </s> <unk> are never matched in text
    index: dict[str, int] = field(init=False, repr=False)
    max_piece_chars: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.index = {piece: i for i, piece in enumerate(self.pieces) if i >= self.special_count}
        self.max_piece_chars = max(len(piece) for piece in self.index)

    @classmethod
    def from_dict(cls, data: dict) -> "UnigramTokenizer":
        return cls(data["pieces"], data["scores"], data["unkScore"],
                   {int(cp): value for cp, value in data["charMap"].items()},
                   {(base, mark): value for base, mark, value in data["compositions"]},
                   data["unkId"], data["bosId"], data["eosId"], data["specialCount"])

    @classmethod
    def load(cls, path: Path) -> "UnigramTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return {"version": 1, "pieces": self.pieces, "scores": self.scores, "unkScore": self.unk_score,
                "unkId": self.unk_id, "bosId": self.bos_id, "eosId": self.eos_id, "specialCount": self.special_count,
                "charMap": {str(cp): value for cp, value in sorted(self.char_map.items())},
                "compositions": [[base, mark, value] for (base, mark), value in sorted(self.compositions.items())]}

    def normalize(self, text: str) -> str:
        points = [ord(char) for char in text]
        out: list[str] = []
        i = 0
        while i < len(points):
            if i + 1 < len(points) and points[i + 1] in COMBINING_MARKS:
                composed = self.compositions.get((points[i], points[i + 1]))
                if composed is not None:
                    out.append(composed)
                    i += 2
                    continue
            out.append(self.char_map.get(points[i], chr(points[i])))
            i += 1
        return MULTIPLE_SPACES.sub(" ", "".join(out))

    def words(self, text: str) -> list[str]:
        words: list[str] = []
        for word in WHITESPACE.split(self.normalize(text)):
            if not word:
                continue
            if not word.startswith(SPACE):
                word = SPACE + word
            words += [part for part in re.split(f"(?={SPACE})", word) if part]
        return words

    def segment(self, word: str) -> list[int]:
        """Viterbi: best[i] = best score of word[:i]; a character without a piece costs unk_score.

        On equal scores the longer last piece wins, as in Hugging Face's lattice."""
        n = len(word)
        best = [0.0] + [float("-inf")] * n
        back: list[tuple[int, int]] = [(0, -1)] * (n + 1)  # (start, piece id)
        for end in range(1, n + 1):
            for start in range(max(0, end - self.max_piece_chars), end):
                if best[start] == float("-inf"):
                    continue
                piece = self.index.get(word[start:end])
                if piece is not None:
                    score = best[start] + self.scores[piece]
                elif end - start == 1:
                    score = best[start] + self.unk_score
                    piece = self.unk_id
                else:
                    continue
                if score > best[end]:
                    best[end], back[end] = score, (start, piece)
        ids: list[int] = []
        position = n
        while position > 0:
            start, piece = back[position]
            ids.append(piece)
            position = start
        ids.reverse()
        fused: list[int] = []
        for piece in ids:
            if not (piece == self.unk_id and fused and fused[-1] == self.unk_id):
                fused.append(piece)
        return fused

    def piece_ids(self, text: str) -> list[int]:
        return [piece for word in self.words(text) for piece in self.segment(word)]

    def encode(self, text: str, max_tokens: int = 128) -> list[int]:
        ids = self.piece_ids(text)
        return [self.bos_id, *ids[:max_tokens - 2], self.eos_id]

    def encode_pair(self, first: str, second: str, max_tokens: int = 160) -> list[int]:
        """<s> first </s></s> second </s> (the sentence-pair form of XLM-R models); too long: the longer side is cut
        from its end, one piece at a time."""
        a, b = self.piece_ids(first), self.piece_ids(second)
        while len(a) + len(b) + 4 > max_tokens:
            if len(a) > len(b):
                a.pop()
            else:
                b.pop()
        return [self.bos_id, *a, self.eos_id, self.eos_id, *b, self.eos_id]
