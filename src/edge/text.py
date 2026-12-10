"""Text helpers shared by the pack builder and the reference answer algorithm.

Everything here that runs on a question (turkish_lower, lexical_tokens) is mirrored in mobile/lib/edge/text.dart;
tests/test_edge.py writes fixtures the Dart tests compare against, so both sides tokenize the same way.
"""

from __future__ import annotations

import re
import unicodedata

LEXICAL_TOKEN_RE = re.compile(r"[a-zçğıöşüâîû0-9]+")
STEM_LENGTH = 5  # BM25-F5: the server's light Turkish stemmer (first five letters)
FOLD_TABLE = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# Turkish letters typed as letter + combining mark (some keyboards, copied text); the phone has no NFC, so questions
# are composed with this table on both sides. "i" + dot above (lowercased "İ" in other locales) becomes "i".
COMPOSE = {("c", "̧"): "ç", ("C", "̧"): "Ç", ("s", "̧"): "ş", ("S", "̧"): "Ş",
           ("g", "̆"): "ğ", ("G", "̆"): "Ğ", ("o", "̈"): "ö", ("O", "̈"): "Ö",
           ("u", "̈"): "ü", ("U", "̈"): "Ü", ("I", "̇"): "İ", ("i", "̇"): "i",
           ("a", "̂"): "â", ("i", "̂"): "î", ("u", "̂"): "û", ("A", "̂"): "Â",
           ("I", "̂"): "Î", ("U", "̂"): "Û"}
COMPOSE_RE = re.compile("[cCsSgGoOuUIiaA][̧̆̈̇̂]")


def compose_turkish(text: str) -> str:
    """Questions only (mirrored in Dart): decomposed Turkish letters -> the usual single letters."""
    return COMPOSE_RE.sub(lambda m: COMPOSE.get((m.group()[0], m.group()[1]), m.group()), text)


def turkish_lower(text: str) -> str:
    """Lowercase with Turkish dotted/dotless i rules (same as src.rag.query_normalization.turkish_lower)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def fold(text: str) -> str:
    """Lowercased text without Turkish letters: "Sağlık" -> "saglik" (people often type without them)."""
    return turkish_lower(text).translate(FOLD_TABLE)


def lexical_tokens(text: str) -> list[str]:
    """BM25 terms: folded words cut to five letters, so "kullanılır" and "kullanilir" meet."""
    return [word[:STEM_LENGTH] for word in LEXICAL_TOKEN_RE.findall(fold(text))]


# ---------------------------------------------------------------- sentences (pack building only)

BULLET_RE = re.compile(r"\s*[•●▪■◦❖➢►]\s*")
# A sentence ends at . ! ? … (optionally closed by a quote or bracket) followed by space and a capital letter,
# digit or opening quote; not after an abbreviation, an initial or a list number ("2. Gaz vanasını…").
SENTENCE_END_RE = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+(?=[A-ZÇĞİÖŞÜ0-9\"“'(])")
ABBREVIATIONS = frozenset({"vb", "vs", "dr", "prof", "doç", "yrd", "no", "örn", "bkz", "bk", "md", "s", "st", "tc",
                           "mad", "sy", "ss", "c", "ltd", "şti", "a.ş", "t.c", "vd", "yy", "mö", "ms"})
MIN_SENTENCE_CHARS = 20
MIN_SENTENCE_WORDS = 4


# Line-break hyphenation of the PDFs ("bak- terinin"); a capital after the hyphen is a real one ("Kuzey- Kuzeydoğu").
HYPHENATION_RE = re.compile(r"(?<=[a-zçğıöşüâîû])[-­]\s+(?=[a-zçğıöşüâîû])")
# Glossary entries run on without a capital: "... kısa süreli barınma seçeneğidir. acil barınma alanı (İng. shelter".
GLOSSARY_ENTRY_RE = re.compile(r"(?<=[.;:)])\s+(?=[a-zçğıöşüâîû][^\n().]{0,60}\(İng\.)")


LIST_UNIT_MAX_CHARS = 600


def cut_sentences(line: str) -> list[str]:
    """One line cut at sentence ends (not after an abbreviation, an initial or a list number)."""
    line = re.sub(r"\s+", " ", line).strip()
    if not line:
        return []
    sentences = []
    start = 0
    for match in SENTENCE_END_RE.finditer(line):
        before = line[start:match.start()].rstrip("\"'”’)]")
        last_word = re.findall(r"[\wçğıöşüÇĞİÖŞÜ.]+$", before)
        word = turkish_lower(last_word[0].rstrip(".")) if last_word else ""
        if word in ABBREVIATIONS or len(word) == 1 or (word.isdigit() and len(word) <= 2):
            continue
        sentences.append(line[start:match.start()].strip())
        start = match.end()
    sentences.append(line[start:].strip())
    return [s for s in sentences if s]


def join_items(items: list[str]) -> str:
    """List items after their intro: sentences as they are ("Balkona çıkmayın. Merdiven…"), words with "; "."""
    if all(item[-1] in ".!?…" for item in items):
        return " ".join(items)
    return "; ".join(item.rstrip(".;,") for item in items)


def list_pieces(line: str) -> list[tuple[bool, str]]:
    """A line as (is_list_unit, text) pieces. A bulleted list whose intro ends with ":" becomes one unit with its items
    ("…şunları kesinlikle yapmayın: Oradan oraya koşmayın. Balkona çıkmayın. …"); the guides' short items ("Balkona
    çıkmayın.", "Pencereler") are too short to be sentences, so without this the intro was shown alone or the list
    lost. An item's first sentence belongs to the list; what follows it is ordinary text (or the next list's intro)."""
    parts = [re.sub(r"\s+", " ", part).strip() for part in BULLET_RE.split(line)]
    if len(parts) == 1:
        return [(False, line)]
    pieces: list[tuple[bool, str]] = []

    def emit(head: str, items: list[str]) -> None:
        sentences = cut_sentences(head)
        if items and sentences and sentences[-1].endswith(":"):
            intro = sentences.pop()
            unit = f"{intro} {join_items(items)}"
            pieces.extend((False, s) for s in sentences)
            if len(unit) <= LIST_UNIT_MAX_CHARS:
                pieces.append((True, unit))
                return
            sentences = [intro]
        pieces.extend((False, s) for s in sentences)
        pieces.extend((False, item) for item in items)

    head, items = parts[0], []
    for part in parts[1:]:
        if not part:
            continue
        sentences = cut_sentences(part)
        items.append(sentences[0])
        if len(sentences) > 1:  # the list ends here; the rest is the next head
            emit(head, items)
            head, items = " ".join(sentences[1:]), []
    emit(head, items)
    return pieces


def split_sentences(body: str) -> list[str]:
    """Sentences of a chunk body; lines (table rows, list items), bullets and glossary entries end a sentence, and a
    bulleted list after an intro ending with ":" is kept together with it (list_pieces)."""
    sentences: list[str] = []
    body = GLOSSARY_ENTRY_RE.sub("\n", HYPHENATION_RE.sub("", body))
    for line in body.split("\n"):
        for is_unit, text in list_pieces(line):
            sentences += [text] if is_unit else cut_sentences(text)
    return [s for s in sentences if len(s) >= MIN_SENTENCE_CHARS and len(s.split()) >= MIN_SENTENCE_WORDS]


WORD_RE = re.compile(r"[a-zçğıöşüâîû]+")
ENGLISH_WORDS = frozenset({"the", "of", "and", "for", "in", "to", "with", "on", "by", "from", "is", "are"})
MAX_SHOWN_CHARS = 700
UNANSWERED_QUESTION_RE = re.compile(r"\?(?!\s*:)")  # a question mark not followed by its answer's ":"
# The 72-hour guides' font codes the en dash as U+0003 ("her 10\x0320 yılda" = "10–20", "doğu\x03batı"); between two
# letters or digits it is put back. Other control characters come from broken fonts ("haz\x18rl\x18\x03\x18" =
# "hazırlığı"): a sentence that still has one is never shown.
CODED_DASH_RE = re.compile(r"(?<=[^\W_])\x03(?=[^\W_])")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def repair_coded_dashes(text: str) -> str:
    return CODED_DASH_RE.sub("–", text)


def sentence_quality(sentence: str, known_words: set[str], known_stems: set[str]) -> float:
    """Share of a sentence's words that are ordinary corpus words (0..1); 0 for fragments and foreign text.

    OCR of multi-column brochures yields runs of cut words ("rlı bina sahiplerine a güçlendirme k den") and spaced
    letters ("T . C . İ Z M İ R"); chunk edges can start mid-word ("lanmış olan sabotaj…"); reference lists are in
    English. A question without its answer (a FAQ heading "…ağır hasar göreceğini gösterir mi?", a quiz item
    "Soru: …davranmalıyız? a. … b. …") tells the reader nothing either; a table row "…tahmin edilebilir mi?: answer"
    does. Such sentences stay searchable inside their passage but are never shown as an answer sentence. A word
    counts as known if it occurs twice in the corpus or, for long inflected words, if its first five letters start
    several corpus words ("sabitlemeli" -> "sabit…").
    """
    words = WORD_RE.findall(turkish_lower(sentence))
    if (len(words) < MIN_SENTENCE_WORDS or len(sentence) > MAX_SHOWN_CHARS or UNANSWERED_QUESTION_RE.search(sentence)
            or CONTROL_RE.search(sentence)):
        return 0.0
    if sum(word in ENGLISH_WORDS for word in words) >= 2 or "http" in sentence:
        return 0.0
    first = sentence.lstrip("\"'“(")[:1]
    if first.islower() and words[0] not in known_words:
        return 0.0
    good = sum(1 for word in words if len(word) > 1 and (word in known_words or
                                                         (len(word) >= 6 and word[:5] in known_stems)))
    return good / len(words)
