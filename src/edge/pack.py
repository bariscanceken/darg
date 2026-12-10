"""Offline pack: the AFAD passages, answer sentences and province cards the phone searches without internet.

    python -m src.edge.pack                      # data/edge/pack_v1/pack.json (texts, no vectors yet)

Which documents: the citizen guides (source type "vatandas_rehberi"), the two disaster-management glossaries (for
"X nedir" questions) and AFAD's short brochures on earthquakes and building safety. Province plans (IRAP) are left out:
they are 2/3 of the corpus, mostly institutional, and on the server they had to be routed away from behaviour questions
("what should I do"); what a citizen needs from them is in the province cards, which are included. The rescue-training
manual is left out too (written for professional teams).

Passages are the server's v5 chunks (section-aware, "document › section › subsection" header first). Answer sentences
are cut from the passages; overlapping chunks repeat a sentence, so each sentence is kept once. Sentences that look
like broken OCR (see text.sentence_quality) stay searchable in their passage but are never offered as an answer.
Vectors are added by src.edge.embed_pack with the model the phone will run.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any

from src.rag.situation import header_situation
from src.rag.source_routing import source_type

from .text import WORD_RE, fold, nfc, repair_coded_dashes, sentence_quality, split_sentences, turkish_lower

CHUNKS_FILE = Path("data/processed/chunks/afad_earthquake_chunks_v5.jsonl")
CARD_DIR = Path("data/province_cards")
ANSWER_CARDS_FILE = Path("data/edge_cards/cards_v1.json")
# The independent test the cards are measured on (edge_test_v2_KRITER.md); v1 is closed and never run again.
TEST_FILES = (Path("data/evaluation/edge_test_v2.jsonl"),)
GAZETTEER_FILE = Path("data/geo/turkiye_il_ilce.json")
OUTPUT_DIR = Path("data/edge/pack_v2")
PACK_VERSION = 2

# The hazard a section is about, from its headers (deepest first, the document title never decides): the guides
# put flood, fire, landslide... advice next to the earthquake advice ("Eğer sel suları evinizin etrafında hâlâ
# mevcut ise eve girmeyin" is not an answer about returning home after an earthquake). Specific hazards are checked
# before "deprem" ("Deprem Sonrası Çıkan Yangın Sırasında" is fire advice).
HAZARDS = (
    ("sel", re.compile(r"\bsel\b|\bsel(de|den|e|i|in|ler)\b|taşkın|su baskın")),
    ("yangın", re.compile(r"yangın")),
    ("heyelan", re.compile(r"heyelan|kaya düşme|toprak kayma")),
    ("çığ", re.compile(r"\bç[ıi][ğç]\b")),
    ("kbrn", re.compile(r"kimyasal|biyolojik|radyolojik|nükleer|kbrn|endüstriyel|tehlikeli madde")),
    ("salgın", re.compile(r"salgın|pandemi|bulaşıcı")),
    ("terör", re.compile(r"terör|bomba")),
    ("iklim", re.compile(r"kuraklık|fırtına|kasırga|hortum|yıldırım|aşırı sıcak|meteorolojik")),
    ("tsunami", re.compile(r"tsunami")),
    ("deprem", re.compile(r"deprem|sarsıntı|çök-kapan-tutun")),
)
# Sentence kinds (on folded text), used for "what should I do" questions:
# - "act": tells what to do; a clause ends in an imperative ("kapatın", "kullanmayın"), a necessity ("yapmalıyız",
#   "uzak durulmalıdır") or "gerekir";
# - "generic": a frame, not advice: it lists many places ("ister evde, okulda, dışarıda… olalım") or says knowing is
#   important;
# - "drill": about a drill ("İkinci tatbikat için … ARTÇI DEPREM! diye bağırın"), shown only when one is asked about.
ACT_WORD_RE = re.compile(r"(y?[iu]n|y?[iu]n[iu]z|m[ae]li(dir|yiz|siniz|yim|sin)?|gerek(ir|mektedir|lidir|iyor))$")
SETTING_RES = [re.compile(p) for p in (r"\bev(de|imizde|lerde|inizde)?\b", r"\bokul", r"\bdisari",
                                       r"\bis ?yer", r"alisveris merkez", r"saglik kurum", r"baska bir yer")]
GENERIC_SETTINGS = 3
FRAME_RE = re.compile(r"(bilmek|bilmemiz|bilinmesi|ogrenmek|ogrenmemiz)[a-z]* (cok )?onemli")
DRILL_RE = re.compile(r"tatbikat|\bprova")


def header_hazard(header: str) -> str | None:
    for part in reversed([turkish_lower(p) for p in header.split("›")][1:]):
        for name, pattern in HAZARDS:
            if pattern.search(part):
                return name
    return None


def sentence_kind(text: str) -> str | None:
    folded = fold(text)
    if DRILL_RE.search(folded):
        return "drill"
    if sum(bool(p.search(folded)) for p in SETTING_RES) >= GENERIC_SETTINGS or FRAME_RE.search(folded):
        return "generic"
    for clause in re.split(r"[.;:!?]", folded):
        words = re.findall(r"[a-z]+", clause)
        if words and ACT_WORD_RE.search(words[-1]):
            return "act"
    return None

GLOSSARIES = {"sozluk.pdf", "Afet-Yönetim-Terimleri-Sözlüğü.pdf"}
BROCHURES = {"deprem_takibi.pdf", "fayin_merkezi.pdf", "yonetmelik_brosur.pdf", "afad_red.pdf", "gozlem_aglari.pdf",
             "mudahale_kapasitesi.pdf", "deprem_haritasi.pdf", "udap.pdf", "yapisalriskler.pdf"}
KNOWN_WORD_MIN_COUNT = 2
# A place name the corpus writes in lowercase at least 5 times and in at least 30% of its uses is also an ordinary
# word ("güney", "orta", "bucak"); such names count as places only when capitalised. URLs and e-mail addresses
# ("istanbul.afad.gov.tr") are not running text and are skipped.
COMMON_NAME_MIN_COUNT = 5
COMMON_NAME_MIN_SHARE = 0.3
TOKEN_EDGE = ".,;:!?()[]\"“”'’"
KNOWN_STEM_MIN_WORDS = 3
MIN_QUALITY = 0.8
FRAGMENT_WORDS = 6
CARD_FIELDS = ("faults", "high_risk_districts", "historical_earthquakes", "assembly_areas", "temporary_shelters",
               "health_facilities", "other_hazards")


def in_pack(record: dict[str, Any]) -> bool:
    name = nfc(record["source_file"])
    return source_type(record) == "vatandas_rehberi" or name in {nfc(n) for n in GLOSSARIES | BROCHURES}


def read_chunks(path: Path = CHUNKS_FILE) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def known_words(chunks: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Words seen at least twice in the whole corpus, and five-letter stems shared by several of them."""
    counts = collections.Counter(word for chunk in chunks for word in WORD_RE.findall(turkish_lower(chunk["text"])))
    words = {word for word, count in counts.items() if count >= KNOWN_WORD_MIN_COUNT}
    stems = collections.Counter(word[:5] for word in words if len(word) >= 6)
    return words, {stem for stem, count in stems.items() if count >= KNOWN_STEM_MIN_WORDS}


def library_documents() -> dict[str, Any]:
    """file name -> library catalog entry (stable id, readable title), so a source opens in the app's viewer."""
    from src.api.library import catalog

    return {nfc(doc.file_name): doc for doc in catalog()}


def split_header(text: str) -> tuple[str, str]:
    header, _, body = text.partition("\n")
    return (header, body) if "›" in header or body else ("", text)


def build_cards(library: dict[str, Any]) -> list[dict[str, Any]]:
    cards = []
    for path in sorted(CARD_DIR.glob("*.json")):
        card = json.loads(path.read_text(encoding="utf-8"))
        document = library.get(nfc(card["source_file"]))
        fields = {}
        for name in CARD_FIELDS:
            items = [{"value": item["value"], "quote": item.get("quote", ""), "page": item.get("page")}
                     for item in card["fields"].get(name) or [] if item.get("value")]
            if items:
                fields[name] = items
        cards.append({"province": card["province"], "year": card.get("data_year") or None,
                      "document": document.id if document else None,
                      "documentTitle": document.title if document else card["source_file"], "fields": fields})
    return cards


def build_gazetteer(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Provinces, districts and aliases; "commonWords" are names that only count as places when capitalised.

    The gazetteer's own list (Bahçe, Pazar, Çay...) is extended with the names the corpus uses as ordinary words
    (see COMMON_NAME_MIN_SHARE)."""
    data = json.loads(GAZETTEER_FILE.read_text(encoding="utf-8"))
    names = [p["name"] for p in data["provinces"]] + [d["name"] for p in data["provinces"] for d in p["districts"]]
    by_lower = {turkish_lower(name): name for name in names}
    lowercase, every = collections.Counter(), collections.Counter()
    for chunk in chunks:
        for token in chunk["text"].split():
            word = token.strip(TOKEN_EDGE)
            if any(mark in word for mark in "./@-_:"):
                continue
            lowered = turkish_lower(word)
            if lowered in by_lower:
                every[lowered] += 1
                lowercase[lowered] += word == lowered
    common = set(data["common_word_names"]) | {
        by_lower[w] for w, n in lowercase.items()
        if n >= COMMON_NAME_MIN_COUNT and n / every[w] >= COMMON_NAME_MIN_SHARE}
    return {"provinces": [p["name"] for p in data["provinces"]],
            "districts": {p["name"]: [d["name"] for d in p["districts"]] for p in data["provinces"]},
            "aliases": data["aliases"], "commonWords": sorted(common)}


def build_pack(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    chunks = [{**chunk, "text": repair_coded_dashes(chunk["text"])} for chunk in chunks]
    library = library_documents()
    vocabulary, stems = known_words(chunks)
    documents: list[dict[str, Any]] = []
    document_index: dict[str, int] = {}
    passages: list[dict[str, Any]] = []
    sentences: list[dict[str, Any]] = []
    seen_bodies: set[str] = set()
    seen_sentences: set[str] = set()
    selected = sorted((c for c in chunks if in_pack(c)), key=lambda c: (c["relative_path"], c["chunk_index"]))
    for chunk in selected:
        header, body = split_header(chunk["text"])
        key = " ".join(body.split())
        if not key or key in seen_bodies:
            continue
        seen_bodies.add(key)
        name = nfc(chunk["source_file"])
        if name not in document_index:
            entry = library.get(name)
            document_index[name] = len(documents)
            documents.append({"id": entry.id if entry else None, "title": entry.title if entry else chunk["title"],
                              "file": name, "type": source_type(chunk)})
        situation = header_situation(header) if header else None
        passage_number = len(passages)
        passages.append({"doc": document_index[name], "header": header, "text": chunk["text"],
                         "pageStart": chunk["page_start"], "pageEnd": chunk["page_end"], "situation": situation,
                         "hazard": header_hazard(header) if header else None, "chunkId": chunk["chunk_id"]})
        for sentence in split_sentences(body):
            normalized = " ".join(turkish_lower(sentence).split())
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)
            # An intro whose list did not come with it ("…şöyle sıralanabilir:") says nothing on its own, nor does a
            # list item left over where overlapping chunks cut a list ("Yanan ocak ve fırınlar").
            fragment = sentence[-1] not in ".!?…)\"”’" and len(sentence.split()) < FRAGMENT_WORDS
            shown = (sentence_quality(sentence, vocabulary, stems) >= MIN_QUALITY and not sentence.endswith(":")
                     and not fragment)
            sentences.append({"passage": passage_number, "text": sentence, "shown": shown,
                              "kind": sentence_kind(sentence)})
    pack = {"version": PACK_VERSION, "documents": documents, "passages": passages, "sentences": sentences,
            "cards": build_cards(library), "gazetteer": build_gazetteer(chunks)}
    pack["answerCards"] = build_answer_cards(pack)
    return pack


def build_answer_cards(pack: dict[str, Any], path: Path = ANSWER_CARDS_FILE) -> list[dict[str, Any]]:
    """Ready answers for the situations the guides cover (data/edge_cards): AFAD sentences of the pack in a fixed
    order, found by their text, and the ways people ask for them. A way of asking that is close to a question of an
    independent test set is removed by the rule train_data uses for training questions, so no test question is
    answered by a card written for it."""
    if not path.exists():
        return []
    from .train_data import close_to_test

    cards = json.loads(path.read_text(encoding="utf-8"))
    index = {" ".join(turkish_lower(s["text"]).split()): i for i, s in enumerate(pack["sentences"]) if s["shown"]}
    missing = [(card["id"], text) for card in cards for text in card["sentences"]
               if " ".join(turkish_lower(text).split()) not in index]
    if missing:
        raise ValueError("card sentences not shown in the pack: " + "; ".join(f"{c}: {t[:60]}" for c, t in missing))
    tests = [json.loads(line)["question"] for path in TEST_FILES if path.exists()
             for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    asked = [question for card in cards for question in card["questions"]]
    removed = {question for question, _, _ in close_to_test(asked, tests)} if tests else set()
    result = []
    for card in cards:
        questions = [q for q in card["questions"] if q not in removed]
        if questions:
            result.append({"id": card["id"], "title": card["title"], "situation": card.get("situation"),
                           "hazard": card.get("hazard"),
                           "sentences": [index[" ".join(turkish_lower(t).split())] for t in card["sentences"]],
                           "questions": questions})
    print(f"answer cards: {len(result)} of {len(cards)}; ways of asking removed as close to a test question: "
          f"{len(removed)} of {len(asked)}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    pack = build_pack(read_chunks())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pack.json").write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    shown = sum(s["shown"] for s in pack["sentences"])
    print(f"{len(pack['documents'])} documents, {len(pack['passages'])} passages, {len(pack['sentences'])} sentences "
          f"({shown} shown), {len(pack['cards'])} province cards -> {args.output_dir / 'pack.json'}")


if __name__ == "__main__":
    main()
