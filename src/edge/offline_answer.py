"""The phone's offline answer (no internet, no language model), reference implementation.

    python -m src.edge.offline_answer "Depremde asansöre binilir mi?"

When the DARG server cannot be reached, the app answers from the offline pack on the phone. Nothing is generated:
the answer is made of verbatim AFAD sentences, chosen by the phone's own E5 model (meaning) and BM25 (words), plus a
few fixed DARG lines that never depend on a search:

1. Rules on the question (also when typed without Turkish letters: "enkaz altindayim"):
   - emergency (injury, rubble, fire, gas smell...) -> "call 112" is the first line;
   - asks when an earthquake will happen -> "it cannot be known in advance";
   - asks whether one's own building is safe -> "only an on-site expert inspection can tell";
   - asks for current information (2023 figures, open hospitals, addresses, applications) -> a note that the offline
     pack has none; what the pack has is still given;
   - not about earthquakes/disasters (no topic word, not an emergency and far from every passage) -> the server's
     polite refusal;
   - the situation asked about (during the shaking / after / under rubble / preparation).
2. Place: provinces and districts of the gazetteer ("Antakya'dayım" -> Hatay). For the provinces with a card (Adana,
   Hatay, Kahramanmaraş) the card's verified plan lines for the asked topic are shown, with the plan's year; for
   other provinces a note says their plan is not in the offline pack.
3. Search: passages ranked by E5 cosine + normalised BM25; a passage whose situation conflicts with the question's
   is pushed down.
4. Sentences of the best passages are scored by their own E5 cosine (embedded with their section header, "Deprem
   sırasında › Evdeyseniz") plus their passage's score; the best few within a margin that are not near-duplicates are
   shown, in document order within each passage. Below a minimum score nothing is shown ("not found").

The rules (regular expressions), fixed texts and constants are data (SPEC); src.edge.release writes them into the
pack's manifest, and the phone (mobile/lib/edge/offline_answer.dart) runs the same steps on the same data.
Constants marked "dev" are chosen on development questions only (src/edge/evaluate_edge.py).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .embed_pack import MAGIC as VECTORS_MAGIC
from .encoder import Encoder
from .text import compose_turkish, fold, lexical_tokens
from .tokenizer import UnigramTokenizer

PACK_DIR = Path("data/edge/pack_v1")
MODEL_DIR = Path("data/edge/model_v1")
QUERY_MAX_TOKENS = 128

TEXTS = {
    "call112": "Acil bir durumdaysanız önce hemen 112 Acil Çağrı Merkezi'ni arayın.",
    "prediction": ("Depremin ne zaman olacağı bugünkü bilimsel bilgiyle önceden bilinemez; tarih veren tahminlere "
                   "itibar etmeyin. Yapılabilecek en iyi şey her an hazırlıklı olmaktır."),
    "building": ("Belirli bir binanın depreme dayanıklı olup olmadığını DARG söyleyemez; bunu ancak yetkili kurumların "
                 "ve uzmanların yerinde yapacağı inceleme gösterir."),
    "offTopic": ("DARG deprem ve afetlerle ilgili soruları cevaplıyor; bu soru bu kapsamın dışında görünüyor. "
                 "Depremle ilgili bir sorunuz varsa yardımcı olabilirim."),
    "noAnswer": ("Çevrimdışı paketteki AFAD belgelerinde bu sorunun cevabını bulamadım. İnternet bağlantısı olduğunda "
                 "tekrar sorabilirsiniz."),
    "current": ("Güncel bilgiler (sayılar, açık hastaneler, adresler, başvurular) çevrimdışı pakette yok; internet "
                "bağlantısı olduğunda tekrar sorabilirsiniz."),
    "noCard": "{province} ilinin afet planı çevrimdışı pakette yok; il bilgisi için internet bağlantısı gerekir.",
    "cardYear": ("Bu satırlar {title} ({year}) belgesinden; plan 2023 depremlerinden önce hazırlandığı için güncel "
                 "olmayabilir."),
    "cardNoYear": ("Bu satırlar {title} belgesinden; il planları 2023 depremlerinden önce hazırlandığı için güncel "
                   "olmayabilir."),
}

# Patterns run on fold(question): lowercase with Turkish letters folded (ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u). They
# use only syntax Python and Dart read the same way (alternation, groups, classes, ?, *, (?!...), \b on ASCII).
RUBBLE, DURING, AFTER, PREPARE = "enkaz altında", "deprem sırasında", "deprem sonrasında", "hazırlık"
RULES = {
    # Word starts (\b) where a short word hides inside others: "dayanıklı" holds "yanık", "uyandım" holds "yandı";
    # Kırıkhan and Kırıkkale are places, "deprem bilinci" is awareness.
    "emergency": (r"yarali|yaralan|kanama|kaniyor|kan kayb|enkaz|gocuk alt|sikistim|sikisti|mahsur|yangin|duman|alev|"
                  r"gaz kok|gaz kacag|bayil|bilinc[a-z]* (kapal|kayb|yok|git|yerinde degil)|nefes alam|nefes almiyor|"
                  r"kalp kriz|kalbi dur|kemik|kirildi|kirilmis|kirik(?!kale|han| cam)|\byani[kg]|\byandi|"
                  r"elektrik carp|bogul|zehirlen|imdat|yardim edin|kurtarin|"
                  r"acil(?! toplanma| durum (cantas|plan|kit)| cikis)"),
    # Not "tahmini hasar" (estimated damage) nor "deprem tarihi" (earthquake history).
    "prediction": (r"ne zaman (olacak|olur|gelecek|vuracak|bekleniyor|yasanacak)|"
                   r"(deprem|zelzele)[a-z]* (olacak|gelecek) mi|deprem[a-z]* (onceden )?tahmin|tahmin e[dt]|"
                   r"kehanet|onceden bilin|beklenen (buyuk )?deprem|siradaki (buyuk )?deprem|"
                   r"bir sonraki (buyuk )?deprem"),
    "ownBuilding": (r"binam|binamiz|evim|evimiz|apartmanim|apartmanimiz|"
                    r"(oturdugum|yasadigim|kaldigim) (bina|ev|apartman)"),
    # "evimde güvenli yer neresi" asks for the safe spot, not whether the building is safe.
    "buildingSafety": (r"yikil|saglam|dayanikli|dayanir|guvenli(?! (bir )?(yer|alan|nokta|kose))|guvende|coker|"
                       r"cokme|hasar al"),
    "currentInfo": (r"\b20(2[3-9])\b|6 subat|guncel|son dakika|son deprem|hangi hastane|hastaneler|acik mi|adres|"
                    r"numara|nerede kal|basvur|kac kisi|olu sayisi|can kaybi|bilanco"),
    "inScope": (r"deprem|zelzele|afet|enkaz|artci|sarsinti|sallan|tsunami|toplanma alan|barinma|\bfay|afad|tahliye|"
                r"yikil|hasar|cok kapan|cok-kapan|112|binam|binanin|bina guven|depreme dayan|yarali|kanama|kirik|bayil|"
                r"ilk ?yardim|kurtarma|hastane|acil|saglik ocagi|ambulans|gaz kok|gaz kacag|dogalgaz|yangin|canta|"
                r"cadir|konteyner|barinak"),
    "situations": [  # first match wins
        [RUBBLE, r"enkaz|gocuk alt|sikistim|sikisti|mahsur|altinda kald"],
        [AFTER, r"sonra(?!ki)|bitti|durdu(?!r)|gecti|deprem oldu|artci|olduktan|hasarli bina|yarali|yaralan"],
        [DURING, r"sirasinda|aninda|esnasinda|sallan|olurken|oluyor|olursa|olunca|depremde|sarsilirken|"
                 r"basladiginda|baslarsa|baslayinca|hissed"],
        [PREPARE, r"once|hazirlik|hazirlan|canta|afet plan|sabitle|onlem|tedbir"],
    ],
    "conflicts": {DURING: [AFTER, RUBBLE], AFTER: [DURING], RUBBLE: [DURING, PREPARE], PREPARE: []},
    "cardTopics": [  # pattern -> card fields shown for a card province
        [r"toplanma|nereye git|nereye kac|cadir|barin|konakla", ["assembly_areas", "temporary_shelters"]],
        [r"\bfay|risk|tehlike", ["faults", "high_risk_districts", "other_hazards"]],
        [r"gecmis|tarihi|tarihte|hangi depremler|onceki deprem|daha once|eskiden|buyuk depremler",
         ["historical_earthquakes"]],
        [r"hastane|saglik", ["health_facilities"]],
    ],
    # Place words on the composed (not folded) question; endings on the folded word ("antakya|dayim").
    "placeWord": r"[A-Za-zÇĞİÖŞÜÂÎÛçğıöşüâîû]+(['’][A-Za-zÇĞİÖŞÜÂÎÛçğıöşüâîû]+)?",
    # A glued ending: exactly one of these, or anything starting like a locative/dative ("antakyadaayim", a typo).
    "caseEnding": (r"^(([dt][ae]n|[dt][ae]ki|n?[iu]n|y?[ae]|y?[iu]|l[iu]|l[iu]y[iu]m|l[iu]s[iu]n|[dt][ae]y[iu]m|"
                   r"[dt][ae]y[iu]z|[dt][ae]s[iu]n)$|[dt][ae]|y[ae])"),
    "gluedNameMin": 5,
    "maxEndingChars": 7,
    "cardLinesPerField": 3,
}
CONFIG = {
    "passages": 3,              # dev: passages whose sentences compete
    "bm25Weight": 0.4,          # dev: passage score = cosine + weight x BM25 / best BM25 of the question
    "passageWeight": 1.5,       # dev: sentence score = sentence cosine + weight x passage score
    "situationPenalty": 0.03,   # dev: subtracted from passages whose situation conflicts with the question's
    "maxSentences": 4,
    "maxChars": 650,
    "margin": 0.10,             # dev: shown sentences score within this of the best one
    "redundancy": 0.93,         # a sentence this similar (cosine) to a shown one is skipped
    "redundancyWords": 0.8,     # dev: ...and one sharing this share of its words (another guide's copy)
    "minScore": 0.85,           # dev: best sentence score below this -> "not found"
    "offTopicCosine": 0.32,     # dev: no topic word and best passage cosine below this -> off topic
    "bm25K1": 1.5,
    "bm25B": 0.75,
}
SPEC = {"texts": TEXTS, "rules": RULES, "config": CONFIG}


@dataclass
class Rules:
    """SPEC["rules"] compiled."""
    emergency: re.Pattern
    prediction: re.Pattern
    own_building: re.Pattern
    building_safety: re.Pattern
    current_info: re.Pattern
    in_scope: re.Pattern
    situations: list[tuple[str, re.Pattern]]
    conflicts: dict[str, set[str]]
    card_topics: list[tuple[re.Pattern, list[str]]]
    place_word: re.Pattern
    case_ending: re.Pattern
    glued_name_min: int
    max_ending_chars: int
    card_lines_per_field: int

    @classmethod
    def compile(cls, rules: dict[str, Any]) -> "Rules":
        return cls(re.compile(rules["emergency"]), re.compile(rules["prediction"]), re.compile(rules["ownBuilding"]),
                   re.compile(rules["buildingSafety"]), re.compile(rules["currentInfo"]), re.compile(rules["inScope"]),
                   [(name, re.compile(pattern)) for name, pattern in rules["situations"]],
                   {name: set(others) for name, others in rules["conflicts"].items()},
                   [(re.compile(pattern), fields) for pattern, fields in rules["cardTopics"]],
                   re.compile(rules["placeWord"]), re.compile(rules["caseEnding"]), rules["gluedNameMin"],
                   rules["maxEndingChars"], rules["cardLinesPerField"])

    def flags(self, question: str) -> dict[str, Any]:
        text = fold(compose_turkish(question))
        fields: list[str] = []
        for pattern, names in self.card_topics:
            if pattern.search(text):
                fields += [name for name in names if name not in fields]
        return {
            "emergency": bool(self.emergency.search(text)),
            "prediction": bool(self.prediction.search(text)),
            "own_building": bool(self.own_building.search(text) and self.building_safety.search(text)),
            "current_info": bool(self.current_info.search(text)),
            "topic_word": bool(self.in_scope.search(text)),
            "situation": next((name for name, pattern in self.situations if pattern.search(text)), None),
            "card_fields": fields,
        }


@dataclass
class Places:
    """Gazetteer lookups on folded names: provinces and aliases, districts (district -> its provinces)."""
    provinces: dict[str, str]
    districts: dict[str, list[str]]
    common_words: set[str]
    rules: Rules

    @classmethod
    def from_pack(cls, gazetteer: dict[str, Any], rules: Rules) -> "Places":
        provinces = {fold(name): name for name in gazetteer["provinces"]}
        provinces.update({fold(alias): province for alias, province in gazetteer["aliases"].items()})
        districts: dict[str, list[str]] = {}
        for province, names in gazetteer["districts"].items():
            for name in names:
                if name != "Merkez":
                    districts.setdefault(fold(name), []).append(province)
        return cls(provinces, districts, {fold(word) for word in gazetteer["commonWords"]}, rules)

    def lookup(self, word: str) -> tuple[str, list[str]] | None:
        """("province" | "district", provinces) for one word of the question, or None.

        "Hatay'da": the part before the apostrophe; "antakyadayim": the longest name followed by a known ending
        (names of 5+ letters only). A name that is also an ordinary word counts only when capitalised."""
        parts = re.split(r"['’]", word, maxsplit=1)
        stem = fold(parts[0])
        candidates = [stem]
        minimum = self.rules.glued_name_min
        if len(parts) == 1 and len(stem) > minimum:
            candidates += [stem[:cut] for cut in range(len(stem) - 1, minimum - 1, -1)
                           if len(stem) - cut <= self.rules.max_ending_chars
                           and self.rules.case_ending.match(stem[cut:])]
        capitalised = parts[0][:1] != parts[0][:1].lower()
        for candidate in candidates:
            if candidate in self.common_words and not capitalised:
                continue
            if candidate in self.provinces:
                return "province", [self.provinces[candidate]]
            if candidate in self.districts:
                return "district", self.districts[candidate]
        return None

    def detect(self, question: str) -> str | None:
        """The province asked about: a district's province (named with it, or its only one), else a named province."""
        provinces: list[str] = []
        district_owners: list[list[str]] = []
        for match in self.rules.place_word.finditer(compose_turkish(question)):
            found = self.lookup(match.group())
            if found is None:
                continue
            kind, owners = found
            if kind == "province":
                if owners[0] not in provinces:
                    provinces.append(owners[0])
            else:
                district_owners.append(owners)
        for owners in district_owners:
            shared = [p for p in provinces if p in owners]
            if shared:
                return shared[0]
            if len(owners) == 1:
                return owners[0]
        return provinces[0] if provinces else None


class BM25:
    """Okapi BM25 over passages with Lucene's idf (always positive); each query term counts once."""

    def __init__(self, documents: list[list[str]], k1: float, b: float):
        self.k1 = k1
        self.count = len(documents)
        average = sum(len(tokens) for tokens in documents) / len(documents)
        self.norms = [k1 * (1 - b + b * len(tokens) / average) for tokens in documents]
        self.postings: dict[str, list[tuple[int, int]]] = {}  # term -> [(passage, term frequency)]
        for index, tokens in enumerate(documents):
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, tf in counts.items():
                self.postings.setdefault(token, []).append((index, tf))

    def scores(self, query: list[str]) -> np.ndarray:
        result = np.zeros(self.count, dtype=np.float64)
        for term in dict.fromkeys(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (self.count - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, tf in postings:
                result[index] += idf * tf * (self.k1 + 1) / (tf + self.norms[index])
        return result


def read_vectors64(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The pack's vectors as float64 (int8 x scale), the way the phone computes them."""
    import struct

    data = Path(path).read_bytes()
    if data[:4] != VECTORS_MAGIC:
        raise ValueError(f"{path} is not a DARG vector file")
    _, dimension, passage_count, sentence_count = struct.unpack_from("<4I", data, 4)
    offset = 20
    matrices = []
    for count in (passage_count, sentence_count):
        quantized = np.frombuffer(data, dtype=np.int8, count=count * dimension, offset=offset)
        offset += count * dimension
        scales = np.frombuffer(data, dtype="<f4", count=count, offset=offset).astype(np.float64)
        offset += 4 * count
        matrices.append(quantized.reshape(count, dimension).astype(np.float64) * scales[:, None])
    return matrices[0], matrices[1]


@dataclass
class OfflineAssistant:
    pack: dict[str, Any]
    passage_vectors: np.ndarray   # float64
    sentence_vectors: np.ndarray  # float64
    encoder: Encoder
    tokenizer: UnigramTokenizer
    spec: dict[str, Any] = field(default_factory=lambda: SPEC)

    def __post_init__(self) -> None:
        self.texts = self.spec["texts"]
        self.config = self.spec["config"]
        self.rules = Rules.compile(self.spec["rules"])
        self.bm25 = BM25([lexical_tokens(p["text"]) for p in self.pack["passages"]], self.config["bm25K1"],
                         self.config["bm25B"])
        self.places = Places.from_pack(self.pack["gazetteer"], self.rules)
        self.cards = {card["province"]: card for card in self.pack["cards"]}
        self.sentences_of: dict[int, list[int]] = {}
        for index, sentence in enumerate(self.pack["sentences"]):
            if sentence["shown"]:
                self.sentences_of.setdefault(sentence["passage"], []).append(index)
        self.conflict_masks = {
            situation: np.array([p["situation"] in others for p in self.pack["passages"]])
            for situation, others in self.rules.conflicts.items()}

    @classmethod
    def load(cls, pack_dir: Path = PACK_DIR, model_dir: Path = MODEL_DIR, spec: dict[str, Any] | None = None
             ) -> "OfflineAssistant":
        pack = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
        passages, sentences = read_vectors64(pack_dir / "vectors.bin")
        return cls(pack, passages, sentences, Encoder(model_dir / "e5.bin"),
                   UnigramTokenizer.load(model_dir / "tokenizer.json"), spec or SPEC)

    def embed(self, question: str) -> np.ndarray:
        vector = self.encoder.encode_ids(self.tokenizer.encode(f"query: {question}", QUERY_MAX_TOKENS))
        return vector.astype(np.float64)

    def rank_passages(self, question: str, cosines: np.ndarray, situation: str | None) -> np.ndarray:
        """Passage scores: cosine + weight x BM25 / best BM25 - situation conflict penalty."""
        scores = cosines.copy()
        bm25 = self.bm25.scores(lexical_tokens(question))
        best = bm25.max()
        if best > 0:
            scores += self.config["bm25Weight"] * bm25 / best
        if situation in self.conflict_masks:
            scores -= self.config["situationPenalty"] * self.conflict_masks[situation]
        return scores

    def select_sentences(self, vector: np.ndarray, passage_scores: np.ndarray) -> tuple[list[int], float]:
        cfg = self.config
        top = sorted(range(len(passage_scores)), key=lambda i: (-passage_scores[i], i))[:cfg["passages"]]
        candidates: list[tuple[float, int]] = []
        for passage in top:
            for index in self.sentences_of.get(passage, []):
                weighted = cfg["passageWeight"] * float(passage_scores[passage])
                score = float(self.sentence_vectors[index] @ vector) + weighted
                candidates.append((score, index))
        if not candidates:
            return [], 0.0
        candidates.sort(key=lambda item: (-item[0], item[1]))
        best = candidates[0][0]
        if best < cfg["minScore"]:
            return [], best
        chosen: list[int] = []
        length = 0
        for score, index in candidates:
            if score < best - cfg["margin"] or len(chosen) == cfg["maxSentences"]:
                break
            text = self.pack["sentences"][index]["text"]
            if chosen and length + len(text) > cfg["maxChars"]:
                continue
            if any(self.repeats(index, other) for other in chosen):
                continue
            chosen.append(index)
            length += len(text)
        return chosen, best

    def repeats(self, index: int, other: int) -> bool:
        """A sentence already shown: close in meaning, or another document's wording of it (the guides reuse
        each other's text, and this model puts such copies further apart than the redundancy cosine)."""
        if float(self.sentence_vectors[index] @ self.sentence_vectors[other]) > self.config["redundancy"]:
            return True
        words, shown = (set(lexical_tokens(self.pack["sentences"][i]["text"])) for i in (index, other))
        union = len(words | shown)
        return union > 0 and len(words & shown) >= self.config["redundancyWords"] * union

    def order(self, chosen: list[int]) -> list[int]:
        """Passages in the order of their best chosen sentence; sentences in document order within a passage."""
        passage_order: list[int] = []
        for index in chosen:
            passage = self.pack["sentences"][index]["passage"]
            if passage not in passage_order:
                passage_order.append(passage)
        return sorted(chosen, key=lambda i: (passage_order.index(self.pack["sentences"][i]["passage"]), i))

    def answer(self, question: str) -> dict[str, Any]:
        """{"kind": answer | no_answer | off_topic, "sentences": [{"text", "sources"}], "sources", "notes", ...}.

        Sentences without sources are DARG's fixed lines (112, prediction, building, not found); notes go under the
        answer (plan year, no plan for this province, no current information offline)."""
        texts = self.texts
        flags = self.rules.flags(question)
        vector = self.embed(question)
        cosines = self.passage_vectors @ vector
        best_cosine = float(cosines.max())
        province = self.places.detect(question)
        result: dict[str, Any] = {"question": question, "flags": flags, "province": province,
                                  "best_cosine": round(best_cosine, 4), "best_score": 0.0, "notes": [], "sources": []}
        # An emergency is never refused as off topic ("kolum kırıldı" has no earthquake word but needs 112).
        if not flags["topic_word"] and not flags["emergency"] and best_cosine < self.config["offTopicCosine"]:
            return {**result, "kind": "off_topic", "sentences": [{"text": texts["offTopic"], "sources": []}]}

        sentences: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        notes: list[str] = []
        if flags["emergency"]:
            sentences.append({"text": texts["call112"], "sources": []})
        if flags["prediction"]:
            sentences.append({"text": texts["prediction"], "sources": []})
        if flags["own_building"]:
            sentences.append({"text": texts["building"], "sources": []})

        passage_scores = self.rank_passages(question, cosines, flags["situation"])
        chosen, best = self.select_sentences(vector, passage_scores)
        passage_source: dict[int, int] = {}
        for index in self.order(chosen):
            sentence = self.pack["sentences"][index]
            passage = sentence["passage"]
            if passage not in passage_source:
                record = self.pack["passages"][passage]
                document = self.pack["documents"][record["doc"]]
                start, end = record["pageStart"], record["pageEnd"]
                sources.append({"number": len(sources) + 1, "kind": "afad", "source": document["file"],
                                "page": f"Sayfa {start}" if start == end else f"Sayfa {start}-{end}",
                                "title": document["title"], "documentId": document["id"], "firstPage": start,
                                "passage": passage})
                passage_source[passage] = len(sources)
            sentences.append({"text": sentence["text"], "sources": [passage_source[passage]], "sentence": index})

        if province is not None and flags["card_fields"]:
            card = self.cards.get(province)
            if card is None:
                notes.append(texts["noCard"].replace("{province}", province))
            else:
                lines = [item for name in flags["card_fields"]
                         for item in card["fields"].get(name, [])[:self.rules.card_lines_per_field]]
                for item in lines:
                    sources.append({"number": len(sources) + 1, "kind": "card", "source": card["documentTitle"],
                                    "page": f"Sayfa {item['page']}", "title": card["documentTitle"],
                                    "documentId": card["document"], "firstPage": item["page"]})
                    sentences.append({"text": item["quote"], "sources": [len(sources)]})
                if lines:
                    template = texts["cardYear"] if card["year"] else texts["cardNoYear"]
                    notes.append(template.replace("{title}", card["documentTitle"])
                                 .replace("{year}", str(card["year"] or "")))
        if flags["current_info"]:
            notes.append(texts["current"])

        kind = "answer"
        if not sources and not flags["prediction"] and not flags["own_building"]:
            sentences.append({"text": texts["noAnswer"], "sources": []})
            kind = "no_answer"
        return {**result, "kind": kind, "best_score": round(best, 4), "sentences": sentences, "sources": sources,
                "notes": notes}


def format_answer(answer: dict[str, Any]) -> str:
    lines = [sentence["text"] + "".join(f" [{n}]" for n in sentence["sources"]) for sentence in answer["sentences"]]
    lines += [f"({note})" for note in answer["notes"]]
    lines += [f"  [{s['number']}] {s['title']} ({s['page']})" for s in answer["sources"]]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer a question offline, as the phone does.")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--pack-dir", type=Path, default=PACK_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    answer = OfflineAssistant.load(args.pack_dir, args.model_dir).answer(" ".join(args.question))
    print(format_answer(answer))
    print(json.dumps({k: answer[k] for k in ("kind", "flags", "province", "best_cosine", "best_score")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
