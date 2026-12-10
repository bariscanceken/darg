"""Offline assistant (src/edge): text helpers, tokenizer, encoder, answer rules and steps, release and /cevrimdisi.

Runs without the offline pack and without paid APIs. The committed fixture file (python -m src.edge.fixtures) is
checked against the current Python code; mobile/test/edge_test.dart checks the phone's code against the same file.
The tokenizer is compared with Hugging Face's and the encoder with a tiny torch BERT when transformers and the E5
tokenizer (local cache) are available; otherwise those two tests are skipped.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.api import offline
from src.edge import fixtures, release
from src.edge.embed_pack import read_vectors, write_vectors
from src.edge.encoder import Encoder, erf
from src.edge.export_model import quantize_rows, write_model
from src.edge.offline_answer import (AFTER, BM25, DURING, EXCLUDED, PREPARE, RUBBLE, SPEC, TEXTS, OfflineAssistant, Places,
                                     Rules, read_vectors64)
from src.edge.text import (compose_turkish, fold, lexical_tokens, repair_coded_dashes, sentence_quality, split_sentences,
                           turkish_lower)
from src.edge.tokenizer import UnigramTokenizer
from tests.test_api import ApiTestBase

FIXTURE_FILE = Path(__file__).resolve().parents[1] / "mobile" / "test" / "fixtures" / "edge_fixtures.json"
FIXTURE = json.loads(FIXTURE_FILE.read_text(encoding="utf-8"))
RULES = Rules.compile(SPEC["rules"])
PLACES = Places.from_pack(FIXTURE["gazetteer"], RULES)


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float64)
    return vector / np.linalg.norm(vector)


class TextTest(unittest.TestCase):
    def test_turkish_letters(self):
        self.assertEqual(turkish_lower("IŞIK İzmir"), "ışık izmir")
        self.assertEqual(fold("Sağlık OCAĞI, Çök-Kapan-Tutun"), "saglik ocagi, cok-kapan-tutun")
        self.assertEqual(lexical_tokens("Kullanılır, kullanilir; 112!"), ["kulla", "kulla", "112"])
        # letter + combining mark (some keyboards, copied text) -> the usual letter; "i" + dot above -> "i"
        self.assertEqual(compose_turkish("şehir İzmir i̇çin"), "şehir İzmir için")
        self.assertEqual(compose_turkish("x́"), "x́")

    def test_sentences(self):
        body = ("Deprem sırasında sakin olun ve çök kapan tutun. Örn. bir masanın altına girin ve başınızı koruyun. "
                "2. Gaz vanasını kapatın ve elektrik şalterini indirin.\n• Kısa satır\n"
                "• Su depoları bak- terilerden korunmalı ve temiz tutulmalıdır.")
        self.assertEqual(split_sentences(body), [
            "Deprem sırasında sakin olun ve çök kapan tutun.",
            "Örn. bir masanın altına girin ve başınızı koruyun.",
            "2. Gaz vanasını kapatın ve elektrik şalterini indirin.",
            "Su depoları bakterilerden korunmalı ve temiz tutulmalıdır."])

    def test_questions_are_not_answers(self):
        words = set("depremler önceden tahmin edilebilir mi depremin zamanı bilinemez binada eski yönetmeliğe göre "
                    "yapılmış olması ağır hasar göreceğini gösterir soru deprem anında panik yaratmamak için nasıl "
                    "davranmalıyız a çök kapan tutun hareketini yaparım b sakin kalırım".split())
        quality = lambda sentence: sentence_quality(sentence, words, set())  # noqa: E731
        self.assertEqual(quality("Depremler önceden tahmin edilebilir mi?: Depremin zamanı bilinemez."), 1.0)
        self.assertEqual(quality("Binada eski yönetmeliğe göre yapılmış olması ağır hasar göreceğini gösterir mi?"), 0)
        self.assertEqual(quality("Soru: Deprem anında panik yaratmamak için nasıl davranmalıyız? a. Çök-Kapan-Tutun "
                                 "hareketini yaparım. b. Sakin kalırım."), 0)

    def test_font_codes(self):
        # the dash some guides' font codes as U+0003 is put back; other control characters mark a broken font
        self.assertEqual(repair_coded_dashes("her 10\x0320 yılda (8,0\x038,9), doğu\x03batı; haz\x18rl\x18\x03\x18"),
                         "her 10–20 yılda (8,0–8,9), doğu–batı; haz\x18rl\x18\x03\x18")
        words = {"aile", "afet", "haz", "rl", "ve", "plan", "için", "yap"}
        self.assertEqual(sentence_quality("Aile afet haz\x18rl\x18 ve afet plan\x18 için yap\x18n.", words, set()), 0)


class PackTwoTest(unittest.TestCase):
    """Release v2 pack building: lists kept with their intro, sentence kinds, section hazards."""

    def test_list_kept_with_its_intro(self):
        body = ("Eğer bina içerisindeyseniz şunları kesinlikle yapmayın: • Oradan oraya koşmayın. • Balkona çıkmayın. "
                "• Pencere ve balkondan atlamayın. Öncelikle şu noktalardan uzak durun: • Pencereler • Kapılar "
                "• Asılı çiçekler ve saksılar")
        self.assertEqual(split_sentences(body), [
            "Eğer bina içerisindeyseniz şunları kesinlikle yapmayın: Oradan oraya koşmayın. Balkona çıkmayın. "
            "Pencere ve balkondan atlamayın.",
            "Öncelikle şu noktalardan uzak durun: Pencereler; Kapılar; Asılı çiçekler ve saksılar"])
        # without an intro ending in ":" the items stay separate (and too short ones are not sentences)
        self.assertEqual(split_sentences("Hazırlık • Çantanızı kapının yanında tutun. • Su"),
                         ["Çantanızı kapının yanında tutun."])

    def test_sentence_kinds(self):
        from src.edge.pack import sentence_kind

        self.assertEqual(sentence_kind("Merdiven ve asansörleri kullanmayın."), "act")
        self.assertEqual(sentence_kind("Sarsıntı hissedilir hissedilmez ocaklardaki ateşleri kapatmalıyız."), "act")
        self.assertEqual(sentence_kind("Bu nedenle, ister evde, okulda, dışarıda, ister başka bir yerde olalım, deprem "
                                       "anında kendimizi nasıl koruyacağımızı bilmek önemlidir."), "generic")
        self.assertEqual(sentence_kind("İkinci tatbikat için kimsenin beklemediği bir anda “ARTÇI DEPREM!” diye bağırın."),
                         "drill")
        self.assertIsNone(sentence_kind("Faylar genellikle hareket yönlerine göre isimlendirilir."))

    def test_section_hazard(self):
        from src.edge.pack import header_hazard

        self.assertEqual(header_hazard("Rehber › XI. DEPREME HAZIRIZ... PEKİ YA DİĞERLERİ? › Tanımlar › SEL"), "sel")
        self.assertEqual(header_hazard("Rehber › 3. DAKİKA › Yangın › Deprem Sonrası Çıkan Yangın Sırasında"), "yangın")
        self.assertEqual(header_hazard("Rehber › DEPREM SIRASINDA YAPILMASI GEREKENLER › Korku ve Panik"), "deprem")
        self.assertIsNone(header_hazard("Sel Rehberi › Giriş"))  # the document title never decides


class RerankerFileTest(unittest.TestCase):
    """The reranker's form of the model file (version 2) and sentence pairs."""

    def test_score_head_file(self):
        data, sequences, scores = fixtures.tiny_model(seed=11, score=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reranker.bin"
            path.write_bytes(data)
            encoder = Encoder(path)
        self.assertEqual((encoder.head, round(encoder.eps, 6)), (1, 1e-5))
        self.assertEqual([round(encoder.score_ids(ids), 7) for ids in sequences], scores)

    def test_sentence_pair(self):
        tokenizer = UnigramTokenizer.from_dict(fixtures.small_tokenizer()[0])
        ids = tokenizer.encode_pair("deprem olursa", "Bina içi: Merdiven ve asansörleri kullanmayın.", 160)
        self.assertEqual(ids[0], tokenizer.bos_id)
        self.assertEqual(ids.count(tokenizer.eos_id), 3)
        self.assertEqual(len(tokenizer.encode_pair("deprem sırasında evde ne yapmalıyım", "Çök kapan tutun.", 8)), 8)


class FixtureTest(unittest.TestCase):
    """The fixture file the phone's tests read is up to date with the Python code (else: python -m src.edge.fixtures)."""

    def test_spec_and_text(self):
        self.assertEqual(FIXTURE["spec"], json.loads(json.dumps(SPEC)), "fixture is stale: python -m src.edge.fixtures")
        for case in FIXTURE["text"]:
            self.assertEqual((compose_turkish(case["text"]), fold(case["text"]), lexical_tokens(case["text"])),
                             (case["composed"], case["folded"], case["lexical"]))

    def test_tokenizer_cases(self):
        tokenizer = UnigramTokenizer.from_dict(FIXTURE["tokenizer"])
        for case in FIXTURE["tokenizerCases"]:
            self.assertEqual(tokenizer.words(case["text"]), case["words"])
            self.assertEqual(tokenizer.encode(case["text"], case["maxTokens"]), case["ids"])

    def test_encoder_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.bin"
            path.write_bytes(base64.b64decode(FIXTURE["encoder"]["model"]))
            encoder = Encoder(path)
        for ids, vector in zip(FIXTURE["encoder"]["sequences"], FIXTURE["encoder"]["vectors"]):
            np.testing.assert_allclose(encoder.encode_ids(ids), vector, atol=1e-6)

    def test_rule_cases(self):
        for case in FIXTURE["rules"]:
            self.assertEqual(RULES.flags(case["question"]), case["flags"], case["question"])
            self.assertEqual(PLACES.detect(case["question"]), case["province"], case["question"])


class HuggingFaceParityTest(unittest.TestCase):
    """The phone's tokenizer and encoder (Python reference) against Hugging Face and torch."""

    def test_tokenizer_equals_hugging_face(self):
        try:
            from transformers import AutoTokenizer

            AutoTokenizer.from_pretrained(fixtures.BASE_MODEL, local_files_only=True)
        except Exception as error:  # not installed or not in the local cache
            self.skipTest(f"E5 tokenizer not available offline: {error}")
        texts = fixtures.TOKENIZER_TEXTS + [
            "query: Afet ve Acil Durum Yönetimi Başkanlığı (AFAD) 7/24 hizmet verir.",
            "query: ÇOCUKLAR İÇİN DEPREM ÇANTASI", "query: deprem-çantası/su (2 L) %50, «not» — “tırnak”",
            "query: Kahramanmaraş'ta 6 Şubat 2023'te 7,7 büyüklüğünde deprem oldu.",
            "passage: Sözlük › A\nartçı deprem (İng. aftershock): ana depremden sonra olan depremler."]
        fixtures.small_tokenizer(texts)  # raises AssertionError at the first difference

    def test_encoder_equals_torch_bert(self):
        try:
            import torch
            from transformers import BertConfig, BertModel
        except ImportError as error:
            self.skipTest(str(error))
        torch.manual_seed(0)
        config = BertConfig(vocab_size=30, hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=32, max_position_embeddings=128, layer_norm_eps=1e-12)
        model = BertModel(config, add_pooling_layer=False).eval()
        with torch.no_grad():  # random weights; matrices already int8-exact, so only the arithmetic is compared
            for name, parameter in model.named_parameters():
                if "LayerNorm.weight" in name:
                    parameter.copy_(1 + 0.1 * torch.randn_like(parameter))
                else:
                    parameter.copy_(0.3 * torch.randn_like(parameter))
                if parameter.dim() == 2 and "position" not in name and "token_type" not in name:
                    quantized, scales = quantize_rows(parameter.detach().numpy())
                    parameter.copy_(torch.from_numpy(quantized.astype(np.float32) * scales[:, None]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.bin"
            write_model(model.state_dict(), config, list(range(config.vocab_size)), path)
            encoder = Encoder(path)
        for ids in ([0, 5, 17, 2], [0, 29, 3, 3, 8, 1, 2], [0, 2]):
            with torch.no_grad():
                pooled = model(input_ids=torch.tensor([ids])).last_hidden_state[0].mean(0)
            np.testing.assert_allclose(encoder.encode_ids(ids), (pooled / pooled.norm()).numpy(), atol=2e-5)

    def test_erf(self):
        for x in (-3.0, -1.2, -0.3, 0.0, 0.01, 0.5, 1.0, 2.5, 6.0):
            self.assertAlmostEqual(float(erf(np.array(x))), math.erf(x), delta=2e-7)


class RulesTest(unittest.TestCase):
    def flags(self, question: str) -> dict:
        return RULES.flags(question)

    def test_emergency(self):
        for question in ["Enkaz altındayım yardım edin", "enkaz altindayim", "Gaz kokusu alıyorum", "kolum kırıldı",
                         "elim yandı", "yanığım var", "bilinci kapalı biri var", "nefes alamıyorum"]:
            self.assertTrue(self.flags(question)["emergency"], question)
        # words that only contain an emergency word: "dayanıklı" (yanık), Kırıkhan (kırık), uyandım (yandı)
        for question in ["Evimin depreme dayanıklı olup olmadığını söyleyebilir misin?", "Kırıkhan'da toplanma alanı",
                         "Kırıkkale'de deprem riski", "deprem bilinci nedir", "deprem olunca uyandım",
                         "acil toplanma alanı nedir", "acil durum çantasında ne olmalı", "kırık camlara dikkat"]:
            self.assertFalse(self.flags(question)["emergency"], question)

    def test_prediction_building_current_information(self):
        for question, flag, expected in [
                ("İstanbul depremi ne zaman olacak?", "prediction", True),
                ("Deprem tahmini yapılabilir mi?", "prediction", True),
                ("Türkiye'nin deprem tarihi", "prediction", False),
                ("tahmini hasar nasıl hesaplanır", "prediction", False),
                ("Binam depremde yıkılır mı?", "own_building", True),
                ("evimiz saglam mi", "own_building", True),
                ("Evimde en güvenli yer neresi?", "own_building", False),
                ("Binalar neden yıkılır?", "own_building", False),
                ("2023 depreminde kaç kişi öldü?", "current_info", True),
                ("Depremden sonra telefonla yakınlarımı aramalı mıyım?", "current_info", False)]:
            self.assertEqual(self.flags(question)[flag], expected, question)

    def test_situation(self):
        for question, situation in {
                "Enkaz altında kalırsam ne yapmalıyım?": RUBBLE, "Deprem sonrası artçı sarsıntılarda": AFTER,
                "Deprem sırasında evdeysem ne yapmalıyım?": DURING, "Deprem çantasında neler olmalı?": PREPARE,
                "Araçtayken sarsıntı başladığında aracı nasıl durdurmalıyım?": DURING,
                "Sahildeyken güçlü bir deprem hissedersem ne yapmalıyım?": DURING,
                "Bir sonraki büyük deprem ne zaman olacak?": None, "Toplanma alanı nedir?": None}.items():
            self.assertEqual(self.flags(question)["situation"], situation, question)

    def test_topic_and_card_fields(self):
        self.assertFalse(self.flags("Bana kek tarifi ver")["topic_word"])
        self.assertTrue(self.flags("Kahramanmaraşta çadır kent nerede")["topic_word"])
        self.assertEqual(self.flags("Antakya'da toplanma alanları ve hastaneler")["card_fields"],
                         ["assembly_areas", "temporary_shelters", "health_facilities"])

    def test_places(self):
        for question, province in {
                "Antakya'dayım toplanma alanı": "Hatay", "antakyadaayim hangi hastaneler acik": "Hatay",
                "samandagda fay var mi": "Hatay", "Kırıkhan'da toplanma alanı": "Hatay",
                "Bodrum'da tsunami riski": "Muğla", "bodrum katta mıyım": None, "Maraş'ta deprem": "Kahramanmaraş",
                "ağrım var": None, "Ağrı'da deprem riski": "Ağrı", "Gölbaşı'nda deprem riski": None,
                "Ankara Gölbaşı'nda deprem riski var mı?": "Ankara", "Elbistan'da 2023 depremi": "Kahramanmaraş",
                "İstanbul'dan Ankara'ya": "İstanbul"}.items():
            self.assertEqual(PLACES.detect(question), province, question)


class RulesTwoTest(unittest.TestCase):
    """Release v2 rules; an older release's rules (without them) give exactly the earlier flags and text."""

    def setUp(self):
        self.rules = Rules.compile(SPEC["rules"])
        old = {k: v for k, v in SPEC["rules"].items() if k not in {
            "damagedBuilding", "behavior", "drillAsked", "hazards", "alwaysHazards", "colloquialWords",
            "colloquialPrefixes"}}
        self.old = Rules.compile(old)

    def test_spoken_forms(self):
        self.assertEqual(self.rules.normalize("deprem olunca napcam şimdi?"), "deprem olunca ne yapcam şimdi?")
        self.assertEqual(self.rules.normalize("Nerde buluşalım"), "nerede buluşalım")
        self.assertEqual(self.rules.normalize("depremde napmam lazim"), "depremde ne yapmam lazim")
        self.assertEqual(self.old.normalize("deprem olunca napcam"), "deprem olunca napcam")

    def test_new_flags(self):
        flags = self.rules.flags("Hasarlı binaya eşyalarımı almak için girebilir miyim?")
        self.assertTrue(flags["damaged"])
        self.assertTrue(self.rules.flags("Deprem sonrası eve geri dönebilir miyim")["damaged"])
        self.assertTrue(self.rules.flags("Deprem anında balkona çıkmalı mıyım?")["behavior"])
        self.assertFalse(self.rules.flags("Fay nedir?")["behavior"])
        self.assertTrue(self.rules.flags("Evde tatbikat nasıl yapılır")["drill"])
        self.assertEqual(self.rules.flags("Sel gelirse ne yapmalıyım")["hazards"], ["sel"])
        self.assertEqual(self.rules.flags("Sarsıntı durunca ilk ne yapmalıyım?")["situation"], AFTER)
        self.assertNotIn("damaged", self.old.flags("Hasarlı binaya girebilir miyim?"))


class Bm25Test(unittest.TestCase):
    def test_scores(self):
        bm25 = BM25([["depre", "canta"], ["depre"], ["gaz", "vana", "gaz"]], k1=1.5, b=0.75)
        scores = bm25.scores(["depre"])
        self.assertEqual(scores[2], 0.0)
        self.assertGreater(scores[1], scores[0])  # the shorter passage
        np.testing.assert_allclose(bm25.scores(["depre", "depre"]), scores)  # a repeated word counts once
        idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # Lucene's idf; average length 2
        self.assertAlmostEqual(scores[1], idf * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 1 / 2)))


class VectorFileTest(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(0)
        passages = rng.normal(size=(3, 8)).astype(np.float32)
        passages /= np.linalg.norm(passages, axis=1, keepdims=True)
        sentences = np.zeros((4, 8), dtype=np.float32)
        sentences[[0, 2]] = passages[:2]  # hidden sentences keep a zero row
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vectors.bin"
            write_vectors(path, passages, sentences)
            float32 = read_vectors(path)
            float64 = read_vectors64(path)
        np.testing.assert_allclose(float64[0], passages, atol=0.01)  # int8 rounding
        for single, double in zip(float32, float64):
            np.testing.assert_allclose(single, double, atol=1e-6)
        self.assertFalse(float64[1][[1, 3]].any())


class AnswerTest(unittest.TestCase):
    """The answer steps on a hand-made pack with four-dimensional vectors; the question's vector is given."""

    def setUp(self):
        header = "Afetlerde İlk 72 Saat › "
        sections = [(DURING, "Deprem sırasında", 3, 3), (AFTER, "Deprem sonrasında", 4, 5), (PREPARE, "Hazırlık", 6, 6)]
        pack = {
            "documents": [{"id": "doc1", "title": "Afetlerde İlk 72 Saat", "file": "ilk72saat.pdf",
                           "type": "vatandas_rehberi"}],
            "passages": [{"doc": 0, "header": header + name, "text": f"{header}{name}\nmetin", "pageStart": start,
                          "pageEnd": end, "situation": situation, "chunkId": f"c{n}"}
                         for n, (situation, name, start, end) in enumerate(sections)],
            "sentences": [
                {"passage": 0, "text": "Çök, kapan ve tutun hareketini hemen yapın.", "shown": True},
                {"passage": 0, "text": "Pencerelerden ve camlardan uzak durun.", "shown": True},
                {"passage": 0, "text": "Bozuk bir OCR satırı gibi görünen parça.", "shown": False},
                {"passage": 1, "text": "Binadan merdivenle çıkın ve toplanma alanına gidin.", "shown": True},
                {"passage": 2, "text": "Deprem çantanızı hazırlayın ve kapının yanında tutun.", "shown": True}],
            "cards": [
                {"province": "Hatay", "year": "2021", "document": "hatay",
                 "documentTitle": "Hatay İl Afet Risk Azaltma Planı",
                 "fields": {"assembly_areas": [{"value": "Parklar", "page": 12,
                                                "quote": "Toplanma alanları parklar ve okul bahçeleridir."}]}},
                {"province": "Kahramanmaraş", "year": None, "document": "maras",
                 "documentTitle": "Kahramanmaraş İl Afet Risk Azaltma Planı",
                 "fields": {"faults": [{"value": "Doğu Anadolu Fayı", "page": 7,
                                        "quote": "İl Doğu Anadolu Fay Zonu üzerindedir."}]}}],
            "gazetteer": FIXTURE["gazetteer"],
        }
        passage_vectors = np.array([unit(1, 0, 0, 0), unit(0, 1, 0, 0), unit(0, 0, 1, 0)])
        sentence_vectors = np.array([unit(1, 0, 0, 0.05), unit(1, 0, 0.4, -0.2), unit(1, 0, 0, 0),
                                     unit(0, 1, 0, 0), unit(0, 0, 1, 0)])
        spec = copy.deepcopy(SPEC)
        spec["config"].update(passages=2, bm25Weight=0.0, passageWeight=0.5, situationPenalty=0.03, maxSentences=4,
                              margin=0.1, redundancy=0.93, minScore=1.0, offTopicCosine=0.8)
        self.assistant = OfflineAssistant(pack, passage_vectors, sentence_vectors, None, None, spec)  # type: ignore
        self.vector = unit(1, 0, 0, 0)
        self.assistant.embed = lambda question: self.vector  # type: ignore[method-assign]

    def texts(self, question: str) -> list[str]:
        return [sentence["text"] for sentence in self.assistant.answer(question)["sentences"]]

    def test_verbatim_sentences_with_sources(self):
        answer = self.assistant.answer("Deprem sırasında ne yapmalıyım?")
        self.assertEqual(answer["kind"], "answer")
        # the hidden sentence (vector equal to the question's) is never shown
        self.assertEqual([(s["text"], s["sources"]) for s in answer["sentences"]],
                         [("Çök, kapan ve tutun hareketini hemen yapın.", [1]),
                          ("Pencerelerden ve camlardan uzak durun.", [1])])
        self.assertEqual(answer["sources"], [{"number": 1, "kind": "afad", "source": "ilk72saat.pdf",
                                              "page": "Sayfa 3", "title": "Afetlerde İlk 72 Saat",
                                              "documentId": "doc1", "firstPage": 3, "passage": 0}])
        self.assertEqual(answer["notes"], [])

    def test_sentence_limits(self):
        self.assistant.config["maxSentences"] = 1
        self.assertEqual(self.texts("Deprem sırasında ne yapmalıyım?"), ["Çök, kapan ve tutun hareketini hemen yapın."])
        self.assistant.config["maxSentences"] = 4
        self.assistant.sentence_vectors[1] = unit(1, 0, 0, 0.1)  # a near duplicate of the first sentence
        self.assertEqual(self.texts("Deprem sırasında ne yapmalıyım?"), ["Çök, kapan ve tutun hareketini hemen yapın."])

    def test_another_guides_copy_is_not_repeated(self):
        # the same words (one guide copying another) with vectors further apart than "redundancy"
        self.assistant.pack["sentences"][1]["text"] = "Hemen çök, kapan ve tutun hareketini yapın."
        self.assertLess(float(self.assistant.sentence_vectors[0] @ self.assistant.sentence_vectors[1]),
                        self.assistant.config["redundancy"])
        self.assertEqual(self.texts("Deprem sırasında ne yapmalıyım?"), ["Çök, kapan ve tutun hareketini hemen yapın."])

    def test_situation_conflict_pushes_passages_down(self):
        cosines = np.array([0.7, 0.7, 0.1])
        np.testing.assert_allclose(self.assistant.rank_passages("deprem sonrası", cosines, AFTER), [0.67, 0.7, 0.1])
        np.testing.assert_allclose(self.assistant.rank_passages("deprem", cosines, None), cosines)

    def test_damaged_building_line(self):
        texts = self.texts("Hasarlı binaya eşyalarımı almak için girebilir miyim?")
        self.assertEqual(texts[0], TEXTS["damaged"])

    def test_other_hazard_and_drill_are_left_out(self):
        self.assistant.pack["passages"][1]["hazard"] = "sel"
        self.assistant.__post_init__()
        cosines = np.array([0.7, 0.7, 0.1])
        scores = self.assistant.rank_passages("deprem", cosines, None, {"hazards": []})
        self.assertEqual(scores[1], EXCLUDED)
        scores = self.assistant.rank_passages("sel", cosines, None, {"hazards": ["sel"]})
        self.assertEqual(scores[1], 0.7)
        self.assistant.pack["sentences"][1]["kind"] = "drill"
        self.assistant.__post_init__()
        self.assertEqual(self.texts("Deprem sırasında ne yapmalıyım?"), ["Çök, kapan ve tutun hareketini hemen yapın."])
        self.assertIn("Pencerelerden ve camlardan uzak durun.", self.texts("Deprem sırasında tatbikatta ne yapmalıyım?"))

    def test_ready_answer_card(self):
        self.assistant.pack["answerCards"] = [{"id": "ic-mekan", "title": "Bina içinde", "situation": DURING,
                                               "hazard": None, "sentences": [1, 0], "questions": ["a", "b"]}]
        self.assistant.card_vectors = np.array([unit(1, 0, 0, 0), unit(0, 1, 0, 0)])
        self.assistant.__post_init__()
        answer = self.assistant.answer("Deprem sırasında ne yapmalıyım?")  # asks what to do: cardMin
        self.assertEqual(answer["card"], "ic-mekan")
        self.assertEqual([s["text"] for s in answer["sentences"]],  # in the card's order
                         ["Pencerelerden ve camlardan uzak durun.", "Çök, kapan ve tutun hareketini hemen yapın."])
        self.assertIsNone(self.assistant.answer("Deprem sonrasında ne yapmalıyım?")["card"])  # another situation
        self.vector = unit(0.5, 0, 0, 1)  # cosine 0.45 with the card's closest way of asking
        self.assertIsNone(self.assistant.answer("Deprem sırasında ne yapmalıyım?")["card"])

    def test_reranker_orders_the_best_candidates(self):
        class Reranker:  # scores by the sentence: the second sentence first
            def score_ids(self, ids):
                return 2.0 if 9 in ids else 1.0

        class Tokenizer:
            def encode_pair(self, first, second, limit):
                return [0, 9, 2] if second.startswith("Deprem sırasında: Pencerelerden") else [0, 2]

        self.assistant.reranker = Reranker()  # type: ignore[assignment]
        self.assistant.tokenizer = Tokenizer()  # type: ignore[assignment]
        self.assistant.config.update(rerankCandidates=2, rerankShow=1)
        answer = self.assistant.answer("Deprem sırasında ne yapmalıyım?")
        self.assertEqual([s["text"] for s in answer["sentences"]], ["Pencerelerden ve camlardan uzak durun."])
        self.assistant.config["rerankCandidates"] = 0  # off: the vector ranking as before
        self.assertEqual(self.texts("Deprem sırasında ne yapmalıyım?")[0], "Çök, kapan ve tutun hareketini hemen yapın.")

    def test_a_card_must_share_a_rare_word_of_the_question(self):
        self.assistant.pack["answerCards"] = [{"id": "ic-mekan", "title": "Bina içinde", "situation": DURING,
                                               "hazard": None, "sentences": [1, 0], "questions": ["a", "b"]}]
        self.assistant.card_vectors = np.array([unit(1, 0, 0, 0), unit(0, 1, 0, 0)])
        self.assistant.__post_init__()
        self.assertEqual(self.assistant.answer("Deprem sırasında ne yapmalıyım?")["card"], "ic-mekan")
        # "elektrik" and "teller" are in no passage and not in the card: the card is not this question's answer
        self.assertIsNone(self.assistant.answer("Deprem sırasında elektrik telleri için ne yapmalıyım?")["card"])

    def test_province_history_and_risk_come_from_the_card_only(self):
        answer = self.assistant.answer("Kahramanmaraş'ta deprem riski var mı")
        self.assertEqual([s["text"] for s in answer["sentences"]], ["İl Doğu Anadolu Fay Zonu üzerindedir."])
        self.assertEqual(answer["sources"][0]["kind"], "card")
        answer = self.assistant.answer("Bursa'da daha önce büyük deprem oldu mu")  # no card: said, no guide noise
        self.assertEqual(answer["kind"], "no_answer")
        self.assertEqual(answer["notes"], [TEXTS["noCard"].replace("{province}", "Bursa")])
        self.assertFalse(self.assistant.rules.flags("Hatay'da deprem oldu mu hiç")["situation"])
        self.assertIn("historical_earthquakes", self.assistant.rules.flags("Hatay'da deprem oldu mu hiç")["card_fields"])

    def test_entering_a_building_is_never_off_topic_nor_answered_with_faults(self):
        self.vector = unit(0, 0, 0, 1)  # far from every passage
        answer = self.assistant.answer("Kahramanmaraş'ta eve girmek tehlikeli mi")
        self.assertNotEqual(answer["kind"], "off_topic")
        self.assertEqual(answer["sentences"][0]["text"], TEXTS["damaged"])
        self.assertNotIn("İl Doğu Anadolu Fay Zonu üzerindedir.", [s["text"] for s in answer["sentences"]])

    def test_order_groups_sentences_by_passage(self):
        self.assertEqual(self.assistant.order([3, 1, 0]), [3, 0, 1])

    def test_emergency_starts_with_112_and_is_never_off_topic(self):
        self.assertEqual(self.texts("Enkaz altındayım, ne yapmalıyım")[0], TEXTS["call112"])
        self.vector = unit(0, 0, 0, 1)  # far from every passage
        answer = self.assistant.answer("kolum kırıldı")
        self.assertEqual(answer["kind"], "no_answer")
        self.assertEqual([s["text"] for s in answer["sentences"]], [TEXTS["call112"], TEXTS["noAnswer"]])
        self.assertEqual(self.assistant.answer("Bana kek tarifi ver")["kind"], "off_topic")
        self.assertEqual(self.assistant.answer("Deprem hakkında bilgi")["kind"], "no_answer")  # topic word

    def test_prediction_and_own_building(self):
        self.vector = unit(0, 0, 0, 1)
        answer = self.assistant.answer("İstanbul depremi ne zaman olacak?")
        self.assertEqual((answer["kind"], [s["text"] for s in answer["sentences"]]), ("answer", [TEXTS["prediction"]]))
        self.vector = unit(1, 0, 0, 0)
        answer = self.assistant.answer("Binam depremde yıkılır mı?")
        self.assertEqual(answer["sentences"][0]["text"], TEXTS["building"])
        self.assertEqual(len(answer["sources"]), 1)

    def test_province_cards_and_notes(self):
        self.vector = unit(0, 0, 0, 1)
        answer = self.assistant.answer("Antakya'da toplanma alanı nerede?")
        self.assertEqual((answer["province"], answer["kind"]), ("Hatay", "answer"))
        self.assertEqual(answer["sentences"], [{"text": "Toplanma alanları parklar ve okul bahçeleridir.",
                                                "sources": [1]}])
        self.assertEqual(answer["sources"], [{"number": 1, "kind": "card", "source": "Hatay İl Afet Risk Azaltma Planı",
                                              "page": "Sayfa 12", "title": "Hatay İl Afet Risk Azaltma Planı",
                                              "documentId": "hatay", "firstPage": 12}])
        self.assertEqual(answer["notes"], [TEXTS["cardYear"].replace("{title}", "Hatay İl Afet Risk Azaltma Planı")
                                           .replace("{year}", "2021")])
        maras = self.assistant.answer("Kahramanmaraş'ta fay hattı var mı?")
        self.assertEqual(maras["notes"], [TEXTS["cardNoYear"].replace(
            "{title}", "Kahramanmaraş İl Afet Risk Azaltma Planı")])
        bursa = self.assistant.answer("Bursa'da toplanma alanı nerede?")
        self.assertEqual((bursa["kind"], bursa["notes"]), ("no_answer", [TEXTS["noCard"].replace("{province}", "Bursa")]))
        self.assertIn(TEXTS["current"], self.assistant.answer("2023 depreminde kaç kişi öldü?")["notes"])


class OfflineApiTest(ApiTestBase):
    def setUp(self):
        super().setUp()
        self.release = Path(self.tmp.name) / "release"
        patch = mock.patch.object(offline, "RELEASE_DIR", self.release)
        patch.start()
        self.addCleanup(patch.stop)
        offline._cache.clear()

    def test_without_a_pack(self):
        response = self.client.get("/cevrimdisi")
        self.assertEqual((response.status_code, response.json()["detail"]), (404, offline.MISSING))
        self.assertEqual(self.client.get("/cevrimdisi/pack.json").status_code, 404)

    def test_release_is_served(self):
        build = Path(self.tmp.name) / "build"
        build.mkdir()
        contents = {"pack.json": b'{"documents": [1, 2], "passages": [1, 2, 3], "cards": []}',
                    "vectors.bin": b"DEVQ vectors", "e5.bin": b"DE5Q model", "tokenizer.json": b"{}"}
        for name, content in contents.items():
            (build / name).write_bytes(content)
        with mock.patch.object(release, "FILES", [(build, name) for name in contents]):
            manifest = release.build("test model", self.release)
        self.assertRegex(manifest["surum"], r"^\d{4}-\d{2}-\d{2}-[0-9a-f]{8}$")
        self.assertTrue(manifest["aciklama"].startswith("2 AFAD belgesinden"))
        self.assertEqual(manifest["spec"], SPEC)
        self.assertEqual(manifest["dosyalar"], [{"ad": name, "boyut": len(content),
                                                 "sha256": hashlib.sha256(content).hexdigest()}
                                                for name, content in contents.items()])
        self.assertEqual(self.client.get("/cevrimdisi").json()["surum"], manifest["surum"])
        self.assertEqual(self.client.get("/cevrimdisi/vectors.bin").content, b"DEVQ vectors")
        for name in ("manifest.json", "..%2F..%2F.env", "nope.bin"):  # only the listed files
            self.assertEqual(self.client.get(f"/cevrimdisi/{name}").status_code, 404, name)


if __name__ == "__main__":
    unittest.main()
