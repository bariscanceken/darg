/// The offline answer: src/edge/offline_answer.py on the phone, step for step.
///
/// Verbatim AFAD sentences picked by the phone's E5 model and BM25, plus DARG's fixed lines (112 first in an
/// emergency, no earthquake prediction, no guarantee for a building) and the province cards. The rules, texts and
/// constants come from the offline pack's manifest, written by the Python side, so both run the same data.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'encoder.dart';
import 'text.dart';
import 'tokenizer.dart';

const queryMaxTokens = 128;
const _excluded = -1e9; // score of a passage that is not searched (another hazard)
final _wordRe = RegExp(r'[A-Za-zÇĞİÖŞÜÂÎÛçğıöşüâîû]+');
final _letterRe = RegExp(r'[a-z]');

/// The manifest's "rules", compiled.
class OfflineRules {
  OfflineRules.fromJson(Map<String, dynamic> json)
    : emergency = RegExp(json['emergency'] as String),
      prediction = RegExp(json['prediction'] as String),
      ownBuilding = RegExp(json['ownBuilding'] as String),
      buildingSafety = RegExp(json['buildingSafety'] as String),
      currentInfo = RegExp(json['currentInfo'] as String),
      inScope = RegExp(json['inScope'] as String),
      situations = [for (final item in json['situations'] as List) (item[0] as String, RegExp(item[1] as String))],
      conflicts = {
        for (final entry in (json['conflicts'] as Map<String, dynamic>).entries)
          entry.key: (entry.value as List).cast<String>().toSet(),
      },
      cardTopics = [
        for (final item in json['cardTopics'] as List)
          (RegExp(item[0] as String), (item[1] as List).cast<String>(), item.length > 2 && item[2] == true),
      ],
      placeWord = RegExp(json['placeWord'] as String),
      caseEnding = RegExp(json['caseEnding'] as String),
      gluedNameMin = json['gluedNameMin'] as int,
      maxEndingChars = json['maxEndingChars'] as int,
      cardLinesPerField = json['cardLinesPerField'] as int,
      damagedBuilding = _optional(json['damagedBuilding']),
      behavior = _optional(json['behavior']),
      drillAsked = _optional(json['drillAsked']),
      hazards = [
        for (final item in (json['hazards'] as List?) ?? const []) (item[0] as String, RegExp(item[1] as String)),
      ],
      alwaysHazards = ((json['alwaysHazards'] as List?) ?? const []).cast<String>().toSet(),
      colloquialWords = ((json['colloquialWords'] as Map<String, dynamic>?) ?? const {}).cast<String, String>(),
      colloquialPrefixes = [
        for (final item in (json['colloquialPrefixes'] as List?) ?? const []) (item[0] as String, item[1] as String),
      ],
      questionWords = ((json['questionWords'] as List?) ?? const []).cast<String>().toSet();

  static RegExp? _optional(Object? pattern) => pattern == null ? null : RegExp(pattern as String);

  final RegExp emergency, prediction, ownBuilding, buildingSafety, currentInfo, inScope, placeWord, caseEnding;
  final List<(String, RegExp)> situations;
  final Map<String, Set<String>> conflicts;
  final List<(RegExp, List<String>, bool)> cardTopics; // bool: the province's card alone answers it
  final int gluedNameMin, maxEndingChars, cardLinesPerField;
  // Added with release v2; absent from an older release's rules, which then answers exactly as before.
  final RegExp? damagedBuilding, behavior, drillAsked;
  final List<(String, RegExp)> hazards;
  final Set<String> alwaysHazards;
  final Map<String, String> colloquialWords;
  final List<(String, String)> colloquialPrefixes;
  final Set<String> questionWords; // words of asking: never the words a ready answer card must share

  /// Spoken forms written out ("napmam lazim" -> "ne yapmam lazim"); every other character stays as typed.
  String normalize(String question) {
    if (colloquialWords.isEmpty && colloquialPrefixes.isEmpty) return question;
    return question.replaceAllMapped(_wordRe, (match) {
      final word = match[0]!;
      final key = fold(word);
      final whole = colloquialWords[key];
      if (whole != null) return whole;
      for (final (start, replacement) in colloquialPrefixes) {
        if (key.startsWith(start) && key.length > start.length && _letterRe.hasMatch(key[start.length])) {
          return replacement + key.substring(start.length);
        }
        if (key == start) return replacement;
      }
      return word;
    });
  }

  Map<String, Object?> flags(String question) {
    final text = fold(composeTurkish(question));
    final fields = <String>[];
    var cardOnly = false;
    for (final (pattern, names, only) in cardTopics) {
      if (pattern.hasMatch(text)) {
        fields.addAll(names.where((name) => !fields.contains(name)));
        cardOnly = cardOnly || only;
      }
    }
    String? situation;
    for (final (name, pattern) in situations) {
      if (pattern.hasMatch(text)) {
        situation = name;
        break;
      }
    }
    final result = <String, Object?>{
      'emergency': emergency.hasMatch(text),
      'prediction': prediction.hasMatch(text),
      'own_building': ownBuilding.hasMatch(text) && buildingSafety.hasMatch(text),
      'current_info': currentInfo.hasMatch(text),
      'topic_word': inScope.hasMatch(text),
      'situation': situation,
      'card_fields': fields,
    };
    final damaged = damagedBuilding;
    if (damaged != null) {
      // release v2 rules
      result['damaged'] = damaged.hasMatch(text);
      result['behavior'] = behavior?.hasMatch(text) ?? false;
      result['drill'] = drillAsked?.hasMatch(text) ?? false;
      result['hazards'] = [
        for (final (name, pattern) in hazards)
          if (pattern.hasMatch(text)) name,
      ];
      final asksWhatToDo = result['behavior'] == true || result['emergency'] == true;
      result['card_only'] = cardOnly && !asksWhatToDo;
      if (asksWhatToDo) {
        // "eve girmek tehlikeli mi": the province's faults and history are not the answer
        result['card_fields'] = [
          for (final (pattern, names, only) in cardTopics)
            if (!only && pattern.hasMatch(text)) ...names,
        ];
      }
    }
    return result;
  }
}

/// The province a question is about, from the pack's gazetteer (provinces, aliases, districts).
class OfflinePlaces {
  OfflinePlaces(Map<String, dynamic> gazetteer, this.rules) {
    for (final name in (gazetteer['provinces'] as List).cast<String>()) {
      provinces[fold(name)] = name;
    }
    for (final entry in (gazetteer['aliases'] as Map<String, dynamic>).entries) {
      provinces[fold(entry.key)] = entry.value as String;
    }
    for (final entry in (gazetteer['districts'] as Map<String, dynamic>).entries) {
      for (final name in (entry.value as List).cast<String>()) {
        if (name != 'Merkez') districts.putIfAbsent(fold(name), () => []).add(entry.key);
      }
    }
    commonWords.addAll((gazetteer['commonWords'] as List).cast<String>().map(fold));
  }

  final OfflineRules rules;
  final Map<String, String> provinces = {};
  final Map<String, List<String>> districts = {};
  final Set<String> commonWords = {};

  (String, List<String>)? lookup(String word) {
    final cut = word.indexOf(RegExp("['’]"));
    final first = cut < 0 ? word : word.substring(0, cut);
    final stem = fold(first);
    final candidates = [stem];
    if (cut < 0 && stem.length > rules.gluedNameMin) {
      for (var end = stem.length - 1; end >= rules.gluedNameMin; end--) {
        if (stem.length - end <= rules.maxEndingChars && rules.caseEnding.hasMatch(stem.substring(end))) {
          candidates.add(stem.substring(0, end));
        }
      }
    }
    final initial = first.isEmpty ? '' : first.substring(0, 1);
    final capitalised = initial != initial.toLowerCase();
    for (final candidate in candidates) {
      if (commonWords.contains(candidate) && !capitalised) continue;
      final province = provinces[candidate];
      if (province != null) return ('province', [province]);
      final owners = districts[candidate];
      if (owners != null) return ('district', owners);
    }
    return null;
  }

  String? detect(String question) {
    final named = <String>[];
    final districtOwners = <List<String>>[];
    for (final match in rules.placeWord.allMatches(composeTurkish(question))) {
      final found = lookup(match[0]!);
      if (found == null) continue;
      final (kind, owners) = found;
      if (kind == 'province') {
        if (!named.contains(owners[0])) named.add(owners[0]);
      } else {
        districtOwners.add(owners);
      }
    }
    for (final owners in districtOwners) {
      final shared = named.where(owners.contains).toList();
      if (shared.isNotEmpty) return shared.first;
      if (owners.length == 1) return owners.first;
    }
    return named.isEmpty ? null : named.first;
  }
}

/// Okapi BM25 with Lucene's idf; each query term counts once.
class _Bm25 {
  _Bm25(List<List<String>> documents, this.k1, double b) : count = documents.length {
    final average = documents.fold<int>(0, (sum, tokens) => sum + tokens.length) / documents.length;
    norms = [for (final tokens in documents) k1 * (1 - b + b * tokens.length / average)];
    for (var index = 0; index < documents.length; index++) {
      final counts = <String, int>{};
      for (final token in documents[index]) {
        counts[token] = (counts[token] ?? 0) + 1;
      }
      counts.forEach((token, tf) => postings.putIfAbsent(token, () => []).add((index, tf)));
    }
  }

  final double k1;
  final int count;
  late final List<double> norms;
  final Map<String, List<(int, int)>> postings = {};

  Float64List scores(List<String> query) {
    final result = Float64List(count);
    for (final term in query.toSet()) {
      final list = postings[term];
      if (list == null) continue;
      final idf = math.log(1 + (count - list.length + 0.5) / (list.length + 0.5));
      for (final (index, tf) in list) {
        result[index] += idf * tf * (k1 + 1) / (tf + norms[index]);
      }
    }
    return result;
  }
}

/// Passage and sentence vectors of the pack (src/edge/embed_pack.py): int8 rows x float32 scale.
class OfflineVectors {
  OfflineVectors._(this.dimension, this.passages, this.passageScales, this.sentences, this.sentenceScales);

  factory OfflineVectors.fromBytes(Uint8List bytes) {
    if (bytes.length < 20 || String.fromCharCodes(bytes.sublist(0, 4)) != 'DEVQ') {
      throw const FormatException('not a DARG vector file');
    }
    final data = ByteData.sublistView(bytes);
    final version = data.getUint32(4, Endian.little);
    if (version != 1) throw FormatException('vector file version $version, expected 1');
    final dimension = data.getUint32(8, Endian.little);
    var offset = 20;
    (Int8List, Float32List) read(int count) {
      final values = Int8List.sublistView(bytes, offset, offset + count * dimension);
      offset += count * dimension;
      final scales = Float32List(count);
      for (var i = 0; i < count; i++) {
        scales[i] = data.getFloat32(offset + 4 * i, Endian.little);
      }
      offset += 4 * count;
      return (values, scales);
    }

    final (passages, passageScales) = read(data.getUint32(12, Endian.little));
    final (sentences, sentenceScales) = read(data.getUint32(16, Endian.little));
    return OfflineVectors._(dimension, passages, passageScales, sentences, sentenceScales);
  }

  final int dimension;
  final Int8List passages, sentences;
  final Float32List passageScales, sentenceScales;

  int get passageCount => passageScales.length;

  static double _dot(Int8List rows, int row, int dimension, double scale, Float32List vector) {
    var sum = 0.0;
    final base = row * dimension;
    for (var i = 0; i < dimension; i++) {
      sum += rows[base + i] * vector[i];
    }
    return sum * scale;
  }

  double passage(int row, Float32List vector) => _dot(passages, row, dimension, passageScales[row], vector);

  double sentence(int row, Float32List vector) => _dot(sentences, row, dimension, sentenceScales[row], vector);

  double sentencePair(int a, int b) {
    var sum = 0;
    for (var i = 0; i < dimension; i++) {
      sum += sentences[a * dimension + i] * sentences[b * dimension + i];
    }
    return sum * sentenceScales[a] * sentenceScales[b];
  }
}

class OfflineAssistant {
  OfflineAssistant({
    required this.pack,
    required this.vectors,
    required this.encoder,
    required this.tokenizer,
    required Map<String, dynamic> spec,
    this.cardVectors,
    this.reranker,
  }) : texts = (spec['texts'] as Map<String, dynamic>).cast<String, String>(),
       config = spec['config'] as Map<String, dynamic>,
       rules = OfflineRules.fromJson(spec['rules'] as Map<String, dynamic>) {
    passages = (pack['passages'] as List).cast<Map<String, dynamic>>();
    sentences = (pack['sentences'] as List).cast<Map<String, dynamic>>();
    documents = (pack['documents'] as List).cast<Map<String, dynamic>>();
    for (final card in (pack['cards'] as List).cast<Map<String, dynamic>>()) {
      cards[card['province'] as String] = card;
    }
    _places = OfflinePlaces(pack['gazetteer'] as Map<String, dynamic>, rules);
    _bm25 = _Bm25(
      [for (final passage in passages) lexicalTokens(passage['text'] as String)],
      _number('bm25K1'),
      _number('bm25B'),
    );
    for (var index = 0; index < sentences.length; index++) {
      if (sentences[index]['shown'] == true) {
        sentencesOf.putIfAbsent(sentences[index]['passage'] as int, () => []).add(index);
      }
    }
    kinds = [for (final sentence in sentences) sentence['kind'] as String?];
    hazardOf = [for (final passage in passages) passage['hazard'] as String?];
    answerCards = ((pack['answerCards'] as List?) ?? const []).cast<Map<String, dynamic>>();
    for (var card = 0; card < answerCards.length; card++) {
      cardRows.addAll(List.filled((answerCards[card]['questions'] as List).length, card));
      final text = [
        answerCards[card]['title'] as String,
        ...(answerCards[card]['questions'] as List).cast<String>(),
        for (final index in (answerCards[card]['sentences'] as List).cast<int>()) sentences[index]['text'] as String,
      ].join(' ');
      cardWords.add(lexicalTokens(text).toSet());
    }
  }

  final Map<String, dynamic> pack;
  final OfflineVectors vectors;
  final E5Encoder encoder;
  final UnigramTokenizer tokenizer;
  final Map<String, String> texts;
  final Map<String, dynamic> config;
  final OfflineRules rules;
  late final List<Map<String, dynamic>> passages, sentences, documents;
  final Map<String, Map<String, dynamic>> cards = {};
  late final OfflinePlaces _places;
  late final _Bm25 _bm25;
  final Map<int, List<int>> sentencesOf = {};
  final OfflineVectors? cardVectors; // one row per way of asking a ready answer card (cards.bin)
  final E5Encoder? reranker; // cross-encoder ordering the candidate sentences (reranker.bin)
  late final List<String?> kinds, hazardOf;
  late final List<Map<String, dynamic>> answerCards;
  final List<int> cardRows = [];
  final List<Set<String>> cardWords = [];

  double _number(String key) => (config[key] as num).toDouble();

  double _option(String key, double fallback) => (config[key] as num?)?.toDouble() ?? fallback;

  Set<String> allowedHazards(Map<String, Object?> flags) => {
    ...rules.alwaysHazards,
    ...((flags['hazards'] as List?) ?? const []).cast<String>(),
  };

  Float32List embed(String question) =>
      encoder.encodeIds(tokenizer.encode('query: $question', maxTokens: queryMaxTokens));

  Float64List rankPassages(String question, Float64List cosines, String? situation, [Map<String, Object?>? flags]) {
    final scores = Float64List.fromList(cosines);
    final bm = _bm25.scores(lexicalTokens(question));
    final best = bm.fold<double>(0, math.max);
    if (best > 0) {
      for (var i = 0; i < scores.length; i++) {
        scores[i] += _number('bm25Weight') * bm[i] / best;
      }
    }
    final conflicting = situation == null ? null : rules.conflicts[situation];
    if (conflicting != null) {
      for (var i = 0; i < scores.length; i++) {
        if (conflicting.contains(passages[i]['situation'])) scores[i] -= _number('situationPenalty');
      }
    }
    // A passage about another hazard than the question's (flood, fire... advice next to the earthquake advice).
    if (flags != null && flags.containsKey('hazards')) {
      final allowed = allowedHazards(flags);
      for (var i = 0; i < scores.length; i++) {
        final hazard = hazardOf[i];
        if (hazard != null && !allowed.contains(hazard)) scores[i] = _excluded;
      }
    }
    return scores;
  }

  /// The ready answer card asked for: the closest way of asking, if close enough and clearly closer than the other
  /// cards; never a card for another situation or hazard than the question's.
  /// The question's words (BM25 terms) that few passages have: the ones a ready answer must share.
  Set<String> rareWords(String question) {
    final limit = _option('cardWordShare', 1.0) * _bm25.count;
    return {
      for (final token in lexicalTokens(question))
        if (!rules.questionWords.contains(token) && (_bm25.postings[token]?.length ?? 0) <= limit) token,
    };
  }

  (int, double)? matchCard(Float32List vector, Map<String, Object?> flags, [String? question]) {
    final threshold = flags['behavior'] == true ? _option('cardMin', 2.0) : _option('cardMinOther', 2.0);
    final rows = cardVectors;
    if (rows == null || answerCards.isEmpty || threshold > 1.0) return null;
    final best = <int, double>{};
    for (var row = 0; row < cardRows.length; row++) {
      final similarity = rows.passage(row, vector);
      if (similarity > (best[cardRows[row]] ?? -2.0)) best[cardRows[row]] = similarity;
    }
    final situation = flags['situation'] as String?;
    final conflicts = situation == null ? const <String>{} : (rules.conflicts[situation] ?? const <String>{});
    final allowed = allowedHazards(flags);
    final rare = question != null && config.containsKey('cardWordShare') ? rareWords(question) : const <String>{};
    final ranked =
        [
          for (final entry in best.entries)
            if (!conflicts.contains(answerCards[entry.key]['situation']) &&
                allowed.contains((answerCards[entry.key]['hazard'] as String?) ?? 'deprem') &&
                (rare.isEmpty || rare.intersection(cardWords[entry.key]).isNotEmpty))
              (entry.value, entry.key),
        ]..sort((a, b) {
          final byScore = b.$1.compareTo(a.$1);
          return byScore != 0 ? byScore : a.$2.compareTo(b.$2);
        });
    if (ranked.isEmpty || ranked.first.$1 < threshold) return null;
    if (ranked.length > 1 && ranked[0].$1 - ranked[1].$1 < _option('cardMargin', 0.0)) return null;
    return (ranked.first.$2, ranked.first.$1);
  }

  /// The reranker's score for the question and "section: sentence" (the section names the situation).
  double rerankScore(String question, int index) {
    final limit = (config['rerankMaxTokens'] as num?)?.toInt() ?? 160;
    final sentence = sentences[index];
    final header = passages[sentence['passage'] as int]['header'] as String;
    final section = header.isEmpty ? '' : header.split('›').last.trim();
    final text = section.isEmpty ? sentence['text'] as String : '$section: ${sentence['text']}';
    return reranker!.scoreIds(tokenizer.encodePair(question, text, maxTokens: limit));
  }

  (List<int>, double) selectSentences(
    Float32List vector,
    Float64List passageScores, [
    Map<String, Object?>? flags,
    String? question,
  ]) {
    final given = flags ?? const <String, Object?>{};
    final behavior = given['behavior'] == true;
    final hideDrill = given.containsKey('drill') && given['drill'] != true;
    final actBonus = _option('actBonus', 0.0), genericPenalty = _option('genericPenalty', 0.0);
    final order = List<int>.generate(passageScores.length, (i) => i)
      ..sort((a, b) {
        final byScore = passageScores[b].compareTo(passageScores[a]);
        return byScore != 0 ? byScore : a.compareTo(b);
      });
    final candidates = <(double, int)>[];
    for (final passage in order.take(config['passages'] as int)) {
      if (passageScores[passage] <= _excluded) continue;
      for (final index in sentencesOf[passage] ?? const <int>[]) {
        final kind = kinds[index];
        if (hideDrill && kind == 'drill') continue;
        var score = vectors.sentence(index, vector) + _number('passageWeight') * passageScores[passage];
        if (kind == 'generic') {
          score -= genericPenalty;
        } else if (kind == 'act' && behavior) {
          score += actBonus;
        }
        candidates.add((score, index));
      }
    }
    if (candidates.isEmpty) return (<int>[], 0.0);
    candidates.sort((a, b) {
      final byScore = b.$1.compareTo(a.$1);
      return byScore != 0 ? byScore : a.$2.compareTo(b.$2);
    });
    final best = candidates.first.$1;
    if (best < _number('minScore')) return (<int>[], best);
    final reading = (config['rerankCandidates'] as num?)?.toInt() ?? 0;
    if (reranker != null && reading > 0 && question != null) {
      // The reranker reads the best few and orders them; it shows a fixed number (no score margin).
      final ordered = [for (final (_, index) in candidates.take(reading)) (rerankScore(question, index), index)]
        ..sort((a, b) {
          final byScore = b.$1.compareTo(a.$1);
          return byScore != 0 ? byScore : a.$2.compareTo(b.$2);
        });
      return (_pick(ordered, (config['rerankShow'] as num?)?.toInt() ?? 3, null), best);
    }
    return (_pick(candidates, config['maxSentences'] as int, best - _number('margin')), best);
  }

  /// The first sentences of a ranking within the limits: count, characters, a floor score, no repeats.
  List<int> _pick(List<(double, int)> ranked, int count, double? floor) {
    final chosen = <int>[];
    var length = 0;
    for (final (score, index) in ranked) {
      if ((floor != null && score < floor) || chosen.length == count) break;
      final text = sentences[index]['text'] as String;
      if (chosen.isNotEmpty && length + text.runes.length > (config['maxChars'] as int)) continue;
      if (chosen.any((other) => _repeats(index, other))) continue;
      chosen.add(index);
      length += text.runes.length;
    }
    return chosen;
  }

  /// A sentence already shown: close in meaning, or another document's wording of it (the guides reuse each
  /// other's text, and this model puts such copies further apart than the redundancy cosine).
  bool _repeats(int index, int other) {
    if (vectors.sentencePair(index, other) > _number('redundancy')) return true;
    final words = lexicalTokens(sentences[index]['text'] as String).toSet();
    final shown = lexicalTokens(sentences[other]['text'] as String).toSet();
    final union = words.union(shown).length;
    return union > 0 && words.intersection(shown).length >= _number('redundancyWords') * union;
  }

  List<int> orderSentences(List<int> chosen) {
    final passageOrder = <int>[];
    for (final index in chosen) {
      final passage = sentences[index]['passage'] as int;
      if (!passageOrder.contains(passage)) passageOrder.add(passage);
    }
    int key(int index) => passageOrder.indexOf(sentences[index]['passage'] as int);
    return [...chosen]..sort((a, b) {
      final byPassage = key(a).compareTo(key(b));
      return byPassage != 0 ? byPassage : a.compareTo(b);
    });
  }

  /// Same keys as the Python reference: kind (answer | no_answer | off_topic), sentences [{text, sources}],
  /// sources [{number, kind, source, page, title, documentId, firstPage}], notes, flags, province.
  Map<String, Object?> answer(String question) {
    final searched = rules.normalize(question); // spoken forms written out; places are read from the question
    final flags = rules.flags(searched);
    final vector = embed(searched);
    final cosines = Float64List(vectors.passageCount);
    var bestCosine = double.negativeInfinity;
    for (var i = 0; i < cosines.length; i++) {
      cosines[i] = vectors.passage(i, vector);
      if (cosines[i] > bestCosine) bestCosine = cosines[i];
    }
    final province = _places.detect(question);
    final result = <String, Object?>{
      'question': question,
      'flags': flags,
      'province': province,
      'best_cosine': bestCosine,
      'best_score': 0.0,
      'notes': <String>[],
      'sources': <Map<String, Object?>>[],
      'card': null,
    };
    // An emergency is never refused as off topic ("kolum kırıldı" has no earthquake word but needs 112).
    // Nor is a question about entering a (damaged) building ("Antakya'da eve girmek tehlikeli mi").
    if (flags['topic_word'] != true &&
        flags['emergency'] != true &&
        flags['damaged'] != true &&
        bestCosine < _number('offTopicCosine')) {
      return {
        ...result,
        'kind': 'off_topic',
        'sentences': [
          {'text': texts['offTopic'], 'sources': <int>[]},
        ],
      };
    }
    final out = <Map<String, Object?>>[];
    final sources = <Map<String, Object?>>[];
    final notes = <String>[];
    if (flags['emergency'] == true) out.add({'text': texts['call112'], 'sources': <int>[]});
    if (flags['damaged'] == true) out.add({'text': texts['damaged'], 'sources': <int>[]});
    if (flags['prediction'] == true) out.add({'text': texts['prediction'], 'sources': <int>[]});
    if (flags['own_building'] == true) out.add({'text': texts['building'], 'sources': <int>[]});

    final List<int> chosen;
    final double best;
    // A question about a named province's history or risks: its card's lines only (or the note that the pack has no
    // plan for it), no ready answer card and no guide sentences.
    final cardOnly = province != null && flags['card_only'] == true;
    final matched = cardOnly ? null : matchCard(vector, flags, searched);
    if (cardOnly) {
      chosen = const <int>[];
      best = 0.0;
    } else if (matched != null) {
      // a ready answer: its sentences in the card's order
      chosen = (answerCards[matched.$1]['sentences'] as List).cast<int>();
      best = matched.$2;
      result['card'] = answerCards[matched.$1]['id'];
    } else {
      final passageScores = rankPassages(searched, cosines, flags['situation'] as String?, flags);
      final (picked, score) = selectSentences(vector, passageScores, flags, searched);
      chosen = orderSentences(picked);
      best = score;
    }
    final passageSource = <int, int>{};
    for (final index in chosen) {
      final passage = sentences[index]['passage'] as int;
      if (!passageSource.containsKey(passage)) {
        final record = passages[passage];
        final document = documents[record['doc'] as int];
        final start = record['pageStart'], end = record['pageEnd'];
        sources.add({
          'number': sources.length + 1,
          'kind': 'afad',
          'source': document['file'],
          'page': start == end ? 'Sayfa $start' : 'Sayfa $start-$end',
          'title': document['title'],
          'documentId': document['id'],
          'firstPage': start,
          'passage': passage,
        });
        passageSource[passage] = sources.length;
      }
      out.add({
        'text': sentences[index]['text'],
        'sources': [passageSource[passage]!],
        'sentence': index,
      });
    }

    final fields = (flags['card_fields'] as List).cast<String>();
    if (province != null && fields.isNotEmpty) {
      final card = cards[province];
      if (card == null) {
        notes.add(texts['noCard']!.replaceAll('{province}', province));
      } else {
        final cardFields = card['fields'] as Map<String, dynamic>;
        final lines = [
          for (final name in fields) ...((cardFields[name] as List?) ?? const []).take(rules.cardLinesPerField),
        ];
        for (final item in lines) {
          sources.add({
            'number': sources.length + 1,
            'kind': 'card',
            'source': card['documentTitle'],
            'page': 'Sayfa ${item['page']}',
            'title': card['documentTitle'],
            'documentId': card['document'],
            'firstPage': item['page'],
          });
          out.add({
            'text': item['quote'],
            'sources': [sources.length],
          });
        }
        if (lines.isNotEmpty) {
          final year = '${card['year'] ?? ''}';
          final template = year.isEmpty ? texts['cardNoYear']! : texts['cardYear']!;
          notes.add(template.replaceAll('{title}', card['documentTitle'] as String).replaceAll('{year}', year));
        }
      }
    }
    if (flags['current_info'] == true) notes.add(texts['current']!);

    var kind = 'answer';
    if (sources.isEmpty && flags['prediction'] != true && flags['own_building'] != true && flags['damaged'] != true) {
      out.add({'text': texts['noAnswer'], 'sources': <int>[]});
      kind = 'no_answer';
    }
    return {...result, 'kind': kind, 'best_score': best, 'sentences': out, 'sources': sources, 'notes': notes};
  }
}
