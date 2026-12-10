/// The phone's offline assistant against the Python reference (src/edge).
///
/// The fixture file (`python -m src.edge.fixtures`) holds what Python computes for text helpers, a small tokenizer
/// cut from E5's vocabulary (equal to Hugging Face's), a tiny model in the phone's file format and the answer rules.
/// When the offline pack has been built on this machine (data/edge/release_v2 and
/// `python -m src.edge.evaluate_edge parity`), the whole pipeline is also compared on the development questions.
library;

import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:darg/edge/encoder.dart';
import 'package:darg/edge/offline_answer.dart';
import 'package:darg/edge/offline_store.dart';
import 'package:darg/edge/text.dart';
import 'package:darg/edge/tokenizer.dart';
import 'package:darg/models.dart';
import 'package:darg/theme.dart';
import 'package:darg/widgets/message_view.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

List<Map<String, dynamic>> _items(Object? list) => (list as List).cast<Map<String, dynamic>>();

void main() {
  final fixture = jsonDecode(File('test/fixtures/edge_fixtures.json').readAsStringSync()) as Map<String, dynamic>;

  test('text helpers equal Python', () {
    for (final item in _items(fixture['text'])) {
      final text = item['text'] as String;
      expect(composeTurkish(text), item['composed'], reason: text);
      expect(fold(text), item['folded'], reason: text);
      expect(lexicalTokens(text), item['lexical'], reason: text);
    }
  });

  test('tokenizer equals Python and Hugging Face', () {
    final tokenizer = UnigramTokenizer.fromJson(fixture['tokenizer'] as Map<String, dynamic>);
    for (final item in _items(fixture['tokenizerCases'])) {
      final text = item['text'] as String;
      expect(tokenizer.words(text), item['words'], reason: text);
      expect(tokenizer.encode(text, maxTokens: item['maxTokens'] as int), item['ids'], reason: text);
    }
  });

  test('encoder equals the numpy reference', () {
    final data = fixture['encoder'] as Map<String, dynamic>;
    final encoder = E5Encoder.fromBytes(base64Decode(data['model'] as String));
    final sequences = (data['sequences'] as List).cast<List>();
    final vectors = (data['vectors'] as List).cast<List>();
    for (var i = 0; i < sequences.length; i++) {
      final got = encoder.encodeIds(sequences[i].cast<int>());
      final expected = vectors[i].cast<num>();
      expect(got.length, expected.length);
      for (var j = 0; j < got.length; j++) {
        expect(got[j], closeTo(expected[j], 1e-5), reason: 'sequence $i, dimension $j');
      }
    }
  });

  test('reranker (score head, file version 2) equals the numpy reference', () {
    final data = fixture['reranker'] as Map<String, dynamic>;
    final reranker = E5Encoder.fromBytes(base64Decode(data['model'] as String));
    final sequences = (data['sequences'] as List).cast<List>();
    final scores = (data['scores'] as List).cast<num>();
    for (var i = 0; i < sequences.length; i++) {
      expect(reranker.scoreIds(sequences[i].cast<int>()), closeTo(scores[i], 1e-5), reason: 'sequence $i');
    }
  });

  test('sentence pairs are tokenised like Python', () {
    final tokenizer = UnigramTokenizer.fromJson(fixture['tokenizer'] as Map<String, dynamic>);
    for (final item in _items(fixture['pairs'])) {
      expect(
        tokenizer.encodePair(item['first'] as String, item['second'] as String, maxTokens: item['maxTokens'] as int),
        (item['ids'] as List).cast<int>(),
        reason: '${item['first']} | ${item['second']}',
      );
    }
  });

  test('rules and places equal Python', () {
    final spec = fixture['spec'] as Map<String, dynamic>;
    final rules = OfflineRules.fromJson(spec['rules'] as Map<String, dynamic>);
    final places = OfflinePlaces(fixture['gazetteer'] as Map<String, dynamic>, rules);
    for (final item in _items(fixture['rules'])) {
      final question = item['question'] as String;
      expect(rules.flags(question), item['flags'], reason: question);
      expect(places.detect(question), item['province'], reason: question);
      expect(rules.normalize(question), item['normalized'], reason: question);
    }
  });

  testWidgets('an offline answer is marked, keeps its sources and notes, and tags no fixed line', (tester) async {
    final message = offlineMessage({
      'kind': 'answer',
      'sentences': [
        {'text': "Acil bir durumdaysanız önce hemen 112 Acil Çağrı Merkezi'ni arayın.", 'sources': <int>[]},
        {
          'text': 'Çök, kapan ve tutun hareketini yapın.',
          'sources': [1],
          'sentence': 7,
        },
        {
          'text': 'Toplanma alanları parklar ve okul bahçeleridir.',
          'sources': [2],
        },
      ],
      'sources': [
        {
          'number': 1,
          'kind': 'afad',
          'source': 'ilk72saat.pdf',
          'page': 'Sayfa 3',
          'title': 'Afetlerde İlk 72 Saat',
          'documentId': 'doc1',
          'firstPage': 3,
          'passage': 0,
          'section': 'Deprem anında masanın altına girin.',
          'sectionTitle': 'Deprem Anında',
        },
        {
          'number': 2,
          'kind': 'card',
          'source': 'Hatay İl Afet Risk Azaltma Planı',
          'page': 'Sayfa 12',
          'title': 'Hatay İl Afet Risk Azaltma Planı',
          'documentId': 'hatay',
          'firstPage': 12,
        },
      ],
      'notes': ['Bu satırlar Hatay İl Afet Risk Azaltma Planı (2021) belgesinden.'],
    });
    expect(message.offline, isTrue);
    expect(message.sources.map((s) => s.kind), [SourceKind.afad, SourceKind.card]);
    expect(message.sources.map((s) => s.sectionTitle), ['Deprem Anında', null]);
    expect(ChatMessage.fromJson(message.toJson()).notes, message.notes); // survives saving the conversation
    expect(ChatMessage.fromJson(message.toJson()).sources.first.section, message.sources.first.section);
    await tester.pumpWidget(
      MaterialApp(
        theme: buildTheme(Brightness.light),
        home: Scaffold(
          body: SingleChildScrollView(
            child: AssistantMessage(message: message, onRate: (_) {}),
          ),
        ),
      ),
    );
    expect(find.textContaining('Çevrimdışı cevap'), findsOneWidget);
    expect(find.textContaining('(2021) belgesinden'), findsOneWidget);
    expect(find.textContaining('genel bilgi'), findsNothing);
  });

  test("an AFAD source gets its section's text from the pack, cleaned for reading", () {
    final passages = [
      {
        'header': 'Afetlerde İlk 72 Saat › Deprem Anında › Bina İçinde',
        'text':
            'Afetlerde İlk 72 Saat › Deprem Anında › Bina İçinde\nSağlam bir masanın altına gi- rin.\x18 '
            'Kuzey- Kuzeydoğu yönünde.',
      },
    ];
    final result = withSections(passages, {
      'sources': [
        {'number': 1, 'kind': 'afad', 'passage': 0},
        {'number': 2, 'kind': 'card'},
        {'number': 3, 'kind': 'afad', 'passage': 9}, // not in the pack: left alone
      ],
    });
    final sources = (result['sources'] as List).cast<Map<String, Object?>>();
    expect(sources[0]['section'], 'Sağlam bir masanın altına girin.  Kuzey- Kuzeydoğu yönünde.');
    expect(sources[0]['sectionTitle'], 'Deprem Anında › Bina İçinde');
    expect(sources[1].containsKey('section'), isFalse);
    expect(sources[2].containsKey('section'), isFalse);
  });

  final release = Directory('../data/edge/release_v2');
  final parity = File('../data/edge/eval/parity_answers.json');
  final built = File('${release.path}/manifest.json').existsSync() && parity.existsSync();
  test(
    'the built pack answers like the Python reference',
    () {
      final assistant = loadOfflineAssistant(release.path);
      for (final item in _items((jsonDecode(parity.readAsStringSync()) as Map<String, dynamic>)['answers'])) {
        final question = item['question'] as String;
        final vector = assistant.embed(question);
        final expected = (item['vector'] as List).cast<num>();
        var worst = 0.0;
        for (var i = 0; i < vector.length; i++) {
          worst = math.max(worst, (vector[i] - expected[i]).abs());
        }
        expect(worst, lessThan(1e-4), reason: question);
        final answer = assistant.answer(question);
        expect(answer['kind'], item['kind'], reason: question);
        expect(answer['province'], item['province'], reason: question);
        expect(answer['flags'], item['flags'], reason: question);
        expect([for (final s in (answer['sentences'] as List).cast<Map>()) s['text']], item['texts'], reason: question);
        expect(answer['notes'], item['notes'], reason: question);
        expect(answer['best_score'] as double, closeTo(item['best_score'] as num, 2e-4), reason: question);
      }
    },
    skip: built ? false : 'offline pack not built here (python -m src.edge.release; evaluate_edge parity)',
    timeout: const Timeout(Duration(minutes: 10)),
  );
}
