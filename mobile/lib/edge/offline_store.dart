/// The offline assistant on the phone: its pack (GET /cevrimdisi on the DARG server: texts, vectors, the E5 model and
/// its tokenizer, ~50 MB) is downloaded once; when the server cannot be reached, questions are answered on the phone
/// in a background isolate (src/edge/offline_answer.py is the reference of the algorithm).
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path_provider/path_provider.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../models.dart';
import 'encoder.dart';
import 'offline_answer.dart';
import 'tokenizer.dart';

/// What the server offers (GET /cevrimdisi).
class OfflinePackInfo {
  OfflinePackInfo({required this.version, required this.files, required this.description});

  factory OfflinePackInfo.fromApi(Map<String, dynamic> json) => OfflinePackInfo(
    version: json['surum'] as String,
    description: json['aciklama'] as String? ?? '',
    files: [for (final file in json['dosyalar'] as List) (name: file['ad'] as String, size: file['boyut'] as int)],
  );

  final String version;
  final String description;
  final List<({String name, int size})> files;

  int get totalBytes => files.fold(0, (sum, file) => sum + file.size);
}

/// Loads the installed pack from [dir] (manifest.json, pack.json, vectors.bin, cards.bin if the release has ready
/// answer cards, e5.bin, tokenizer.json).
OfflineAssistant loadOfflineAssistant(String dir) {
  Map<String, dynamic> json(String name) => jsonDecode(File('$dir/$name').readAsStringSync()) as Map<String, dynamic>;
  final manifest = json('manifest.json');
  return OfflineAssistant(
    pack: json('pack.json'),
    vectors: OfflineVectors.fromBytes(File('$dir/vectors.bin').readAsBytesSync()),
    reranker: File('$dir/reranker.bin').existsSync()
        ? E5Encoder.fromBytes(File('$dir/reranker.bin').readAsBytesSync())
        : null,
    cardVectors: File('$dir/cards.bin').existsSync()
        ? OfflineVectors.fromBytes(File('$dir/cards.bin').readAsBytesSync())
        : null,
    encoder: E5Encoder.fromBytes(File('$dir/e5.bin').readAsBytesSync()),
    tokenizer: UnigramTokenizer.fromJson(json('tokenizer.json')),
    spec: manifest['spec'] as Map<String, dynamic>,
  );
}

/// The answer of OfflineAssistant.answer as a chat message, marked offline.
ChatMessage offlineMessage(Map<String, Object?> result) {
  final sentences = [
    for (final s in (result['sentences'] as List).cast<Map>())
      Sentence(text: s['text'] as String, sources: (s['sources'] as List).cast<int>()),
  ];
  final sources = [
    for (final s in (result['sources'] as List).cast<Map>())
      SourceRef(
        number: s['number'] as int,
        kind: s['kind'] == 'card' ? SourceKind.card : SourceKind.afad,
        source: s['source'] as String,
        page: s['page'] as String?,
        title: s['title'] as String?,
        documentId: s['documentId'] as String?,
        firstPage: s['firstPage'] as int?,
        section: s['section'] as String?,
        sectionTitle: s['sectionTitle'] as String?,
      ),
  ];
  final notes = (result['notes'] as List).cast<String>();
  return ChatMessage.assistant(
    text: [...sentences.map((s) => s.text), ...notes].join('\n'),
    sentences: sentences,
    sources: sources,
    offline: true,
    notes: notes,
  );
}

class OfflineStore extends ChangeNotifier {
  OfflineStore(this._prefs, this._serverUrl, this._dir);

  static late OfflineStore instance;
  static const _installedKey = 'offline_pack_v1';
  static const _idleTimeout = Duration(minutes: 5); // then the isolate (and its ~150 MB) is released

  final SharedPreferences _prefs;
  final String Function() _serverUrl;
  final Directory? _dir; // null on the web
  double? progress; // 0..1 while downloading
  Future<_Engine>? _engine;
  Timer? _idle;

  static Future<OfflineStore> open(SharedPreferences prefs, String Function() serverUrl) async {
    Directory? dir;
    if (!kIsWeb) {
      dir = Directory('${(await getApplicationDocumentsDirectory()).path}/offline');
      await dir.create(recursive: true);
    }
    return OfflineStore(prefs, serverUrl, dir);
  }

  bool get canInstall => _dir != null;

  /// The installed pack (saved manifest), or null.
  OfflinePackInfo? get installed {
    final raw = _prefs.getString(_installedKey);
    if (raw == null || _dir == null) return null;
    try {
      return OfflinePackInfo.fromApi(jsonDecode(raw) as Map<String, dynamic>);
    } catch (_) {
      return null;
    }
  }

  bool get isInstalled => installed != null;

  Uri _uri(String path) => Uri.parse('${_serverUrl().replaceAll(RegExp(r'/+$'), '')}$path');

  /// The pack the server offers; null without internet.
  Future<OfflinePackInfo?> fetchInfo() async {
    try {
      final response = await http.get(_uri('/cevrimdisi')).timeout(const Duration(seconds: 10));
      if (response.statusCode != 200) return null;
      return OfflinePackInfo.fromApi(jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>);
    } catch (_) {
      return null;
    }
  }

  /// Downloads every file of the server's pack (with progress), then the manifest; throws on failure.
  Future<void> install() async {
    final dir = _dir;
    if (dir == null || progress != null) return;
    progress = 0;
    notifyListeners();
    final client = http.Client();
    try {
      final response = await client.get(_uri('/cevrimdisi')).timeout(const Duration(seconds: 15));
      if (response.statusCode != 200) throw HttpException('HTTP ${response.statusCode}');
      final manifestBody = utf8.decode(response.bodyBytes);
      final info = OfflinePackInfo.fromApi(jsonDecode(manifestBody) as Map<String, dynamic>);
      var received = 0;
      for (final file in info.files) {
        final request = http.Request('GET', _uri('/cevrimdisi/${Uri.encodeComponent(file.name)}'));
        final streamed = await client.send(request).timeout(const Duration(seconds: 30));
        if (streamed.statusCode != 200) throw HttpException('HTTP ${streamed.statusCode}');
        final part = File('${dir.path}/${file.name}.part');
        final sink = part.openWrite();
        var size = 0;
        try {
          await for (final chunk in streamed.stream) {
            sink.add(chunk);
            size += chunk.length;
            received += chunk.length;
            progress = info.totalBytes > 0 ? received / info.totalBytes : 0;
            notifyListeners();
          }
        } finally {
          await sink.close();
        }
        if (size != file.size) throw HttpException('${file.name}: $size of ${file.size} bytes');
        await part.rename('${dir.path}/${file.name}');
      }
      await File('${dir.path}/manifest.json').writeAsString(manifestBody);
      await _prefs.setString(_installedKey, manifestBody);
      await _stopEngine();
    } finally {
      client.close();
      for (final entity in dir.listSync().whereType<File>().where((f) => f.path.endsWith('.part'))) {
        entity.deleteSync();
      }
      progress = null;
      notifyListeners();
    }
  }

  Future<void> remove() async {
    await _stopEngine();
    await _prefs.remove(_installedKey);
    final dir = _dir;
    if (dir != null && await dir.exists()) {
      for (final entity in dir.listSync().whereType<File>()) {
        await entity.delete();
      }
    }
    notifyListeners();
  }

  /// The offline answer, or null when no pack is installed or it cannot be loaded.
  Future<ChatMessage?> answer(String question) async {
    final dir = _dir;
    if (dir == null || !isInstalled) return null;
    _idle?.cancel();
    try {
      final engine = await (_engine ??= _Engine.start(dir.path));
      final result = await engine.ask(question);
      return offlineMessage(result);
    } catch (error) {
      debugPrint('offline answer failed: $error');
      await _stopEngine();
      return null;
    } finally {
      _idle = Timer(_idleTimeout, _stopEngine);
    }
  }

  /// How fast this phone answers offline: loading the pack and model (if not loaded yet) and the time per answer
  /// for a few questions, in seconds (Kütüphane › Çevrimdışı asistan › Hız testi).
  Future<({double load, double average, double longest, int memoryMb})?> speedTest() async {
    final dir = _dir;
    if (dir == null || !isInstalled) return null;
    _idle?.cancel();
    try {
      final watch = Stopwatch()..start();
      final engine = await (_engine ??= _Engine.start(dir.path));
      final load = watch.elapsedMilliseconds / 1000;
      final times = <double>[];
      for (final question in _speedQuestions) {
        watch.reset();
        await engine.ask(question);
        times.add(watch.elapsedMilliseconds / 1000);
      }
      final average = times.reduce((a, b) => a + b) / times.length;
      final memoryMb = ProcessInfo.currentRss ~/ (1024 * 1024); // the whole app, with the loaded models
      debugPrint('offline speed: load ${load}s, answers $times, memory ${memoryMb}MB');
      return (load: load, average: average, longest: times.reduce(math.max), memoryMb: memoryMb);
    } catch (error) {
      debugPrint('offline speed test failed: $error');
      await _stopEngine();
      return null;
    } finally {
      _idle = Timer(_idleTimeout, _stopEngine);
    }
  }

  static const _speedQuestions = [
    'Deprem anında nasıl korunmalıyım?',
    'Afet ve acil durum çantası nerede saklanmalı?',
    'Depremden sonra binanın hasarını kim değerlendirir?',
  ];

  Future<void> _stopEngine() async {
    _idle?.cancel();
    final engine = _engine;
    _engine = null;
    if (engine != null) {
      try {
        (await engine).dispose();
      } catch (_) {}
    }
  }
}

/// A background isolate holding the loaded pack and model.
class _Engine {
  _Engine._(this._isolate, this._inbox);

  final Isolate _isolate;
  final SendPort _inbox;

  static Future<_Engine> start(String dir) async {
    final ready = ReceivePort();
    final isolate = await Isolate.spawn(_work, [ready.sendPort, dir]);
    final first = await ready.first;
    if (first is! SendPort) {
      isolate.kill(priority: Isolate.immediate);
      throw StateError('offline pack could not be loaded: $first');
    }
    return _Engine._(isolate, first);
  }

  Future<Map<String, Object?>> ask(String question) async {
    final reply = ReceivePort();
    _inbox.send([question, reply.sendPort]);
    final result = await reply.first;
    if (result is! Map) throw StateError('$result');
    return result.cast<String, Object?>();
  }

  void dispose() => _isolate.kill(priority: Isolate.immediate);
}

Future<void> _work(List<Object> args) async {
  final ready = args[0] as SendPort;
  final OfflineAssistant assistant;
  try {
    assistant = loadOfflineAssistant(args[1] as String);
  } catch (error) {
    ready.send('$error');
    return;
  }
  final inbox = ReceivePort();
  ready.send(inbox.sendPort);
  await for (final message in inbox) {
    final question = (message as List)[0] as String;
    final reply = message[1] as SendPort;
    try {
      reply.send(withSections(assistant.passages, assistant.answer(question)));
    } catch (error) {
      reply.send('$error');
    }
  }
}

// Display only, as the pack's sentence splitter (src/edge/text.py): line-break hyphenation of the PDFs
// ("bak- terinin"; a capital after the hyphen is a real one) and control characters of broken fonts.
final _hyphenation = RegExp(r'(?<=[a-zçğıöşüâîû])[-­]\s+(?=[a-zçğıöşüâîû])');
final _control = RegExp(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]');

/// The answer with the text of each AFAD source's section (its pack passage), so the chat can show the section
/// without internet. Only the app adds these keys; the answer itself stays the reference's (parity).
Map<String, Object?> withSections(List<Map<String, dynamic>> passages, Map<String, Object?> result) {
  for (final source in (result['sources'] as List).cast<Map<String, Object?>>()) {
    final passage = source['passage'];
    if (passage is! int || passage < 0 || passage >= passages.length) continue;
    final record = passages[passage];
    final header = record['header'] as String? ?? '';
    var text = record['text'] as String;
    if (header.isNotEmpty && text.startsWith(header)) text = text.substring(header.length);
    source['section'] = text.replaceAll(_hyphenation, '').replaceAll(_control, ' ').trim();
    final path = header.split('›').skip(1).map((part) => part.trim()).where((part) => part.isNotEmpty);
    if (path.isNotEmpty) source['sectionTitle'] = path.join(' › ');
  }
  return result;
}
