/// E5's Unigram (SentencePiece) tokenizer: the same steps as src/edge/tokenizer.py and Hugging Face.
///
/// 1. character map (NFKC-like) and letter + combining mark compositions, then runs of spaces -> one space;
/// 2. split on whitespace; 3. "▁" in front of every word, split before any "▁" inside a word;
/// 4. per word the segmentation with the highest total piece score (Viterbi over code points); a character without a
///    piece becomes `<unk>`, consecutive `<unk>`s fused; 5. `<s>` ... `</s>`.
library;

const _space = '▁';
final _whitespace = RegExp('[\t\n\x0b\x0c\r \x85\xa0  -     　]+');
final _multipleSpaces = RegExp(' {2,}');

class UnigramTokenizer {
  UnigramTokenizer({
    required this.pieces,
    required this.scores,
    required this.unkScore,
    required this.charMap,
    required this.compositions,
    this.unkId = 3,
    this.bosId = 0,
    this.eosId = 2,
    this.specialCount = 4,
  }) {
    for (var i = specialCount; i < pieces.length; i++) {
      _index[pieces[i]] = i;
      final length = pieces[i].runes.length;
      if (length > _maxPieceChars) _maxPieceChars = length;
    }
  }

  factory UnigramTokenizer.fromJson(Map<String, dynamic> json) => UnigramTokenizer(
    pieces: (json['pieces'] as List).cast<String>(),
    scores: [for (final s in json['scores'] as List) (s as num).toDouble()],
    unkScore: (json['unkScore'] as num).toDouble(),
    charMap: {
      for (final entry in (json['charMap'] as Map<String, dynamic>).entries)
        int.parse(entry.key): entry.value as String,
    },
    compositions: {
      for (final item in json['compositions'] as List)
        _pair((item as List)[0] as int, item[1] as int): item[2] as String,
    },
    unkId: json['unkId'] as int,
    bosId: json['bosId'] as int,
    eosId: json['eosId'] as int,
    specialCount: json['specialCount'] as int,
  );

  final List<String> pieces;
  final List<double> scores;
  final double unkScore;
  final Map<int, String> charMap;
  final Map<int, String> compositions;
  final int unkId, bosId, eosId, specialCount;
  final Map<String, int> _index = {};
  int _maxPieceChars = 1;

  static int _pair(int base, int mark) => base * 0x110000 + mark;

  String normalize(String text) {
    final points = text.runes.toList();
    final out = StringBuffer();
    var i = 0;
    while (i < points.length) {
      if (i + 1 < points.length && points[i + 1] >= 0x300 && points[i + 1] < 0x370) {
        final composed = compositions[_pair(points[i], points[i + 1])];
        if (composed != null) {
          out.write(composed);
          i += 2;
          continue;
        }
      }
      out.write(charMap[points[i]] ?? String.fromCharCode(points[i]));
      i++;
    }
    return out.toString().replaceAll(_multipleSpaces, ' ');
  }

  List<String> words(String text) {
    final result = <String>[];
    for (var word in normalize(text).split(_whitespace)) {
      if (word.isEmpty) continue;
      if (!word.startsWith(_space)) word = '$_space$word';
      var start = 0;
      for (var i = 1; i < word.length; i++) {
        if (word[i] == _space) {
          result.add(word.substring(start, i));
          start = i;
        }
      }
      result.add(word.substring(start));
    }
    return result;
  }

  /// Viterbi over code points; on equal scores the longer last piece wins (as in Hugging Face's lattice).
  List<int> segment(String word) {
    final points = word.runes.toList();
    final n = points.length;
    final best = List<double>.filled(n + 1, double.negativeInfinity)..[0] = 0;
    final backStart = List<int>.filled(n + 1, 0);
    final backPiece = List<int>.filled(n + 1, -1);
    for (var end = 1; end <= n; end++) {
      final first = end - _maxPieceChars < 0 ? 0 : end - _maxPieceChars;
      for (var start = first; start < end; start++) {
        if (best[start] == double.negativeInfinity) continue;
        var piece = _index[String.fromCharCodes(points, start, end)];
        double score;
        if (piece != null) {
          score = best[start] + scores[piece];
        } else if (end - start == 1) {
          score = best[start] + unkScore;
          piece = unkId;
        } else {
          continue;
        }
        if (score > best[end]) {
          best[end] = score;
          backStart[end] = start;
          backPiece[end] = piece;
        }
      }
    }
    final ids = <int>[];
    for (var position = n; position > 0; position = backStart[position]) {
      ids.add(backPiece[position]);
    }
    final fused = <int>[];
    for (final piece in ids.reversed) {
      if (!(piece == unkId && fused.isNotEmpty && fused.last == unkId)) fused.add(piece);
    }
    return fused;
  }

  List<int> pieceIds(String text) => [for (final word in words(text)) ...segment(word)];

  List<int> encode(String text, {int maxTokens = 128}) {
    final ids = pieceIds(text);
    return [bosId, ...ids.take(maxTokens - 2), eosId];
  }

  /// <s> first </s></s> second </s> (the sentence-pair form of XLM-R models); too long: the longer side is cut from
  /// its end, one piece at a time.
  List<int> encodePair(String first, String second, {int maxTokens = 160}) {
    final a = pieceIds(first), b = pieceIds(second);
    while (a.length + b.length + 4 > maxTokens) {
      if (a.length > b.length) {
        a.removeLast();
      } else {
        b.removeLast();
      }
    }
    return [bosId, ...a, eosId, eosId, ...b, eosId];
  }
}
