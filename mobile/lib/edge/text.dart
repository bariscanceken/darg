/// Text helpers of the offline assistant: the question side of src/edge/text.py, step for step.
///
/// tests: mobile/test/edge_test.dart compares these with fixtures written by the Python side.
library;

const _compose = {
  'ç': 'ç', 'Ç': 'Ç', 'ş': 'ş', 'Ş': 'Ş', //
  'ğ': 'ğ', 'Ğ': 'Ğ', 'ö': 'ö', 'Ö': 'Ö', //
  'ü': 'ü', 'Ü': 'Ü', 'İ': 'İ', 'i̇': 'i', //
  'â': 'â', 'î': 'î', 'û': 'û', 'Â': 'Â', 'Î': 'Î', 'Û': 'Û',
};
final _composeRe = RegExp('[cCsSgGoOuUIiaA][̧̆̈̇̂]');

/// Turkish letters typed as letter + combining mark become the usual single letters (the phone has no NFC).
String composeTurkish(String text) => text.replaceAllMapped(_composeRe, (m) => _compose[m[0]!] ?? m[0]!);

/// Lowercase with the Turkish dotted/dotless i.
String turkishLower(String text) => text.replaceAll('I', 'ı').replaceAll('İ', 'i').toLowerCase();

const _foldFrom = 'çğıöşüâîû';
const _foldTo = 'cgiosuaiu';

/// Lowercase without Turkish letters: "Sağlık" -> "saglik" (people often type without them).
String fold(String text) {
  final lower = turkishLower(text);
  final out = StringBuffer();
  for (final rune in lower.runes) {
    final char = String.fromCharCode(rune);
    final index = _foldFrom.indexOf(char);
    out.write(index >= 0 ? _foldTo[index] : char);
  }
  return out.toString();
}

final _lexicalRe = RegExp('[a-zçğıöşüâîû0-9]+');
const stemLength = 5;

/// BM25 terms: folded words cut to five letters, so "kullanılır" and "kullanilir" meet.
List<String> lexicalTokens(String text) => [
  for (final match in _lexicalRe.allMatches(fold(text)))
    match[0]!.length > stemLength ? match[0]!.substring(0, stemLength) : match[0]!,
];
