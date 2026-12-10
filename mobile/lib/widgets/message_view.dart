import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:url_launcher/url_launcher.dart';

import '../models.dart';
import '../screens/document_viewer_screen.dart';
import '../theme.dart';
import 'vantage.dart';

TextStyle _answerStyle(DargPalette c) =>
    TextStyle(fontSize: 16, height: 1.55, color: c.textSoft, fontWeight: FontWeight.w300);

/// The tag a source gets, as on the web site: an AFAD document is "found" (lime), a web site and a province card
/// (compiled from AFAD plans, not a quote) are quieter.
TagKind tagKindOf(SourceKind? kind) => switch (kind) {
  SourceKind.web => TagKind.web,
  SourceKind.card => TagKind.general,
  _ => TagKind.afad,
};

class UserBubble extends StatelessWidget {
  const UserBubble({super.key, required this.text});
  final String text;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return Align(
      alignment: Alignment.centerRight,
      child: ConstrainedBox(
        constraints: BoxConstraints(maxWidth: MediaQuery.sizeOf(context).width * 0.8),
        child: Container(
          margin: const EdgeInsets.only(left: 40, top: 10, bottom: 10),
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
          decoration: BoxDecoration(color: c.surfaceHigh, borderRadius: BorderRadius.circular(kRadius)),
          child: SelectableText(text, style: TextStyle(fontSize: 16, height: 1.4, color: c.text)),
        ),
      ),
    );
  }
}

/// An answer: its sentences beside a hairline, each one ending on the tag of what it rests on, then the sources.
class AssistantMessage extends StatelessWidget {
  const AssistantMessage({super.key, required this.message, required this.onRate, this.onRetry});

  final ChatMessage message;
  final void Function(Rating rating) onRate;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    if (message.isError) return _ErrorNote(text: message.text, onRetry: onRetry);
    final cited = {for (final s in message.sentences) ...s.sources};
    final sources = message.sources.where((s) => cited.contains(s.number)).toList()
      ..sort((a, b) => a.number.compareTo(b.number));
    // Offline answers: a sentence without a source is one of DARG's fixed lines (112, not found), not general
    // knowledge, so it gets no tag.
    final hasGeneral = !message.offline && message.sentences.any((s) => s.sources.isEmpty);
    return Padding(
      padding: const EdgeInsets.only(top: 8, bottom: 4),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            padding: const EdgeInsets.only(left: 16, top: 2, bottom: 2),
            decoration: BoxDecoration(
              border: Border(left: BorderSide(color: c.border)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                if (message.offline) const _OfflineLabel(),
                if (message.sentences.isEmpty)
                  SelectableText(message.text, style: _answerStyle(c))
                else
                  for (final sentence in message.sentences)
                    Padding(
                      padding: const EdgeInsets.only(bottom: 8),
                      child: _SentenceText(sentence: sentence, sources: message.sources, tagGeneral: !message.offline),
                    ),
                if (sources.isNotEmpty) ...[const SizedBox(height: 6), _SourceList(sources: sources)],
                for (final note in message.notes)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Text(note, style: TextStyle(fontSize: 12.5, height: 1.45, color: c.muted)),
                  ),
                if (hasGeneral || sources.any((s) => s.kind == SourceKind.web)) ...[
                  const SizedBox(height: 10),
                  _Legend(general: hasGeneral, web: sources.any((s) => s.kind == SourceKind.web)),
                ],
              ],
            ),
          ),
          const SizedBox(height: 2),
          _Actions(message: message, onRate: onRate),
        ],
      ),
    );
  }
}

class _SentenceText extends StatelessWidget {
  const _SentenceText({required this.sentence, required this.sources, this.tagGeneral = true});
  final Sentence sentence;
  final List<SourceRef> sources;
  final bool tagGeneral;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return Text.rich(
      TextSpan(
        style: _answerStyle(c),
        children: [
          TextSpan(text: sentence.text),
          if (sentence.sources.isEmpty && tagGeneral)
            const WidgetSpan(
              alignment: PlaceholderAlignment.middle,
              child: SourceTag(label: 'genel bilgi', kind: TagKind.general),
            )
          else
            for (final number in sentence.sources)
              WidgetSpan(
                alignment: PlaceholderAlignment.middle,
                child: GestureDetector(
                  onTap: () {
                    final source = sources.where((s) => s.number == number).firstOrNull;
                    if (source != null) showSourceSheet(context, source);
                  },
                  child: SourceTag(
                    label: '$number',
                    kind: tagKindOf(sources.where((s) => s.number == number).firstOrNull?.kind),
                  ),
                ),
              ),
        ],
      ),
    );
  }
}

/// The cited sources as hairline rows; a tap opens the source.
class _SourceList extends StatelessWidget {
  const _SourceList({required this.sources});
  final List<SourceRef> sources;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return DecoratedBox(
      decoration: BoxDecoration(
        border: Border(top: BorderSide(color: c.rule)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (final source in sources)
            InkWell(
              onTap: () => showSourceSheet(context, source),
              child: Container(
                padding: const EdgeInsets.symmetric(vertical: 9),
                decoration: BoxDecoration(
                  border: Border(bottom: BorderSide(color: c.rule)),
                ),
                child: Row(
                  children: [
                    SourceTag(label: '${source.number}', kind: tagKindOf(source.kind), margin: EdgeInsets.zero),
                    const SizedBox(width: 10),
                    Icon(
                      source.kind == SourceKind.web ? Icons.public : Icons.description_outlined,
                      size: 15,
                      color: c.muted,
                    ),
                    const SizedBox(width: 6),
                    Expanded(
                      child: Text(
                        source.displayName,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(fontSize: 13, color: c.textSoft),
                      ),
                    ),
                    if (source.page != null) ...[
                      const SizedBox(width: 8),
                      Text(
                        source.page!.replaceFirst('Sayfa ', 's. '),
                        style: TextStyle(fontSize: 13, color: c.muted, fontFeatures: tabularFigures),
                      ),
                    ],
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}

void showSourceSheet(BuildContext context, SourceRef source) {
  final c = context.colors;
  final kindLabel = switch (source.kind) {
    SourceKind.afad => 'AFAD belgesi',
    SourceKind.web => 'Resmî web sitesi',
    SourceKind.card => 'İl bilgi kartı (AFAD il planından derlendi)',
  };
  showModalBottomSheet<void>(
    context: context,
    showDragHandle: true,
    builder: (sheetContext) => SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(20, 0, 20, 20),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                SourceTag(label: 'Kaynak ${source.number}', kind: tagKindOf(source.kind), margin: EdgeInsets.zero),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(kindLabel, style: TextStyle(color: c.muted, fontSize: 13)),
                ),
              ],
            ),
            const SizedBox(height: 14),
            Text(source.displayName, style: displayStyle(22, color: c.text)),
            if (source.kind != SourceKind.web) ...[
              const SizedBox(height: 6),
              Text(source.source, style: TextStyle(color: c.muted)),
            ],
            if (source.page != null) ...[
              const SizedBox(height: 4),
              Text(
                source.page!,
                style: TextStyle(color: c.muted, fontFeatures: tabularFigures),
              ),
            ],
            if (source.section != null) ...[
              // An offline answer's section is in the pack on the phone: readable without internet, unlike most
              // documents (only the library's downloaded ones open offline).
              const SizedBox(height: 18),
              FilledButton.icon(
                onPressed: () {
                  Navigator.pop(sheetContext);
                  Navigator.of(context).push(MaterialPageRoute(builder: (_) => SectionScreen(source: source)));
                },
                icon: const Icon(Icons.article_outlined, size: 18),
                label: const Text('Bölümü oku'),
              ),
            ],
            if (source.documentId != null) ...[
              SizedBox(height: source.section != null ? 8 : 18),
              _OpenDocumentButton(
                filled: source.section == null,
                // Close the sheet with its own context, open the document with the chat's: the sheet's context is
                // gone once the catalog lookup returns, and openById would then silently do nothing.
                onPressed: () {
                  Navigator.pop(sheetContext);
                  DocumentViewerScreen.openById(context, source.documentId!, page: source.firstPage);
                },
                label: source.firstPage != null ? 'Belgeyi aç (s. ${source.firstPage})' : 'Belgeyi aç',
              ),
            ],
            if (source.kind == SourceKind.web) ...[
              const SizedBox(height: 6),
              Text(source.source, style: TextStyle(color: c.textSoft)),
              const SizedBox(height: 18),
              FilledButton.icon(
                onPressed: () => launchUrl(Uri.parse(source.source), mode: LaunchMode.externalApplication),
                icon: const Icon(Icons.open_in_new, size: 18),
                label: const Text('Sayfayı aç'),
              ),
            ],
          ],
        ),
      ),
    ),
  );
}

class _OpenDocumentButton extends StatelessWidget {
  const _OpenDocumentButton({required this.filled, required this.onPressed, required this.label});
  final bool filled;
  final VoidCallback onPressed;
  final String label;

  @override
  Widget build(BuildContext context) {
    const icon = Icon(Icons.menu_book_outlined, size: 18);
    return filled
        ? FilledButton.icon(onPressed: onPressed, icon: icon, label: Text(label))
        : OutlinedButton.icon(onPressed: onPressed, icon: icon, label: Text(label));
  }
}

/// The section an offline answer quoted, as the pack on the phone holds it (no internet needed).
class SectionScreen extends StatelessWidget {
  const SectionScreen({super.key, required this.source});
  final SourceRef source;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return Scaffold(
      appBar: AppBar(title: Text('Kaynak ${source.number}')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 28),
          children: [
            Text(source.displayName, style: displayStyle(22, color: c.text)),
            if (source.page != null) ...[
              const SizedBox(height: 4),
              Text(
                source.page!,
                style: TextStyle(color: c.muted, fontFeatures: tabularFigures),
              ),
            ],
            if (source.sectionTitle != null) ...[
              const SizedBox(height: 14),
              Text(
                source.sectionTitle!,
                style: TextStyle(fontSize: 15, fontWeight: FontWeight.w600, color: c.text),
              ),
            ],
            const SizedBox(height: 12),
            SelectableText(source.section ?? '', style: _answerStyle(c)),
            const SizedBox(height: 20),
            Text(
              "Telefondaki çevrimdışı paketten. Belgenin tamamı Kütüphane'de.",
              style: TextStyle(fontSize: 13, color: c.muted),
            ),
          ],
        ),
      ),
    );
  }
}

class _Legend extends StatelessWidget {
  const _Legend({required this.general, required this.web});
  final bool general;
  final bool web;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    final style = TextStyle(fontSize: 12, height: 1.45, color: c.muted, fontWeight: FontWeight.w300);
    return Text.rich(
      TextSpan(
        style: style,
        children: [
          if (general) const TextSpan(text: '"genel bilgi": AFAD belgelerinde doğrulanmamış cümle. '),
          if (web)
            const TextSpan(text: 'Web bilgileri resmî sitelerden alındı; güncelliğini ilgili kurumdan kontrol edin.'),
        ],
      ),
    );
  }
}

class _Actions extends StatelessWidget {
  const _Actions({required this.message, required this.onRate});
  final ChatMessage message;
  final void Function(Rating rating) onRate;

  @override
  Widget build(BuildContext context) {
    final canRate = message.recordId != null;
    return Row(
      children: [
        _ActionIcon(
          icon: Icons.copy_rounded,
          tooltip: 'Kopyala',
          onTap: () {
            Clipboard.setData(ClipboardData(text: message.plainText));
            ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Cevap kopyalandı')));
          },
        ),
        if (canRate) ...[
          _ActionIcon(
            icon: message.rating == Rating.good ? Icons.thumb_up_alt : Icons.thumb_up_alt_outlined,
            tooltip: 'İyi cevap',
            active: message.rating == Rating.good,
            onTap: () => onRate(Rating.good),
          ),
          _ActionIcon(
            icon: message.rating == Rating.bad ? Icons.thumb_down_alt : Icons.thumb_down_alt_outlined,
            tooltip: 'Kötü cevap / hata bildir',
            active: message.rating == Rating.bad,
            onTap: () => onRate(Rating.bad),
          ),
        ],
      ],
    );
  }
}

class _ActionIcon extends StatelessWidget {
  const _ActionIcon({required this.icon, required this.tooltip, required this.onTap, this.active = false});
  final IconData icon;
  final String tooltip;
  final VoidCallback onTap;
  final bool active;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return IconButton(
      onPressed: onTap,
      tooltip: tooltip,
      visualDensity: VisualDensity.compact,
      iconSize: 18,
      color: active ? c.accent : c.muted,
      icon: Icon(icon),
    );
  }
}

/// Above an answer made on the phone without internet (lib/edge): what it is.
class _OfflineLabel extends StatelessWidget {
  const _OfflineLabel();

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return Padding(
      padding: const EdgeInsets.only(bottom: 8),
      child: Row(
        children: [
          Icon(Icons.wifi_off_rounded, size: 15, color: c.muted),
          const SizedBox(width: 6),
          Expanded(
            child: Text(
              'Çevrimdışı cevap (deneysel): telefondaki AFAD paketinden seçilen cümleler',
              style: TextStyle(fontSize: 12.5, color: c.muted),
            ),
          ),
        ],
      ),
    );
  }
}

/// A failed answer: a red hairline, what happened, and 112.
class _ErrorNote extends StatelessWidget {
  const _ErrorNote({required this.text, this.onRetry});
  final String text;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return Container(
      margin: const EdgeInsets.symmetric(vertical: 10),
      padding: const EdgeInsets.only(left: 16, top: 2, bottom: 2),
      decoration: BoxDecoration(
        border: Border(left: BorderSide(color: c.emergency)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(text, style: TextStyle(color: c.text, height: 1.45)),
          const SizedBox(height: 6),
          Text.rich(
            TextSpan(
              style: TextStyle(color: c.muted, fontSize: 13),
              children: [
                const TextSpan(text: 'Acil bir durumdaysanız '),
                TextSpan(
                  text: '112\'yi arayın',
                  style: TextStyle(color: c.emergency, fontWeight: FontWeight.w500),
                  recognizer: TapGestureRecognizer()..onTap = () => launchUrl(Uri.parse('tel:112')),
                ),
                const TextSpan(text: '.'),
              ],
            ),
          ),
          if (onRetry != null)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: OutlinedButton.icon(
                onPressed: onRetry,
                icon: const Icon(Icons.refresh, size: 18),
                label: const Text('Tekrar dene'),
              ),
            ),
        ],
      ),
    );
  }
}
