import 'dart:convert';

import 'package:darg/library.dart';
import 'package:darg/models.dart';
import 'package:darg/screens/document_viewer_screen.dart';
import 'package:darg/theme.dart';
import 'package:darg/widgets/message_view.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  testWidgets("the source sheet's open button opens the document", (tester) async {
    // The server is unreachable in tests, so the document is found in the saved catalog. An image document keeps the
    // PDF engine out of the test.
    SharedPreferences.setMockInitialValues({
      'library_catalog_v1': jsonEncode({
        'belgeler': [
          {
            'id': 'img1',
            'baslik': 'Örnek afiş',
            'kategori': 'vatandas_rehberi',
            'kategori_adi': 'Vatandaş rehberleri',
            'il': null,
            'dosya_adi': 'afis.png',
            'tur': 'gorsel',
            'boyut': 1000,
            'sayfa': 1,
            'aranabilir': false,
            'temel': false,
          },
        ],
      }),
    });
    LibraryStore.instance = _SlowStore(await SharedPreferences.getInstance());
    final source = SourceRef(
      number: 1,
      kind: SourceKind.afad,
      source: 'afis.png',
      title: 'Örnek afiş',
      documentId: 'img1',
      firstPage: 1,
    );
    await tester.pumpWidget(
      MaterialApp(
        theme: buildTheme(Brightness.dark),
        home: Scaffold(
          body: Builder(
            builder: (context) =>
                TextButton(onPressed: () => showSourceSheet(context, source), child: const Text('kaynak')),
          ),
        ),
      ),
    );
    await tester.tap(find.text('kaynak'));
    await tester.pumpAndSettle();
    await tester.tap(find.textContaining('Belgeyi aç'));
    await tester.pumpAndSettle(); // the sheet is gone before the catalog arrives, as on a phone
    expect(find.textContaining('Belgeyi aç'), findsNothing);
    await tester.pump(const Duration(seconds: 1));
    await tester.pumpAndSettle();
    expect(find.byType(DocumentViewerScreen), findsOneWidget);
  });

  testWidgets("an offline answer's source shows its section without internet", (tester) async {
    final source = SourceRef(
      number: 2,
      kind: SourceKind.afad,
      source: 'ilk72saat.pdf',
      page: 'Sayfa 3',
      title: 'Afetlerde İlk 72 Saat',
      documentId: 'doc1',
      firstPage: 3,
      section: 'Sağlam bir masanın altına girin.',
      sectionTitle: 'Deprem Anında',
    );
    await tester.pumpWidget(
      MaterialApp(
        theme: buildTheme(Brightness.light),
        home: Scaffold(
          body: Builder(
            builder: (context) =>
                TextButton(onPressed: () => showSourceSheet(context, source), child: const Text('kaynak')),
          ),
        ),
      ),
    );
    await tester.tap(find.text('kaynak'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Belgeyi aç'), findsOneWidget); // still offered, second
    await tester.tap(find.text('Bölümü oku'));
    await tester.pumpAndSettle();
    expect(find.byType(SectionScreen), findsOneWidget);
    expect(find.text('Deprem Anında'), findsOneWidget);
    expect(find.text('Sağlam bir masanın altına girin.'), findsOneWidget);
  });
}

/// Answers like a real server: later than the sheet's closing animation.
class _SlowStore extends LibraryStore {
  _SlowStore(SharedPreferences prefs) : super(prefs, () => 'http://127.0.0.1:9', null);

  @override
  Future<LibraryCatalog> loadCatalog() async {
    await Future<void>.delayed(const Duration(seconds: 1));
    return super.loadCatalog();
  }
}
