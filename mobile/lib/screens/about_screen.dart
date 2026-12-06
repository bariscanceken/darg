import 'package:flutter/material.dart';

import '../api.dart';
import '../storage.dart';
import '../theme.dart';
import '../widgets/vantage.dart';

class AboutScreen extends StatefulWidget {
  const AboutScreen({super.key, required this.storage});
  final Storage storage;

  @override
  State<AboutScreen> createState() => _AboutScreenState();
}

class _AboutScreenState extends State<AboutScreen> {
  late final _server = TextEditingController(text: widget.storage.serverUrl);
  String? _status;

  @override
  void dispose() {
    _server.dispose();
    super.dispose();
  }

  Future<void> _saveAndTest() async {
    await widget.storage.setServerUrl(_server.text);
    setState(() => _status = 'Bağlantı deneniyor…');
    final ok = await DargApi(widget.storage.serverUrl).health();
    if (mounted) setState(() => _status = ok ? 'Sunucuya bağlanıldı ✓' : 'Sunucuya ulaşılamadı');
  }

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    final body = TextStyle(fontSize: 15, height: 1.55, color: c.textSoft, fontWeight: FontWeight.w300);
    final heading = displayStyle(22, color: c.text);
    return Scaffold(
      appBar: AppBar(title: Text('Hakkında')),
      body: ListView(
        padding: EdgeInsets.fromLTRB(20, 8, 20, 32),
        children: [
          SizedBox(height: 8),
          Row(
            children: [
              DargMark(size: 34),
              SizedBox(width: 14),
              Text(
                'DARG',
                style: displayStyle(34, color: c.text, weight: FontWeight.w400).copyWith(letterSpacing: 1),
              ),
            ],
          ),
          SizedBox(height: 8),
          Text('Deprem bilgi asistanı', style: TextStyle(color: c.muted)),
          SizedBox(height: 20),
          Text(
            'DARG, depremle ilgili sorularınızı AFAD belgelerine dayanarak cevaplar. AFAD belgelerinde bulunmayan '
            'konularda genel bilgi ve resmî web siteleri (gov.tr, Kızılay) kullanılır. Her cümlenin neye dayandığı '
            'cevapta gösterilir.',
            style: body,
          ),
          SizedBox(height: 32),
          Text('Kaynak işaretleri', style: heading),
          SizedBox(height: 12),
          DecoratedBox(
            decoration: BoxDecoration(
              border: Border(top: BorderSide(color: c.rule)),
            ),
            child: Column(
              children: [
                _legendRow(TagKind.afad, '1', 'AFAD belgesinden alıntı (sayfa numarasıyla)'),
                _legendRow(TagKind.web, '2', 'Resmî web sitesi (yayın tarihi farklı olabilir)'),
                _legendRow(TagKind.general, 'genel bilgi', 'AFAD belgelerinde doğrulanmamış cümle'),
              ],
            ),
          ),
          SizedBox(height: 24),
          ValueListenableBuilder<ThemeMode>(
            valueListenable: widget.storage.themeMode,
            builder: (context, mode, _) => SwitchListTile(
              contentPadding: EdgeInsets.zero,
              title: Text('Koyu tema', style: heading),
              value: mode == ThemeMode.dark,
              onChanged: (_) => widget.storage.toggleTheme(),
            ),
          ),
          SizedBox(height: 24),
          Text('Önemli', style: heading),
          SizedBox(height: 10),
          Text(
            'DARG bir bilgi asistanıdır; 112, AFAD ya da sağlık profesyonellerinin yerini tutmaz. Acil bir '
            'durumdaysanız önce 112\'yi arayın.\n\n'
            'Sorularınız ve geri bildirimleriniz, sistemi iyileştirmek amacıyla sunucuda kaydedilir. Sorularınıza '
            'ad, telefon ya da adres gibi kişisel bilgiler yazmayın. Sohbet geçmişi yalnızca bu cihazda tutulur.',
            style: body,
          ),
          SizedBox(height: 32),
          Text('Sunucu adresi', style: heading),
          SizedBox(height: 12),
          TextField(
            controller: _server,
            keyboardType: TextInputType.url,
            decoration: InputDecoration(hintText: 'http://192.168.1.20:8000'),
          ),
          SizedBox(height: 10),
          Row(
            children: [
              FilledButton(onPressed: _saveAndTest, child: Text('Kaydet ve dene')),
              SizedBox(width: 12),
              if (_status != null)
                Expanded(
                  child: Text(_status!, style: TextStyle(color: c.muted)),
                ),
            ],
          ),
          SizedBox(height: 28),
          Text(
            'TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projesi\nKaradeniz Teknik Üniversitesi',
            style: TextStyle(color: c.muted, fontSize: 12, height: 1.5),
          ),
        ],
      ),
    );
  }

  Widget _legendRow(TagKind kind, String label, String text) => Container(
    padding: EdgeInsets.symmetric(vertical: 11),
    decoration: BoxDecoration(
      border: Border(bottom: BorderSide(color: context.colors.rule)),
    ),
    child: Row(
      children: [
        SizedBox(
          width: 96,
          child: Align(
            alignment: Alignment.centerLeft,
            child: SourceTag(label: label, kind: kind, margin: EdgeInsets.zero),
          ),
        ),
        Expanded(
          child: Text(
            text,
            style: TextStyle(fontSize: 14, color: context.colors.textSoft, fontWeight: FontWeight.w300),
          ),
        ),
      ],
    ),
  );
}
