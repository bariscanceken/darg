import 'package:flutter/material.dart';
import 'package:url_launcher/url_launcher.dart';

import '../theme.dart';
import '../widgets/vantage.dart';
import 'signal_screen.dart';

/// Built into the app (no server, no internet): networks often fail right after an earthquake.
/// Content: the AFAD citizen guides' core advice ("Deprem Anında", "İlk 72 Saat").
class EmergencyScreen extends StatelessWidget {
  const EmergencyScreen({super.key});

  static const _sections = [
    (
      Icons.vibration,
      'Deprem sırasında',
      [
        'Çök, Kapan, Tutun: sağlam bir masanın yanına çökün, başınızı ve boynunuzu koruyun, tutunun.',
        'Pencerelerden, camlardan ve devrilebilecek eşyalardan uzak durun.',
        'Asansör ve merdiven kullanmayın; dışarı çıkmaya çalışmayın.',
        'Dışarıdaysanız binalardan, direklerden ve elektrik tellerinden uzak, açık bir alana geçin.',
        'Araçtaysanız güvenli bir yerde durun, köprü ve tünel üzerinde durmayın, araçta kalın.',
      ],
    ),
    (
      Icons.warning_amber_rounded,
      'Enkaz altındaysanız',
      [
        'Sakin olun, gereksiz hareketle toz kaldırmayın; ağzınızı ve burnunuzu bir bezle kapatın.',
        'Boru ya da duvara düzenli aralıklarla vurarak ses çıkarın; varsa düdük kullanın.',
        'Bağırmayı son çare olarak kullanın; enerjinizi koruyun.',
        'Telefonunuz çalışıyorsa 112\'yi arayın ya da mesaj atın.',
      ],
    ),
    (
      Icons.home_work_outlined,
      'Deprem sonrası',
      [
        'Önce kendinizi, sonra çevrenizdekileri kontrol edin; yaralı varsa 112\'yi arayın.',
        'Gaz kokusu varsa kibrit, çakmak ve elektrik düğmesi kullanmayın; vanayı kapatın.',
        'Hasarlı binalara girmeyin; artçı sarsıntılara hazırlıklı olun.',
        'En yakın toplanma alanına gidin. Toplanma alanınızı e-Devlet\'te "AFAD Acil Toplanma Alanı '
            'Sorgulama" hizmetinden öğrenebilirsiniz.',
        'Telefon hatlarını acil durumlar için meşgul etmeyin; mümkünse mesaj kullanın.',
      ],
    ),
  ];

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return Scaffold(
      appBar: AppBar(title: Text('Acil durum bilgileri')),
      body: ListView(
        padding: EdgeInsets.fromLTRB(18, 8, 18, 32),
        children: [
          SizedBox(
            height: 64,
            child: FilledButton.icon(
              onPressed: () => launchUrl(Uri.parse('tel:112')),
              style: FilledButton.styleFrom(
                backgroundColor: c.emergencyFill,
                foregroundColor: c.emergencyInk,
                shape: const StadiumBorder(),
              ),
              icon: const Icon(Icons.phone_in_talk, size: 24),
              label: const Text('112 Acil Çağrı', style: TextStyle(fontSize: 20, fontWeight: FontWeight.w500)),
            ),
          ),
          const SizedBox(height: 10),
          Text(
            'Ambulans, itfaiye, polis, jandarma ve AFAD için tek numara.',
            textAlign: TextAlign.center,
            style: TextStyle(color: c.muted, fontSize: 13),
          ),
          const SizedBox(height: 16),
          SizedBox(
            height: 52,
            child: OutlinedButton.icon(
              onPressed: () => Navigator.push(context, MaterialPageRoute(builder: (_) => const SignalScreen())),
              style: OutlinedButton.styleFrom(
                foregroundColor: c.emergency,
                side: BorderSide(color: c.emergency),
              ),
              icon: const Icon(Icons.campaign_outlined),
              label: const Text('Yardım sinyali: düdük, SOS feneri'),
            ),
          ),
          for (final (icon, title, items) in _sections) ...[
            const SizedBox(height: 36),
            Row(
              children: [
                Icon(icon, color: c.muted, size: 22),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(title, style: displayStyle(24, color: c.text)),
                ),
              ],
            ),
            const SizedBox(height: 12),
            DecoratedBox(
              decoration: BoxDecoration(
                border: Border(top: BorderSide(color: c.rule)),
              ),
              child: Column(
                children: [
                  for (final item in items)
                    Container(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                      decoration: BoxDecoration(
                        border: Border(bottom: BorderSide(color: c.rule)),
                      ),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const Padding(padding: EdgeInsets.only(top: 12, right: 14), child: RuleMarker()),
                          Expanded(
                            child: Text(
                              item,
                              style: TextStyle(
                                fontSize: 16,
                                height: 1.5,
                                color: c.textSoft,
                                fontWeight: FontWeight.w300,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                ],
              ),
            ),
          ],
          const SizedBox(height: 20),
          Text(
            'Kaynak: AFAD vatandaş rehberleri (Deprem Anında Yapılması Gerekenler, İlk 72 Saat).',
            style: TextStyle(color: c.muted, fontSize: 12),
          ),
        ],
      ),
    );
  }
}
