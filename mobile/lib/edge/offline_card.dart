/// The offline assistant in the library screen: what it is, its size, download and removal.
library;

import 'package:flutter/material.dart';

import '../library.dart' show formatBytes;
import '../theme.dart';
import '../widgets/vantage.dart';
import 'offline_store.dart';

class OfflinePackCard extends StatefulWidget {
  const OfflinePackCard({super.key});

  @override
  State<OfflinePackCard> createState() => _OfflinePackCardState();
}

class _OfflinePackCardState extends State<OfflinePackCard> {
  final _store = OfflineStore.instance;
  OfflinePackInfo? _offered;

  @override
  void initState() {
    super.initState();
    _store.fetchInfo().then((info) {
      if (mounted) setState(() => _offered = info);
    });
  }

  Future<void> _install() async {
    try {
      await _store.install();
      _snack('Çevrimdışı asistan kuruldu: internet yokken sorularınızı telefon cevaplayacak.');
    } catch (_) {
      _snack('Çevrimdışı asistan indirilemedi. İnternet bağlantınızı kontrol edip tekrar deneyin.');
    }
  }

  Future<void> _remove() async {
    await _store.remove();
    _snack('Çevrimdışı asistan telefondan silindi.');
  }

  bool _testing = false;

  /// Times the offline answer on this phone (loading, then three questions) and shows it.
  Future<void> _speedTest() async {
    setState(() => _testing = true);
    _snack('Hız ölçülüyor, birkaç saniye sürebilir…');
    final result = await _store.speedTest();
    if (!mounted) return;
    setState(() => _testing = false);
    String seconds(double value) => value.toStringAsFixed(1).replaceAll('.', ',');
    _snack(
      result == null
          ? 'Hız ölçülemedi.'
          : 'Yükleme ${seconds(result.load)} sn · cevap ortalama ${seconds(result.average)} sn '
                '(en uzun ${seconds(result.longest)} sn) · bellek ${result.memoryMb} MB',
    );
  }

  void _snack(String text) {
    if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text)));
  }

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return ListenableBuilder(
      listenable: _store,
      builder: (context, _) {
        final installed = _store.installed;
        final offered = _offered;
        final update = installed != null && offered != null && offered.version != installed.version;
        final progress = _store.progress;
        final size = (installed ?? offered)?.totalBytes;
        return Padding(
          padding: const EdgeInsets.only(bottom: 16),
          child: TickFrame(
            fill: c.surface,
            padding: const EdgeInsets.all(18),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Icon(
                      installed != null ? Icons.offline_bolt_rounded : Icons.offline_bolt_outlined,
                      color: installed != null ? c.afad : c.muted,
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text.rich(
                        TextSpan(
                          text: 'Çevrimdışı asistan',
                          children: [
                            TextSpan(
                              text: '  deneysel',
                              style: TextStyle(fontSize: 13, color: c.muted),
                            ),
                          ],
                        ),
                        style: displayStyle(22, color: c.text),
                      ),
                    ),
                    if (size != null)
                      Text(
                        formatBytes(size),
                        style: TextStyle(color: c.muted, fontFeatures: tabularFigures),
                      ),
                  ],
                ),
                const SizedBox(height: 12),
                Text(
                  'İnternet yokken de soru sorabilmeniz için: AFAD vatandaş rehberleri ve telefonda çalışan küçük bir '
                  'yapay zekâ modeli. Cevaplar belgelerden seçilen cümlelerdir; güncel bilgi ve web araması içermez. '
                  'Sunucuya ulaşılamadığında sohbet kendiliğinden buna geçer. Bağımsız testte hedeflenen doğruluğa '
                  'ulaşmadığı için deneyseldir; acil durumda önce 112\'yi arayın.',
                  style: TextStyle(color: c.textSoft, fontSize: 13.5, height: 1.45, fontWeight: FontWeight.w300),
                ),
                const SizedBox(height: 14),
                if (progress != null) ...[
                  LinearProgressIndicator(value: progress, minHeight: 4),
                  const SizedBox(height: 6),
                  Text(
                    'İndiriliyor: %${(progress * 100).round()}',
                    style: TextStyle(color: c.muted, fontSize: 13, fontFeatures: tabularFigures),
                  ),
                ] else if (installed != null)
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          update ? 'Yeni sürüm var' : 'Telefonunuzda ✓',
                          style: TextStyle(color: update ? c.text : c.afad, fontWeight: FontWeight.w500),
                        ),
                      ),
                      TextButton(onPressed: _testing ? null : _speedTest, child: const Text('Hız testi')),
                      if (update)
                        TextButton(onPressed: _install, child: const Text('Güncelle'))
                      else
                        TextButton(onPressed: _remove, child: const Text('Kaldır')),
                    ],
                  )
                else
                  FilledButton.icon(
                    onPressed: offered == null ? null : _install,
                    icon: const Icon(Icons.download_rounded),
                    label: Text(offered == null ? 'Şu an indirilemiyor' : 'İndir'),
                  ),
              ],
            ),
          ),
        );
      },
    );
  }
}
