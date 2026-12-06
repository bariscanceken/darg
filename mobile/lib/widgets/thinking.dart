import 'dart:async';

import 'package:flutter/material.dart';

import '../theme.dart';

/// Shown while an answer is being prepared (~10 s, longer when the web is searched): a lime "live" dot and the step.
/// The API answers in one response, so the steps follow typical timings, not live progress.
class ThinkingIndicator extends StatefulWidget {
  const ThinkingIndicator({super.key});

  @override
  State<ThinkingIndicator> createState() => _ThinkingIndicatorState();
}

class _ThinkingIndicatorState extends State<ThinkingIndicator> {
  static const _steps = [
    (0, 'Soru anlaşılıyor'),
    (2, 'AFAD belgeleri aranıyor'),
    (5, 'Cevap yazılıyor'),
    (14, 'Resmî kaynaklar kontrol ediliyor'),
    (35, 'Biraz daha sürüyor'),
  ];

  late final Timer _timer;
  final _clock = Stopwatch()..start();

  @override
  void initState() {
    super.initState();
    _timer = Timer.periodic(const Duration(milliseconds: 500), (_) => setState(() {}));
  }

  @override
  void dispose() {
    _timer.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    final seconds = _clock.elapsed.inSeconds;
    final label = _steps.lastWhere((step) => seconds >= step.$1).$2;
    return Container(
      margin: const EdgeInsets.symmetric(vertical: 10),
      padding: const EdgeInsets.only(left: 16, top: 4, bottom: 4),
      decoration: BoxDecoration(
        border: Border(left: BorderSide(color: c.border)),
      ),
      child: Row(
        children: [
          Container(
            width: 7,
            height: 7,
            decoration: BoxDecoration(color: c.accent, shape: BoxShape.circle),
          ),
          const SizedBox(width: 12),
          AnimatedSwitcher(
            duration: const Duration(milliseconds: 250),
            child: Text(
              '$label…',
              key: ValueKey(label),
              style: TextStyle(color: c.muted, fontSize: 15, fontWeight: FontWeight.w300),
            ),
          ),
        ],
      ),
    );
  }
}
