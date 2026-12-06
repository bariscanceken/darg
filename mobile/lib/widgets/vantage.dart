import 'package:flutter/material.dart';

import '../theme.dart';

/// A hairline frame drawn only at its four corners (Vantage's "ticks"), around a measured thing or a panel.
class TickFrame extends StatelessWidget {
  const TickFrame({super.key, required this.child, this.padding = const EdgeInsets.all(20), this.color, this.fill});

  final Widget child;
  final EdgeInsetsGeometry padding;
  final Color? color;
  final Color? fill;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return CustomPaint(
      painter: _TicksPainter(color ?? c.border),
      child: Container(color: fill, padding: padding, child: child),
    );
  }
}

class _TicksPainter extends CustomPainter {
  _TicksPainter(this.color);
  final Color color;
  static const tick = 10.0;

  @override
  void paint(Canvas canvas, Size size) {
    final p = Paint()
      ..color = color
      ..strokeWidth = 1
      ..style = PaintingStyle.stroke;
    final w = size.width - 0.5, h = size.height - 0.5;
    const o = 0.5;
    final path = Path()
      ..moveTo(o, o + tick)
      ..lineTo(o, o)
      ..lineTo(o + tick, o)
      ..moveTo(w - tick, o)
      ..lineTo(w, o)
      ..lineTo(w, o + tick)
      ..moveTo(w, h - tick)
      ..lineTo(w, h)
      ..lineTo(w - tick, h)
      ..moveTo(o + tick, h)
      ..lineTo(o, h)
      ..lineTo(o, h - tick);
    canvas.drawPath(path, p);
  }

  @override
  bool shouldRepaint(_TicksPainter old) => old.color != color;
}

/// The DARG mark: a seismograph line on the lime square (the same mark as the web site and its favicon).
class DargMark extends StatelessWidget {
  const DargMark({super.key, this.size = 26});
  final double size;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return CustomPaint(size: Size.square(size), painter: _MarkPainter(c.accentFill, c.accentInk));
  }
}

class _MarkPainter extends CustomPainter {
  _MarkPainter(this.fill, this.ink);
  final Color fill;
  final Color ink;

  @override
  void paint(Canvas canvas, Size size) {
    final k = size.width / 32;
    canvas.drawRRect(RRect.fromRectAndRadius(Offset.zero & size, Radius.circular(8 * k)), Paint()..color = fill);
    final path = Path()
      ..moveTo(5 * k, 17 * k)
      ..lineTo(10 * k, 17 * k)
      ..lineTo(12.5 * k, 11 * k)
      ..lineTo(16.5 * k, 23 * k)
      ..lineTo(19.5 * k, 14 * k)
      ..lineTo(21.5 * k, 17 * k)
      ..lineTo(27 * k, 17 * k);
    canvas.drawPath(
      path,
      Paint()
        ..color = ink
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.4 * k
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round,
    );
  }

  @override
  bool shouldRepaint(_MarkPainter old) => old.fill != fill || old.ink != ink;
}

/// What a sentence of an answer rests on, as on the web site: lime fill for an AFAD document (found), a hairline
/// for an official web site, a quieter hairline for general knowledge, red for 112.
enum TagKind { afad, web, general, emergency }

class SourceTag extends StatelessWidget {
  const SourceTag({super.key, required this.label, required this.kind, this.margin = const EdgeInsets.only(left: 6)});

  final String label;
  final TagKind kind;
  final EdgeInsetsGeometry margin;

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    final (Color? fill, Color? line, Color ink) = switch (kind) {
      TagKind.afad => (c.accentFill, null, c.accentInk),
      TagKind.web => (null, c.web, c.web),
      TagKind.general => (null, c.border, c.general),
      TagKind.emergency => (c.emergencyFill, null, c.emergencyInk),
    };
    return Container(
      margin: margin,
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 1),
      decoration: BoxDecoration(
        color: fill,
        borderRadius: BorderRadius.circular(kRadius),
        border: line == null ? null : Border.all(color: line),
      ),
      child: Text(
        label,
        style: TextStyle(
          fontSize: 12,
          height: 1.35,
          color: ink,
          fontWeight: FontWeight.w400,
          fontFeatures: tabularFigures,
        ),
      ),
    );
  }
}

/// A short hairline marker in front of a list item (instead of a bullet dot).
class RuleMarker extends StatelessWidget {
  const RuleMarker({super.key, this.color});
  final Color? color;

  @override
  Widget build(BuildContext context) {
    return Container(width: 14, height: 1, color: color ?? context.colors.muted);
  }
}
