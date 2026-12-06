import 'dart:io' show Platform;
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' show PointMode;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/scheduler.dart';

import '../theme.dart';

/// The ground as points, like the hero of the web site (website/cloud.js): a generated piece of land with a fault
/// running through it, a wave that leaves the fault every 7.5 s and lights the points it passes, and one open field
/// lit lime, the assembly area. It turns once every two minutes. Representative, not measured data.
///
/// Under "remove animations" (and in widget tests) it draws one still frame; a small button pauses it.
class GroundCloud extends StatefulWidget {
  const GroundCloud({super.key, this.height = 260});
  final double height;

  @override
  State<GroundCloud> createState() => _GroundCloudState();
}

class _GroundCloudState extends State<GroundCloud> with SingleTickerProviderStateMixin {
  static final bool _inTest = !kIsWeb && Platform.environment.containsKey('FLUTTER_TEST');

  late final Ticker _ticker = createTicker(_tick);
  final _frame = ValueNotifier<double>(0);
  double _clock = 3.1; // seconds of animation; the still frame shows the wave mid-way
  double _yaw = 1.27; // the fault starts out crossing the view on a diagonal
  Duration _last = Duration.zero;
  bool _paused = false;
  bool _still = true;

  void _tick(Duration elapsed) {
    final dt = math.min(0.05, (elapsed - _last).inMicroseconds / 1e6);
    _last = elapsed;
    _clock += dt;
    _yaw += dt * (math.pi * 2 / 120);
    _frame.value = _clock;
  }

  void _sync() {
    final run = !_still && !_paused;
    if (run && !_ticker.isActive) {
      _last = Duration.zero;
      _ticker.start();
    } else if (!run && _ticker.isActive) {
      _ticker.stop();
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _still = _inTest || MediaQuery.disableAnimationsOf(context);
    _sync();
  }

  @override
  void dispose() {
    _ticker.dispose();
    _frame.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = context.colors;
    return SizedBox(
      height: widget.height,
      child: Stack(
        children: [
          Positioned.fill(
            child: ExcludeSemantics(
              child: ShaderMask(
                blendMode: BlendMode.dstIn,
                shaderCallback: (rect) => const LinearGradient(
                  begin: Alignment.topCenter,
                  end: Alignment.bottomCenter,
                  colors: [Color(0x00000000), Color(0xFF000000), Color(0xFF000000), Color(0x00000000)],
                  stops: [0, 0.18, 0.82, 1],
                ).createShader(rect),
                child: CustomPaint(
                  painter: _CloudPainter(
                    ground: _Ground.instance,
                    palette: c,
                    frame: _frame,
                    clock: () => _clock,
                    yaw: () => _yaw,
                  ),
                ),
              ),
            ),
          ),
          if (!_still)
            Positioned(
              right: 4,
              bottom: 0,
              child: IconButton(
                onPressed: () {
                  setState(() => _paused = !_paused);
                  _sync();
                },
                tooltip: _paused ? 'Hareketi başlat' : 'Hareketi durdur',
                iconSize: 18,
                color: c.muted,
                icon: Icon(_paused ? Icons.play_arrow_rounded : Icons.pause_rounded),
              ),
            ),
        ],
      ),
    );
  }
}

/* ---------- the ground (metres), the same recipe as website/cloud.js ---------- */

class _Ground {
  _Ground._(this.pos, this.cls, this.shade, this.faultAnchor, this.fieldAnchor);

  final Float32List pos; // x, y, z per point
  final Uint8List cls; // 0 ground, 1 the scarp, 3 the field
  final Float32List shade;
  final List<double> faultAnchor;
  final List<double> fieldAnchor;
  int get length => cls.length;

  static const w = 120.0, d = 90.0;
  static const strike = -0.42;
  static final fd = [math.cos(strike), math.sin(strike)]; // along the fault
  static final fn = [-math.sin(strike), math.cos(strike)]; // across it
  static const slip = 10.0, throwM = 5.0;
  static const fx = 44.0, fz = -46.0, fhw = 16.0, fhd = 10.0, fr = 4.0; // the assembly area
  static final epi = [fd[0] * -40, fd[1] * -40]; // where the wave starts, on the fault

  static _Ground? _cached;
  static _Ground get instance => _cached ??= _build();

  static final _perm = Uint8List(512);
  static double _hash(int x, int y) => _perm[(_perm[x & 255] + y) & 255] / 255;
  static double _fade(double t) => t * t * (3 - 2 * t);
  static double _vnoise(double x, double y) {
    final xi = x.floor(), yi = y.floor();
    final u = _fade(x - xi), v = _fade(y - yi);
    final a = _hash(xi, yi), b = _hash(xi + 1, yi), c = _hash(xi, yi + 1), e = _hash(xi + 1, yi + 1);
    return (a + (b - a) * u + (c - a) * v + (a - b - c + e) * u * v) * 2 - 1;
  }

  static double _fbm(double x, double y) =>
      _vnoise(x, y) * 0.55 + _vnoise(x * 2.1, y * 2.1) * 0.28 + _vnoise(x * 4.3, y * 4.3) * 0.12;
  static double _smooth(double a, double b, double x) {
    final t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    return t * t * (3 - 2 * t);
  }

  static double _along(double x, double z) => x * fd[0] + z * fd[1];
  static double _across(double x, double z) => x * fn[0] + z * fn[1];

  // rolling relief, a ridge beside the fault and a stream valley across it
  static double _relief(double x, double z) {
    final a = _along(x, z), b = _across(x, z);
    var h = 41 + _fbm(x * 0.013 + 5, z * 0.013 - 4) * 8 + _fbm(x * 0.055 + 1.7, z * 0.055 - 0.3) * 1.2;
    h += 7 * math.exp(-math.pow((b - 52) / 24, 2));
    h -= 5.5 * math.exp(-math.pow((a + 6 + 7 * math.sin(b * 0.045)) / 6.5, 2));
    return h;
  }

  // each side slid past the other and one side dropped; a sag follows the trace
  static double _faulted(double x, double z) {
    final b = _across(x, z), k = b >= 0 ? 0.5 : -0.5;
    return _relief(x - fd[0] * slip * k, z - fd[1] * slip * k) + throwM * k - 1.6 * math.exp(-math.pow(b / 2.6, 2));
  }

  static double _fieldDist(double x, double z) {
    final qx = (x - fx).abs() - fhw + fr, qz = (z - fz).abs() - fhd + fr;
    return math.sqrt(math.pow(math.max(qx, 0), 2) + math.pow(math.max(qz, 0), 2)) + math.min(math.max(qx, qz), 0) - fr;
  }

  static double _level = 0;
  static double _ground(double x, double z) {
    final h = _faulted(x, z);
    return h + (_level - h) * _smooth(4, 0, _fieldDist(x, z));
  }

  static double _shadeAt(double x, double z) {
    const e = 0.6;
    final gx = (_ground(x + e, z) - _ground(x - e, z)) / (2 * e);
    final gz = (_ground(x, z + e) - _ground(x, z - e)) / (2 * e);
    final n0 = -gx * 2.2, n2 = -gz * 2.2, l = math.sqrt(n0 * n0 + 1 + n2 * n2);
    return math.max(0, (n0 * -0.55 + 0.62 + n2 * -0.56) / l);
  }

  static _Ground _build() {
    final r = math.Random(1127);
    final p = List<int>.generate(256, (i) => i);
    for (var i = 255; i > 0; i--) {
      final j = r.nextInt(i + 1);
      final t = p[i];
      p[i] = p[j];
      p[j] = t;
    }
    for (var i = 0; i < 512; i++) {
      _perm[i] = p[i & 255];
    }
    _level = _faulted(fx, fz);

    final pos = <double>[], cls = <int>[], sh = <double>[];
    const row = 2.0, step = 0.75; // a lighter scan than the web site's, for a phone
    for (var z = -d; z <= d; z += row) {
      final bend = math.sin(z * 0.013) * 1.8;
      for (var x = -w; x <= w; x += step * (0.7 + r.nextDouble() * 0.6)) {
        final zz = z + bend * (x / w) + (r.nextDouble() - 0.5) * 0.3;
        if ((x / w) * (x / w) + (zz / d) * (zz / d) > 1.04) continue;
        pos
          ..add(x)
          ..add(_ground(x, zz))
          ..add(zz);
        cls.add(_fieldDist(x, zz) < 0 ? 3 : 0);
        sh.add(_shadeAt(x, zz));
      }
    }
    // the scarp: the face the fault opened, a thin wall of points along the trace
    for (var a = -150.0; a <= 150; a += 0.8) {
      final x0 = fd[0] * a, z0 = fd[1] * a;
      if ((x0 / w) * (x0 / w) + (z0 / d) * (z0 / d) > 0.98) continue;
      final low = _faulted(x0 - fn[0] * 0.05, z0 - fn[1] * 0.05);
      final high = _faulted(x0 + fn[0] * 0.05, z0 + fn[1] * 0.05);
      for (var y = low; y < high; y += 0.55) {
        final j = (r.nextDouble() - 0.5) * 0.3;
        pos
          ..add(x0 + fn[0] * j)
          ..add(y)
          ..add(z0 + fn[1] * j);
        cls.add(1);
        sh.add(0.85);
      }
    }
    const faultAt = 28.0;
    return _Ground._(
      Float32List.fromList(pos),
      Uint8List.fromList(cls),
      Float32List.fromList(sh),
      [fd[0] * faultAt, _ground(fd[0] * faultAt, fd[1] * faultAt) + 0.6, fd[1] * faultAt],
      [fx, _level + 0.4, fz],
    );
  }
}

/* ---------- drawing: project every point, sort it into a few colour buckets, draw each bucket at once ---------- */

class _CloudPainter extends CustomPainter {
  _CloudPainter({
    required this.ground,
    required this.palette,
    required this.frame,
    required this.clock,
    required this.yaw,
  }) : super(repaint: frame);

  final _Ground ground;
  final DargPalette palette;
  final ValueNotifier<double> frame;
  final double Function() clock;
  final double Function() yaw;

  static const _levels = 14, _alphas = 4;
  // reused every frame, so drawing allocates nothing per point
  static Float32List _buffer = Float32List(0), _xs = Float32List(0), _ys = Float32List(0);
  static Int16List _bucketOf = Int16List(0);
  static Int32List _counts = Int32List(0);

  // the wave leaves the fault every 7.5 s, crosses the ground in 5.6 s on an ease-in-out, then rests
  static double _waveAt(double t) {
    final k = (t % 7.5) / 5.6;
    if (k > 1) return 999;
    final e = k < 0.5 ? 4 * k * k * k : 1 - math.pow(-2 * k + 2, 3) / 2;
    return e * 200;
  }

  Color _ramp(double v) {
    final stops = [
      Color.lerp(palette.background, palette.pointLo, 0.55)!,
      palette.pointLo,
      palette.pointMid,
      palette.pointHi,
    ];
    const at = [0.0, 0.3, 0.65, 1.0];
    for (var i = 1; i < stops.length; i++) {
      if (v <= at[i]) return Color.lerp(stops[i - 1], stops[i], (v - at[i - 1]) / (at[i] - at[i - 1]))!;
    }
    return stops.last;
  }

  @override
  void paint(Canvas canvas, Size size) {
    final n = ground.length;
    final buckets = _levels * _alphas + _alphas; // the last row of buckets holds the lime field
    if (_xs.length != n) {
      _buffer = Float32List(n * 2);
      _xs = Float32List(n);
      _ys = Float32List(n);
      _bucketOf = Int16List(n);
    }
    if (_counts.length != buckets) _counts = Int32List(buckets);
    final buffer = _buffer, xs = _xs, ys = _ys, bucketOf = _bucketOf, counts = _counts..fillRange(0, buckets, 0);

    // camera: the ground turns under a fixed oblique view; the scene sits a little low in the band
    const pitch = 0.46, dist = 255.0, fov = 0.62;
    final target = [30.0, 44.0, -24.0];
    final a = yaw();
    final eye = [
      target[0] + dist * math.cos(pitch) * math.sin(a),
      target[1] + dist * math.sin(pitch),
      target[2] + dist * math.cos(pitch) * math.cos(a),
    ];
    var zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    final zl = math.sqrt(zx * zx + zy * zy + zz * zz);
    zx /= zl;
    zy /= zl;
    zz /= zl;
    var xx = zz, xz = -zx;
    final xl = math.sqrt(xx * xx + xz * xz);
    xx /= xl;
    xz /= xl;
    final yx = zy * xz, yy = zz * xx - zx * xz, yz = -zy * xx;
    final f = 1 / math.tan(fov / 2), aspect = size.width / size.height;
    const offY = -0.08;
    final near = dist - 170, far = dist + 170;
    final wave = _waveAt(clock());
    final pos = ground.pos;

    double hNorm(double y) => ((y - 30) / 26).clamp(0.0, 1.0);

    for (var i = 0; i < n; i++) {
      final px = pos[i * 3], pz = pos[i * 3 + 2];
      var py = pos[i * 3 + 1];
      final ex = px - _Ground.epi[0], ez = pz - _Ground.epi[1];
      final de = math.sqrt(ex * ex + ez * ez);
      final dw = wave - de;
      final lit = dw >= 0 ? 0.6 * math.exp(-dw / 2.4) + 0.4 * math.exp(-dw / 22) : math.exp(dw / 0.8);
      final front = (de - wave) / 2.2;
      py += 0.9 * math.exp(-front * front);
      final dx = px - eye[0], dy = py - eye[1], dz = pz - eye[2];
      final depth = -(dx * zx + dy * zy + dz * zz);
      if (depth <= 1) {
        bucketOf[i] = -1;
        continue;
      }
      final sx = ((dx * xx + dz * xz) * f / aspect / depth) * 0.5 + 0.5;
      final sy = 1 - (((dx * yx + dy * yy + dz * yz) * f / depth + offY) * 0.5 + 0.5);
      xs[i] = sx * size.width;
      ys[i] = sy * size.height;
      final ex2 = px / (_Ground.w + 4), ez2 = pz / (_Ground.d + 4);
      final edgeR = math.sqrt(ex2 * ex2 + ez2 * ez2);
      final edge = edgeR >= 1 ? 0.0 : (edgeR <= 0.74 ? 1.0 : 1 - ((edgeR - 0.74) / 0.26));
      final cls = ground.cls[i];
      if (cls == 3) {
        final al = ((edge * _alphas).ceil() - 1).clamp(0, _alphas - 1);
        bucketOf[i] = _levels * _alphas + al;
        continue;
      }
      var v = hNorm(pos[i * 3 + 1]) * (0.56 + 0.62 * ground.shade[i]);
      if (cls == 1) v += (1 - v) * 0.45;
      v += (1 - v) * math.min(1, lit * 1.1);
      v = v.clamp(0.0, 1.0);
      final fade = (1 - (depth - near) / (far - near)).clamp(0.3, 1.0);
      final alpha = fade * edge * math.min(1, 0.74 + 0.5 * lit);
      if (alpha < 0.08) {
        bucketOf[i] = -1;
        continue;
      }
      final lv = (v * (_levels - 1)).round();
      final al = ((alpha * _alphas).ceil() - 1).clamp(0, _alphas - 1);
      bucketOf[i] = lv * _alphas + al;
    }
    for (var i = 0; i < n; i++) {
      if (bucketOf[i] >= 0) counts[bucketOf[i]]++;
    }
    // prefix sums give each bucket its slice of the buffer
    final start = Int32List(buckets + 1);
    for (var b = 0; b < buckets; b++) {
      start[b + 1] = start[b] + counts[b];
    }
    final fill = Int32List.fromList(start.sublist(0, buckets));
    for (var i = 0; i < n; i++) {
      final b = bucketOf[i];
      if (b < 0) continue;
      final at = fill[b]++;
      buffer[at * 2] = xs[i];
      buffer[at * 2 + 1] = ys[i];
    }
    final paint = Paint()
      ..strokeCap = StrokeCap.round
      ..strokeWidth = 1.35;
    for (var b = 0; b < buckets; b++) {
      if (counts[b] == 0) continue;
      final al = (b % _alphas + 1) / _alphas;
      if (b >= _levels * _alphas) {
        paint
          ..color = palette.accentFill.withValues(alpha: al)
          ..strokeWidth = 1.6;
      } else {
        paint
          ..color = _ramp((b ~/ _alphas) / (_levels - 1)).withValues(alpha: al)
          ..strokeWidth = 1.35;
      }
      canvas.drawRawPoints(
        PointMode.points,
        Float32List.sublistView(buffer, start[b] * 2, (start[b] + counts[b]) * 2),
        paint,
      );
    }

    // callouts: a leader from a point on the ground to its name; lime marks what was found
    Offset? project(List<double> p) {
      final dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
      final depth = -(dx * zx + dy * zy + dz * zz);
      if (depth <= 1) return null;
      final sx = ((dx * xx + dz * xz) * f / aspect / depth) * 0.5 + 0.5;
      final sy = 1 - (((dx * yx + dy * yy + dz * yz) * f / depth + offY) * 0.5 + 0.5);
      return Offset(sx * size.width, sy * size.height);
    }

    _callout(canvas, size, project(ground.faultAnchor), 'Fay hattı', palette.text.withValues(alpha: 0.6));
    _callout(canvas, size, project(ground.fieldAnchor), 'Toplanma alanı', palette.accent);
  }

  void _callout(Canvas canvas, Size size, Offset? at, String label, Color line) {
    if (at == null) return;
    const leader = 34.0;
    final text = TextPainter(
      text: TextSpan(
        text: label,
        style: TextStyle(fontFamily: kBodyFont, fontSize: 12, fontWeight: FontWeight.w400, color: palette.text),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    final boxW = text.width + 16, boxH = text.height + 8;
    if (at.dx < 12 || at.dx > size.width - 12 || at.dy < leader + boxH + 8 || at.dy > size.height - 16) return;
    final flip = at.dx + boxW > size.width - 8;
    final top = at.dy - leader - boxH;
    final left = flip ? at.dx - boxW : at.dx;
    final hair = Paint()
      ..color = line
      ..strokeWidth = 1;
    canvas.drawLine(at, Offset(at.dx, at.dy - leader), hair);
    canvas.drawRect(Rect.fromLTWH(left, top, boxW, boxH), Paint()..color = palette.background.withValues(alpha: 0.82));
    final edgeX = flip ? left + boxW - 0.5 : left + 0.5;
    canvas.drawLine(Offset(edgeX, top), Offset(edgeX, top + boxH), hair);
    text.paint(canvas, Offset(left + 8, top + 4));
    canvas.drawCircle(at, 5.5, Paint()..color = palette.background.withValues(alpha: 0.7));
    canvas.drawCircle(at, 3.5, Paint()..color = line == palette.accent ? palette.accent : palette.text);
  }

  @override
  bool shouldRepaint(_CloudPainter old) => old.palette != palette;
}
