/// The phone's E5 encoder: reads the exported int8 model (src/edge/export_model.py) and embeds a question.
///
/// Same file format and arithmetic as the numpy reference src/edge/encoder.py (BERT: embeddings + LayerNorm,
/// 12 x [self-attention, LayerNorm, GELU feed-forward, LayerNorm], mean pooling, L2 normalisation). Weights are
/// stored as int8 rows with one float32 scale per row and expanded to float32 when loading (~85 MB); the word table
/// stays int8 and only the rows of the question's tokens are expanded. Matrix products use Float32x4 (SIMD).
library;

import 'dart:math' as math;
import 'dart:typed_data';

const _magic = 'DE5Q';
const _version = 1;
const _layerNormEps = 1e-12;

class _Linear {
  _Linear(this.weights, this.bias, this.outputs, this.inputs);

  final Float32x4List weights; // outputs rows of inputs/4 lanes
  final Float32List bias;
  final int outputs, inputs;

  /// y[t] = x[t] W^T + b for the n rows of x.
  Float32List apply(Float32List x, int n) {
    final lanes = inputs ~/ 4;
    final xv = Float32x4List.view(x.buffer, x.offsetInBytes, n * lanes);
    final y = Float32List(n * outputs);
    for (var t = 0; t < n; t++) {
      final xBase = t * lanes;
      for (var o = 0; o < outputs; o++) {
        final wBase = o * lanes;
        var acc = Float32x4.zero();
        for (var k = 0; k < lanes; k++) {
          acc += xv[xBase + k] * weights[wBase + k];
        }
        y[t * outputs + o] = acc.x + acc.y + acc.z + acc.w + bias[o];
      }
    }
    return y;
  }
}

class _Layer {
  _Layer(this.q, this.k, this.v, this.o, this.ln1, this.up, this.down, this.ln2);
  final _Linear q, k, v, o, up, down;
  final (Float32List, Float32List) ln1, ln2;
}

class _Reader {
  _Reader(this.bytes) : data = ByteData.sublistView(bytes);
  final Uint8List bytes;
  final ByteData data;
  int offset = 0;

  int u32() {
    final value = data.getUint32(offset, Endian.little);
    offset += 4;
    return value;
  }

  Float32List floats(int count) {
    final out = Float32List(count);
    for (var i = 0; i < count; i++) {
      out[i] = data.getFloat32(offset + 4 * i, Endian.little);
    }
    offset += 4 * count;
    return out;
  }

  /// int8 rows + float32 row scales (value = int8 x scale).
  (Int8List, Float32List) quantized(int rows, int cols) {
    final values = Int8List.sublistView(bytes, offset, offset + rows * cols);
    offset += rows * cols;
    return (values, floats(rows));
  }

  _Linear linear(int rows, int cols) {
    final (values, scales) = quantized(rows, cols);
    final weights = Float32List(rows * cols);
    for (var r = 0; r < rows; r++) {
      final scale = scales[r];
      final base = r * cols;
      for (var c = 0; c < cols; c++) {
        weights[base + c] = values[base + c] * scale;
      }
    }
    return _Linear(Float32x4List.view(weights.buffer), floats(rows), rows, cols);
  }
}

class E5Encoder {
  E5Encoder._(
    this.vocab,
    this.hidden,
    this.heads,
    this.intermediate,
    this.positions,
    this._words,
    this._wordScales,
    this._position,
    this._tokenType,
    this._embeddingNorm,
    this._layers,
  );

  factory E5Encoder.fromBytes(Uint8List bytes) {
    if (bytes.length < 32 || String.fromCharCodes(bytes.sublist(0, 4)) != _magic) {
      throw const FormatException('not a DARG E5 model file');
    }
    final reader = _Reader(bytes)..offset = 4;
    final version = reader.u32();
    if (version != _version) throw FormatException('model file version $version, expected $_version');
    final vocab = reader.u32(), hidden = reader.u32(), layers = reader.u32(), heads = reader.u32();
    final intermediate = reader.u32(), positions = reader.u32();
    final (words, wordScales) = reader.quantized(vocab, hidden);
    final position = reader.floats(positions * hidden);
    final tokenType = reader.floats(hidden);
    final embeddingNorm = (reader.floats(hidden), reader.floats(hidden));
    final list = <_Layer>[];
    for (var n = 0; n < layers; n++) {
      final q = reader.linear(hidden, hidden), k = reader.linear(hidden, hidden), v = reader.linear(hidden, hidden);
      final o = reader.linear(hidden, hidden);
      final ln1 = (reader.floats(hidden), reader.floats(hidden));
      final up = reader.linear(intermediate, hidden), down = reader.linear(hidden, intermediate);
      final ln2 = (reader.floats(hidden), reader.floats(hidden));
      list.add(_Layer(q, k, v, o, ln1, up, down, ln2));
    }
    if (reader.offset != bytes.length) throw const FormatException('model file has trailing bytes');
    return E5Encoder._(
      vocab,
      hidden,
      heads,
      intermediate,
      positions,
      words,
      wordScales,
      position,
      tokenType,
      embeddingNorm,
      list,
    );
  }

  final int vocab, hidden, heads, intermediate, positions;
  final Int8List _words;
  final Float32List _wordScales, _position, _tokenType;
  final (Float32List, Float32List) _embeddingNorm;
  final List<_Layer> _layers;

  static void _layerNorm(Float32List x, int n, int h, (Float32List, Float32List) norm) {
    final (gamma, beta) = norm;
    for (var t = 0; t < n; t++) {
      final base = t * h;
      var mean = 0.0;
      for (var c = 0; c < h; c++) {
        mean += x[base + c];
      }
      mean /= h;
      var variance = 0.0;
      for (var c = 0; c < h; c++) {
        final d = x[base + c] - mean;
        variance += d * d;
      }
      final inv = 1 / math.sqrt(variance / h + _layerNormEps);
      for (var c = 0; c < h; c++) {
        x[base + c] = (x[base + c] - mean) * inv * gamma[c] + beta[c];
      }
    }
  }

  /// Abramowitz & Stegun 7.1.26, as in src/edge/encoder.py.
  static double _erf(double x) {
    final sign = x < 0 ? -1.0 : 1.0;
    final a = x.abs();
    final t = 1 / (1 + 0.3275911 * a);
    final y =
        1 -
        (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
            t *
            math.exp(-a * a);
    return sign * y;
  }

  /// Mean-pooled, L2-normalised vector of one token sequence (no padding); ids must be < [positions] long.
  Float32List encodeIds(List<int> ids) {
    final n = ids.length, h = hidden;
    if (n > positions) throw ArgumentError('at most $positions tokens');
    var x = Float32List(n * h);
    for (var t = 0; t < n; t++) {
      final row = ids[t] * h;
      final scale = _wordScales[ids[t]];
      for (var c = 0; c < h; c++) {
        x[t * h + c] = _words[row + c] * scale + _position[t * h + c] + _tokenType[c];
      }
    }
    _layerNorm(x, n, h, _embeddingNorm);
    final headSize = h ~/ heads;
    final scaleScores = 1 / math.sqrt(headSize);
    final weights = List<double>.filled(n, 0);
    for (final layer in _layers) {
      final q = layer.q.apply(x, n), k = layer.k.apply(x, n), v = layer.v.apply(x, n);
      final context = Float32List(n * h);
      for (var head = 0; head < heads; head++) {
        final base = head * headSize;
        for (var i = 0; i < n; i++) {
          var maximum = double.negativeInfinity;
          for (var j = 0; j < n; j++) {
            var dot = 0.0;
            for (var d = 0; d < headSize; d++) {
              dot += q[i * h + base + d] * k[j * h + base + d];
            }
            weights[j] = dot * scaleScores;
            if (weights[j] > maximum) maximum = weights[j];
          }
          var sum = 0.0;
          for (var j = 0; j < n; j++) {
            weights[j] = math.exp(weights[j] - maximum);
            sum += weights[j];
          }
          for (var d = 0; d < headSize; d++) {
            var value = 0.0;
            for (var j = 0; j < n; j++) {
              value += weights[j] * v[j * h + base + d];
            }
            context[i * h + base + d] = value / sum;
          }
        }
      }
      final attention = layer.o.apply(context, n);
      for (var i = 0; i < attention.length; i++) {
        attention[i] += x[i];
      }
      _layerNorm(attention, n, h, layer.ln1);
      x = attention;
      final up = layer.up.apply(x, n);
      for (var i = 0; i < up.length; i++) {
        final value = up[i];
        up[i] = 0.5 * value * (1 + _erf(value / math.sqrt2));
      }
      final down = layer.down.apply(up, n);
      for (var i = 0; i < down.length; i++) {
        down[i] += x[i];
      }
      _layerNorm(down, n, h, layer.ln2);
      x = down;
    }
    final pooled = Float32List(h);
    var norm = 0.0;
    for (var c = 0; c < h; c++) {
      var sum = 0.0;
      for (var t = 0; t < n; t++) {
        sum += x[t * h + c];
      }
      pooled[c] = sum / n;
    }
    for (var c = 0; c < h; c++) {
      norm += pooled[c] * pooled[c];
    }
    norm = math.sqrt(norm);
    for (var c = 0; c < h; c++) {
      pooled[c] = pooled[c] / norm;
    }
    return pooled;
  }
}
