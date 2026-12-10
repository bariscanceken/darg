"""The phone's E5 encoder in numpy: reads the exported int8 model file and computes a query vector.

This is the reference for mobile/lib/edge/encoder.dart (same file, same arithmetic, same erf approximation); the
offline answer algorithm is measured with it, so the numbers in the report are the phone's numbers.

Model file (little endian): b"DE5Q", u32 version, u32 vocab, hidden, layers, heads, intermediate, positions;
version 2 adds f32 LayerNorm epsilon and u32 head (0: mean-pooled vector, 1: a score from the first token); then
tensors in this order, each matrix as int8 rows + one float32 scale per row (value = int8 x scale), each vector as
float32: word embeddings, position embeddings (float32 matrix), token-type row, embedding LayerNorm (gamma, beta);
per layer: query, key, value, attention output (matrix + bias), LayerNorm, intermediate (matrix + bias), output
(matrix + bias), LayerNorm; with a score head: dense (matrix + bias), output weights (vector) and bias (1 float).
Version 1 is the E5 query encoder (epsilon 1e-12, vector); version 2 also holds the reranker (src.edge.export_reranker:
a cross-encoder scoring "<s> question </s></s> section: sentence </s>").
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"DE5Q"
VERSION = 1
SCORE_VERSION = 2
LAYER_NORM_EPS = 1e-12


def erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7); the phone uses the same formula."""
    sign = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-a * a)
    return sign * y


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = LAYER_NORM_EPS) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + eps) * gamma + beta


@dataclass
class Layer:
    q: np.ndarray
    q_bias: np.ndarray
    k: np.ndarray
    k_bias: np.ndarray
    v: np.ndarray
    v_bias: np.ndarray
    o: np.ndarray
    o_bias: np.ndarray
    ln1: tuple[np.ndarray, np.ndarray]
    up: np.ndarray
    up_bias: np.ndarray
    down: np.ndarray
    down_bias: np.ndarray
    ln2: tuple[np.ndarray, np.ndarray]


class Encoder:
    def __init__(self, path: Path):
        data = Path(path).read_bytes()
        if data[:4] != MAGIC:
            raise ValueError(f"{path} is not a DARG E5 model file")
        self.offset = 4
        version, self.vocab, self.hidden, self.layers_count, self.heads, self.intermediate, self.positions = \
            struct.unpack_from("<7I", data, self.offset)
        if version not in (VERSION, SCORE_VERSION):
            raise ValueError(f"model file version {version}, expected {VERSION} or {SCORE_VERSION}")
        self.offset += 28
        self.eps, self.head = LAYER_NORM_EPS, 0
        if version == SCORE_VERSION:
            eps, self.head = struct.unpack_from("<fI", data, self.offset)
            self.eps = float(eps)
            self.offset += 8
        self.data = data
        h, i = self.hidden, self.intermediate
        self.word = self._matrix(self.vocab, h)
        self.position = self._floats(self.positions * h).reshape(self.positions, h)
        self.token_type = self._floats(h)
        self.embedding_ln = (self._floats(h), self._floats(h))
        self.layers = []
        for _ in range(self.layers_count):
            q, qb = self._matrix(h, h), self._floats(h)
            k, kb = self._matrix(h, h), self._floats(h)
            v, vb = self._matrix(h, h), self._floats(h)
            o, ob = self._matrix(h, h), self._floats(h)
            ln1 = (self._floats(h), self._floats(h))
            up, upb = self._matrix(i, h), self._floats(i)
            down, downb = self._matrix(h, i), self._floats(h)
            ln2 = (self._floats(h), self._floats(h))
            self.layers.append(Layer(q, qb, k, kb, v, vb, o, ob, ln1, up, upb, down, downb, ln2))
        if self.head:
            self.dense, self.dense_bias = self._matrix(h, h), self._floats(h)
            self.out, self.out_bias = self._floats(h), float(self._floats(1)[0])
        if self.offset != len(data):
            raise ValueError("model file has trailing bytes")
        del self.data

    def _floats(self, count: int) -> np.ndarray:
        values = np.frombuffer(self.data, dtype="<f4", count=count, offset=self.offset).astype(np.float32)
        self.offset += 4 * count
        return values

    def _matrix(self, rows: int, cols: int) -> np.ndarray:
        q = np.frombuffer(self.data, dtype=np.int8, count=rows * cols, offset=self.offset).reshape(rows, cols)
        self.offset += rows * cols
        scales = self._floats(rows)
        return q.astype(np.float32) * scales[:, None]

    def encode_ids(self, ids: list[int]) -> np.ndarray:
        """Mean-pooled, L2-normalised vector of one token sequence (no padding)."""
        pooled = self.hidden_states(ids).mean(0)
        return (pooled / np.linalg.norm(pooled)).astype(np.float32)

    def score_ids(self, ids: list[int]) -> float:
        """The score head on the first token (the reranker's relevance logit for a sentence pair)."""
        first = self.hidden_states(ids)[0]
        return float(np.tanh(first @ self.dense.T + self.dense_bias) @ self.out + self.out_bias)

    def hidden_states(self, ids: list[int]) -> np.ndarray:
        n = len(ids)
        x = self.word[ids] + self.position[:n] + self.token_type
        x = layer_norm(x, *self.embedding_ln, self.eps)
        head = self.hidden // self.heads
        for layer in self.layers:
            q = (x @ layer.q.T + layer.q_bias).reshape(n, self.heads, head).transpose(1, 0, 2)
            k = (x @ layer.k.T + layer.k_bias).reshape(n, self.heads, head).transpose(1, 0, 2)
            v = (x @ layer.v.T + layer.v_bias).reshape(n, self.heads, head).transpose(1, 0, 2)
            scores = q @ k.transpose(0, 2, 1) / np.sqrt(head)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            attention = scores / scores.sum(-1, keepdims=True)
            context = (attention @ v).transpose(1, 0, 2).reshape(n, self.hidden)
            x = layer_norm(x + context @ layer.o.T + layer.o_bias, *layer.ln1, self.eps)
            up = gelu(x @ layer.up.T + layer.up_bias)
            x = layer_norm(x + up @ layer.down.T + layer.down_bias, *layer.ln2, self.eps)
        return x
