"""Reference transformer primitives for PiAI's independent GGUF engine.

These small, dependency-free functions define and test the numerical contract
used by the native ARM kernels. They are correctness references, not a fast
full-model runtime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence


class TransformerError(ValueError):
    """Invalid transformer dimensions or numerical input."""


def _same_length(*values):
    lengths = {len(value) for value in values}
    if len(lengths) != 1:
        raise TransformerError("Transformer vectors must have matching lengths.")


def rms_norm(vector: Sequence[float], weight: Sequence[float],
             epsilon: float = 1e-5) -> list[float]:
    """RMSNorm: x / sqrt(mean(x*x) + eps) * learned scale."""
    _same_length(vector, weight)
    if not vector or epsilon <= 0:
        raise TransformerError("RMSNorm requires a non-empty vector and positive epsilon.")
    mean_square = math.fsum(float(x) * float(x) for x in vector) / len(vector)
    scale = 1.0 / math.sqrt(mean_square + epsilon)
    return [float(x) * scale * float(w) for x, w in zip(vector, weight)]


def rope(vector: Sequence[float], position: int, theta: float = 10000.0,
         rotary_dims: int | None = None) -> list[float]:
    """Apply adjacent-pair RoPE to a single attention head."""
    dims = len(vector) if rotary_dims is None else rotary_dims
    if position < 0 or theta <= 0 or dims < 0 or dims > len(vector) or dims % 2:
        raise TransformerError("Invalid RoPE position, theta, or rotary dimension.")
    result = [float(x) for x in vector]
    for i in range(0, dims, 2):
        frequency = theta ** (-i / dims) if dims else 1.0
        angle = position * frequency
        cosine, sine = math.cos(angle), math.sin(angle)
        x, y = result[i], result[i + 1]
        result[i] = x * cosine - y * sine
        result[i + 1] = x * sine + y * cosine
    return result


def softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable softmax."""
    if not logits:
        raise TransformerError("Softmax requires at least one logit.")
    if any(not math.isfinite(float(x)) for x in logits):
        raise TransformerError("Softmax logits must be finite.")
    maximum = max(logits)
    exps = [math.exp(float(x) - maximum) for x in logits]
    total = math.fsum(exps)
    return [value / total for value in exps]


def swiglu(gate: Sequence[float], up: Sequence[float]) -> list[float]:
    """SwiGLU activation: silu(gate) * up."""
    _same_length(gate, up)
    output = []
    for g, u in zip(gate, up):
        g = float(g)
        silu = g / (1.0 + math.exp(-max(-80.0, min(80.0, g))))
        output.append(silu * float(u))
    return output


@dataclass
class KVCache:
    """Per-layer key/value cache for one sequence and one attention head."""
    keys: list[list[float]] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)

    def append(self, key: Sequence[float], value: Sequence[float]) -> None:
        _same_length(key, value)
        if not key:
            raise TransformerError("KV cache entries cannot be empty.")
        if self.keys and (len(key) != len(self.keys[0]) or
                          len(value) != len(self.values[0])):
            raise TransformerError("KV cache head dimensions cannot change.")
        self.keys.append([float(x) for x in key])
        self.values.append([float(x) for x in value])

    def clear(self) -> None:
        self.keys.clear()
        self.values.clear()

    def attend(self, query: Sequence[float], scale: float | None = None) -> list[float]:
        """Single-head causal attention over entries already in the cache."""
        if not self.keys:
            raise TransformerError("Cannot attend with an empty KV cache.")
        if len(query) != len(self.keys[0]):
            raise TransformerError("Query and cached key dimensions differ.")
        factor = (1.0 / math.sqrt(len(query))) if scale is None else float(scale)
        if factor <= 0:
            raise TransformerError("Attention scale must be positive.")
        logits = [math.fsum(float(q) * k for q, k in zip(query, key)) * factor
                  for key in self.keys]
        probabilities = softmax(logits)
        width = len(self.values[0])
        return [math.fsum(probabilities[i] * self.values[i][j]
                          for i in range(len(self.values)))
                for j in range(width)]


def greedy_sample(logits: Sequence[float], banned_ids: Sequence[int] = ()) -> int:
    """Return the highest-logit token ID, excluding requested IDs."""
    if not logits:
        raise TransformerError("Cannot sample an empty vocabulary.")
    banned = set(banned_ids)
    candidates = [(float(value), index) for index, value in enumerate(logits)
                  if index not in banned and math.isfinite(float(value))]
    if not candidates:
        raise TransformerError("No finite, unmasked token logits are available.")
    return max(candidates, key=lambda item: (item[0], -item[1]))[1]
