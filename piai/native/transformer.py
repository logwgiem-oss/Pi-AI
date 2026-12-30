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

def rope_neox(vector: Sequence[float], position: int, theta: float = 10000.0,
              rotary_dims: int | None = None) -> list[float]:
    """Apply split-half (NeoX/LLaMA) rotary embeddings to one attention head."""
    dims = len(vector) if rotary_dims is None else rotary_dims
    if position < 0 or theta <= 0 or dims < 0 or dims > len(vector) or dims % 2:
        raise TransformerError("Invalid RoPE position, theta, or rotary dimension.")
    result = [float(x) for x in vector]
    half = dims // 2
    for i in range(half):
        angle = position * theta ** (-2.0 * i / dims)
        c, s = math.cos(angle), math.sin(angle)
        x, y = result[i], result[i + half]
        result[i] = x * c - y * s
        result[i + half] = x * s + y * c
    return result


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    _same_length(left, right)
    return math.fsum(float(a) * float(b) for a, b in zip(left, right))


def _add_in_place(target: list[float], values: Sequence[float]) -> None:
    _same_length(target, values)
    for i, value in enumerate(values):
        target[i] += float(value)


class Decoder:
    """Correctness-first LLaMA/Qwen2 decoder using PiAI's own GGUF tensor store.

    This implementation intentionally favours transparent reference arithmetic
    over speed. It executes one token at a time and retains per-layer KV state.
    """
    def __init__(self, store, config):
        self.store, self.config = store, config
        self.position = 0
        self.keys = [[[] for _ in range(config.kv_heads)]
                     for _ in range(config.block_count)]
        self.values = [[[] for _ in range(config.kv_heads)]
                       for _ in range(config.block_count)]
        self._embedding = store.descriptor("token_embd.weight")
        self._output_name = "output.weight" if "output.weight" in store.names() else "token_embd.weight"
        self._theta = float(store.metadata.get(config.architecture + ".rope.freq_base", 10000.0))
        self._head_dim = config.head_dimension
        if config.embedding_length != config.attention_heads * self._head_dim:
            raise TransformerError("Invalid attention head dimensions.")

    def reset(self):
        self.position = 0
        self.keys = [[[] for _ in range(self.config.kv_heads)]
                     for _ in range(self.config.block_count)]
        self.values = [[[] for _ in range(self.config.kv_heads)]
                       for _ in range(self.config.block_count)]

    def _linear(self, name, vector):
        return self.store.linear(name, vector)

    def _norm(self, vector, name):
        return rms_norm(vector, self.store.vector(name), self.config.rms_epsilon)

    def _head(self, vector, head):
        start = head * self._head_dim
        return vector[start:start + self._head_dim]

    def forward(self, token_id: int) -> list[float]:
        cfg = self.config
        if not 0 <= token_id < cfg.vocabulary_size:
            raise TransformerError("Input token ID is outside the vocabulary.")
        if self.position >= cfg.context_length:
            raise TransformerError("Model context length exceeded; reset the decoder.")
        # GGUF embedding matrices are [embedding, vocabulary].
        emb = self.store.descriptor("token_embd.weight")
        if len(emb["shape"]) != 2 or emb["shape"][0] != cfg.embedding_length:
            raise TransformerError("Token embedding tensor shape does not match model metadata.")
        width, vocab = emb["shape"]
        if token_id >= vocab:
            raise TransformerError("Token ID exceeds embedding vocabulary.")
        # Each token embedding is one contiguous ne[0]-wide row.
        x = self.store.slice_values("token_embd.weight", token_id * width, width)
        if len(x) != cfg.embedding_length:
            raise TransformerError("Token embedding lookup returned an invalid vector.")

        for layer in range(cfg.block_count):
            p = f"blk.{layer}."
            residual = x
            norm = self._norm(x, p + "attn_norm.weight")
            q = self._linear(p + "attn_q.weight", norm)
            k = self._linear(p + "attn_k.weight", norm)
            v = self._linear(p + "attn_v.weight", norm)
            q_heads = [rope_neox(self._head(q, h), self.position, self._theta,
                                 cfg.rope_dimensions) for h in range(cfg.attention_heads)]
            k_heads = [rope_neox(self._head(k, h), self.position, self._theta,
                                 cfg.rope_dimensions) for h in range(cfg.kv_heads)]
            v_heads = [self._head(v, h) for h in range(cfg.kv_heads)]
            attended = []
            for h in range(cfg.attention_heads):
                kh = h // (cfg.attention_heads // cfg.kv_heads)
                self.keys[layer][kh].append(k_heads[kh])
                self.values[layer][kh].append(v_heads[kh])
                cache = KVCache(self.keys[layer][kh], self.values[layer][kh])
                attended.extend(cache.attend(q_heads[h]))
            projected = self._linear(p + "attn_output.weight", attended)
            _add_in_place(residual, projected)
            x = residual

            residual = x
            norm = self._norm(x, p + "ffn_norm.weight")
            gate = self._linear(p + "ffn_gate.weight", norm)
            up = self._linear(p + "ffn_up.weight", norm)
            hidden = swiglu(gate, up)
            down = self._linear(p + "ffn_down.weight", hidden)
            _add_in_place(residual, down)
            x = residual

        x = self._norm(x, "output_norm.weight")
        logits = self._linear(self._output_name, x)
        self.position += 1
        return logits

