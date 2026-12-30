"""Architecture metadata and tensor-contract validation for GGUF decoder models."""
from __future__ import annotations

from dataclasses import dataclass

from .tokenizer import GGUFTokenizer, TokenizerError


class ModelError(ValueError):
    """GGUF metadata does not describe a supported decoder model."""


@dataclass(frozen=True)
class DecoderConfig:
    architecture: str
    context_length: int
    embedding_length: int
    block_count: int
    feed_forward_length: int
    attention_heads: int
    kv_heads: int
    rope_dimensions: int
    rms_epsilon: float
    vocabulary_size: int

    @property
    def head_dimension(self) -> int:
        return self.embedding_length // self.attention_heads


def _positive(metadata, key, *, default=None):
    value = metadata.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ModelError(f"Missing or invalid GGUF model setting: {key}.")
    return int(value)


def load_decoder_config(metadata) -> DecoderConfig:
    """Read common LLaMA/Qwen2-family decoder dimensions from GGUF metadata."""
    architecture = metadata.get("general.architecture")
    if architecture not in ("llama", "qwen2", "smollm"):
        raise ModelError(f"Unsupported decoder architecture: {architecture!r}.")
    prefix = architecture + "."
    embedding = _positive(metadata, prefix + "embedding_length")
    heads = _positive(metadata, prefix + "attention.head_count")
    kv_heads = _positive(metadata, prefix + "attention.head_count_kv", default=heads)
    if embedding % heads:
        raise ModelError("Embedding length must be divisible by the attention head count.")
    if heads % kv_heads:
        raise ModelError("Attention head count must be divisible by KV head count.")
    rope_dims = _positive(metadata, prefix + "rope.dimension_count",
                          default=embedding // heads)
    if rope_dims > embedding // heads or rope_dims % 2:
        raise ModelError("RoPE dimensions must be even and fit inside one attention head.")
    epsilon = metadata.get(prefix + "attention.layer_norm_rms_epsilon", 1e-5)
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ModelError("Invalid RMS normalization epsilon.")
    return DecoderConfig(
        architecture=architecture,
        context_length=_positive(metadata, prefix + "context_length"),
        embedding_length=embedding,
        block_count=_positive(metadata, prefix + "block_count"),
        feed_forward_length=_positive(metadata, prefix + "feed_forward_length"),
        attention_heads=heads,
        kv_heads=kv_heads,
        rope_dimensions=rope_dims,
        rms_epsilon=float(epsilon),
        vocabulary_size=len(metadata.get("tokenizer.ggml.tokens", [])),
    )


def validate_decoder_tensors(config: DecoderConfig, tensor_names) -> None:
    """Reject incomplete layer sets before inference allocates its working state."""
    names = set(tensor_names)
    required = {
        "token_embd.weight", "output_norm.weight",
    }
    missing = sorted(required - names)
    if missing:
        raise ModelError("GGUF is missing required tensors: " + ", ".join(missing))
    if "output.weight" not in names and "token_embd.weight" not in names:
        raise ModelError("GGUF has no output projection or tied token embeddings.")
    for layer in range(config.block_count):
        prefix = f"blk.{layer}."
        layer_required = (
            "attn_norm.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_output.weight", "ffn_norm.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        )
        absent = [prefix + suffix for suffix in layer_required
                  if prefix + suffix not in names]
        if absent:
            raise ModelError(
                f"GGUF layer {layer} is incomplete: " + ", ".join(absent)
            )



def validate_decoder_shapes(config: DecoderConfig, tensors) -> None:
    """Validate GGUF tensor dimensions against the decoder configuration."""
    def shape(name):
        try:
            return tuple(tensors[name]["shape"])
        except KeyError as exc:
            raise ModelError(f"GGUF is missing tensor: {name}.") from exc

    width = config.embedding_length
    head_width = config.head_dimension
    kv_width = config.kv_heads * head_width
    vocab = config.vocabulary_size
    if vocab <= 0:
        raise ModelError("GGUF tokenizer vocabulary is empty.")
    expected = {
        "token_embd.weight": (width, vocab),
        "output_norm.weight": (width,),
    }
    if "output.weight" in tensors:
        expected["output.weight"] = (width, vocab)
    for layer in range(config.block_count):
        p = f"blk.{layer}."
        expected.update({
            p + "attn_norm.weight": (width,),
            p + "attn_q.weight": (width, width),
            p + "attn_k.weight": (width, kv_width),
            p + "attn_v.weight": (width, kv_width),
            p + "attn_output.weight": (width, width),
            p + "ffn_norm.weight": (width,),
            p + "ffn_gate.weight": (width, config.feed_forward_length),
            p + "ffn_up.weight": (width, config.feed_forward_length),
            p + "ffn_down.weight": (config.feed_forward_length, width),
        })
    for name, wanted in expected.items():
        actual = shape(name)
        if actual != wanted:
            raise ModelError(
                f"GGUF tensor {name} has shape {actual}; expected {wanted}."
            )


def build_tokenizer(metadata) -> GGUFTokenizer:
    """Create PiAI's tokenizer and normalize tokenizer errors for model loading."""
    try:
        return GGUFTokenizer(metadata)
    except (TokenizerError, TypeError, ValueError) as exc:
        raise ModelError(f"GGUF tokenizer metadata is unsupported: {exc}") from exc
