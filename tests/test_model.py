"""Tests for GGUF decoder metadata and tensor layout contracts."""
import unittest

from piai.native.model import (
    ModelError, build_tokenizer, load_decoder_config, validate_decoder_tensors,
)


class DecoderModelTests(unittest.TestCase):
    def metadata(self):
        data = {
            "general.architecture": "qwen2",
            "qwen2.context_length": 2048,
            "qwen2.embedding_length": 64,
            "qwen2.block_count": 2,
            "qwen2.feed_forward_length": 128,
            "qwen2.attention.head_count": 4,
            "qwen2.attention.head_count_kv": 2,
            "qwen2.rope.dimension_count": 16,
            "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
            "tokenizer.ggml.tokens": ["a", "b", "<s>"],
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.bos_token_id": 2,
        }
        return data

    def test_reads_qwen_dimensions(self):
        config = load_decoder_config(self.metadata())
        self.assertEqual(config.head_dimension, 16)
        self.assertEqual(config.kv_heads, 2)
        self.assertEqual(config.vocabulary_size, 3)
        self.assertAlmostEqual(config.rms_epsilon, 1e-6)

    def test_rejects_invalid_head_divisibility(self):
        metadata = self.metadata()
        metadata["qwen2.embedding_length"] = 63
        with self.assertRaises(ModelError):
            load_decoder_config(metadata)

    def test_rejects_unsupported_architecture(self):
        metadata = self.metadata()
        metadata["general.architecture"] = "unknown"
        with self.assertRaises(ModelError):
            load_decoder_config(metadata)

    def test_requires_every_transformer_tensor(self):
        config = load_decoder_config(self.metadata())
        names = {"token_embd.weight", "output_norm.weight", "output.weight"}
        with self.assertRaisesRegex(ModelError, "layer 0 is incomplete"):
            validate_decoder_tensors(config, names)

    def test_accepts_complete_layer_tensor_names(self):
        config = load_decoder_config(self.metadata())
        names = {"token_embd.weight", "output_norm.weight", "output.weight"}
        suffixes = (
            "attn_norm.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_output.weight", "ffn_norm.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        )
        for layer in range(config.block_count):
            names.update(f"blk.{layer}.{suffix}" for suffix in suffixes)
        validate_decoder_tensors(config, names)

    def test_builds_tokenizer_from_metadata(self):
        tokenizer = build_tokenizer(self.metadata())
        self.assertEqual(tokenizer.bos_id, 2)


if __name__ == "__main__":
    unittest.main()
