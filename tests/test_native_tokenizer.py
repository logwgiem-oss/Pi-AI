"""Tests for PiAI's independent GGUF tokenizer."""
import unittest

from piai.native.tokenizer import GGUFTokenizer, TokenizerError, _split_bpe_pieces


class TokenizerTests(unittest.TestCase):
    def test_byte_level_bpe_round_trip(self):
        # The merge table is intentionally tiny: "h" + "i" -> "hi".
        metadata = {
            "tokenizer.ggml.tokens": ["h", "i", "hi", "<unk>", "<s>", "</s>"],
            "tokenizer.ggml.scores": [0.0] * 6,
            "tokenizer.ggml.merges": ["h i"],
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.unknown_token_id": 3,
            "tokenizer.ggml.bos_token_id": 4,
            "tokenizer.ggml.eos_token_id": 5,
            "tokenizer.ggml.add_bos_token": True,
            "tokenizer.ggml.add_eos_token": True,
        }
        tokenizer = GGUFTokenizer.from_metadata(metadata)
        self.assertEqual(tokenizer.encode("hi"), [4, 2, 5])
        self.assertEqual(tokenizer.decode([2]), "hi")

    def test_bpe_pretokenizer_preserves_every_character(self):
        samples = [
            "Hello, world!\nHow are you?",
            "Tabs\tand carriage returns\r",
            "Unicode: café — Ελληνικά — 日本語 — 🙂",
            "Combining marks: e\\u0301 and zero-width: \\u200b",
            "Control characters: \\x00\\x01",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                pieces = _split_bpe_pieces(sample)
                self.assertEqual("".join(pieces), sample)
                self.assertTrue(all(pieces))

    def test_missing_vocabulary_rejected(self):
        with self.assertRaises(TokenizerError):
            GGUFTokenizer.from_metadata({})

    def test_out_of_range_id_rejected(self):
        metadata = {
            "tokenizer.ggml.tokens": ["a"],
            "tokenizer.ggml.bos_token_id": 8,
        }
        with self.assertRaises(TokenizerError):
            GGUFTokenizer.from_metadata(metadata)


if __name__ == "__main__":
    unittest.main()
