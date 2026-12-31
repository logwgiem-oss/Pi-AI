"""Regression tests for byte-level BPE pre-tokenization."""
import unittest

from piai.native.tokenizer import _split_bpe_pieces


class BPEPreTokenizationTests(unittest.TestCase):
    def test_splits_words_punctuation_and_leading_space(self):
        self.assertEqual(
            _split_bpe_pieces("Hello, world!"),
            ["Hello", ",", " world", "!"],
        )

    def test_keeps_common_contractions_together(self):
        self.assertEqual(
            _split_bpe_pieces("I'm sure we'll try."),
            ["I", "'m", " sure", " we", "'ll", " try", "."],
        )

    def test_preserves_unicode_and_whitespace(self):
        text = "Café 🙂  PiAI"
        pieces = _split_bpe_pieces(text)
        self.assertEqual("".join(pieces), text)
        self.assertEqual(pieces, ["Café", " 🙂", " ", " PiAI"])


if __name__ == "__main__":
    unittest.main()
