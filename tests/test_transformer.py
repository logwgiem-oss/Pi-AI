"""Numerical tests for PiAI's independent transformer primitives."""
import math
import unittest

from piai.native.transformer import (
    KVCache, TransformerError, greedy_sample, rms_norm, rope, softmax, swiglu,
)


class TransformerPrimitiveTests(unittest.TestCase):
    def test_rms_norm(self):
        result = rms_norm([3.0, 4.0], [1.0, 1.0], epsilon=1e-12)
        self.assertAlmostEqual(result[0], 3.0 / math.sqrt(12.5))
        self.assertAlmostEqual(result[1], 4.0 / math.sqrt(12.5))

    def test_rope_position_zero_is_identity(self):
        self.assertEqual(rope([1.0, 2.0, 3.0, 4.0], 0),
                         [1.0, 2.0, 3.0, 4.0])

    def test_rope_rotates_pairs(self):
        result = rope([1.0, 0.0], 1, theta=1.0)
        self.assertAlmostEqual(result[0], math.cos(1.0))
        self.assertAlmostEqual(result[1], math.sin(1.0))

    def test_softmax_is_stable_and_normalized(self):
        result = softmax([1000.0, 1001.0])
        self.assertAlmostEqual(sum(result), 1.0)
        self.assertGreater(result[1], result[0])

    def test_swiglu(self):
        result = swiglu([0.0, 1.0], [2.0, 3.0])
        self.assertEqual(result[0], 0.0)
        self.assertAlmostEqual(result[1], 3.0 / (1.0 + math.exp(-1.0)))

    def test_kv_cache_attention(self):
        cache = KVCache()
        cache.append([1.0, 0.0], [2.0, 4.0])
        cache.append([0.0, 1.0], [6.0, 8.0])
        result = cache.attend([1.0, 0.0], scale=1.0)
        probability = math.exp(1.0) / (math.exp(1.0) + 1.0)
        self.assertAlmostEqual(result[0], 2.0 * probability + 6.0 * (1-probability))
        self.assertAlmostEqual(result[1], 4.0 * probability + 8.0 * (1-probability))

    def test_cache_clear(self):
        cache = KVCache()
        cache.append([1.0], [2.0])
        cache.clear()
        self.assertEqual(cache.keys, [])
        self.assertEqual(cache.values, [])

    def test_greedy_sample_masks_and_breaks_ties_lowest_first(self):
        self.assertEqual(greedy_sample([3.0, 3.0, 9.0], banned_ids=[2]), 0)

    def test_invalid_shapes_are_rejected(self):
        with self.assertRaises(TransformerError):
            rms_norm([1.0], [1.0, 2.0])
        with self.assertRaises(TransformerError):
            rope([1.0, 2.0, 3.0], 0)
        with self.assertRaises(TransformerError):
            KVCache().attend([1.0])


if __name__ == "__main__":
    unittest.main()
