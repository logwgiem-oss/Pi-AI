"""Tests for hardware detection and conservative memory planning."""
import unittest
from piai.hardware import model_advice, runtime_plan


class HardwareTests(unittest.TestCase):
    def test_tiny_memory_recommends_online_mode(self):
        self.assertIn("very limited RAM", model_advice(512))

    def test_missing_memory_is_safe(self):
        self.assertFalse(runtime_plan(0, 0, 339, 4)["can_load"])

    def test_rejects_load_when_available_memory_is_low(self):
        plan = runtime_plan(4096, 500, 339, 4)
        self.assertFalse(plan["can_load"])
        self.assertIn("Not enough", plan["reason"])

    def test_uses_smaller_context_on_low_memory(self):
        plan = runtime_plan(2048, 1500, 339, 4)
        self.assertTrue(plan["can_load"])
        self.assertEqual(plan["n_ctx"], 512)
        self.assertEqual(plan["n_batch"], 16)

    def test_caps_threads(self):
        plan = runtime_plan(8192, 7000, 339, 12)
        self.assertTrue(plan["can_load"])
        self.assertEqual(plan["n_threads"], 4)


if __name__ == "__main__":
    unittest.main()
