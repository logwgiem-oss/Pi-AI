"""Tests for the llama.cpp-backed local chat engine."""
import sys
import types
import unittest
from unittest.mock import Mock, patch

from piai.engine import LocalEngine


class FakeLlama:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat_result = {"choices": [{"message": {"content": "Hello from native runtime"}}]}
        self.completion_result = {"choices": [{"text": "generated text"}]}

    def create_chat_completion(self, **kwargs):
        self.chat_args = kwargs
        return self.chat_result

    def create_completion(self, **kwargs):
        self.completion_args = kwargs
        return self.completion_result


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.module = types.ModuleType("llama_cpp")
        self.module.Llama = FakeLlama
        self.temp = patch.dict(sys.modules, {"llama_cpp": self.module})
        self.temp.start()
        self.addCleanup(self.temp.stop)

    def test_start_loads_gguf_with_native_cpu_runtime(self):
        from pathlib import Path
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".gguf") as model_file:
            engine = LocalEngine()
            engine.start(model_file.name)
            self.assertIsInstance(engine.model, FakeLlama)
            self.assertEqual(engine.model.kwargs["n_gpu_layers"], 0)
            self.assertTrue(engine.model.kwargs["use_mmap"])
            self.assertEqual(engine.model_path, Path(model_file.name).resolve())

    def test_chat_passes_multi_turn_messages_to_runtime(self):
        engine = LocalEngine()
        engine.model = FakeLlama()
        messages = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ]
        self.assertEqual(engine.chat(messages), "Hello from native runtime")
        self.assertEqual(engine.model.chat_args["messages"], messages)

    def test_generate_uses_native_completion(self):
        engine = LocalEngine()
        engine.model = FakeLlama()
        self.assertEqual(engine.generate("Prompt", max_new_tokens=12), "generated text")
        self.assertEqual(engine.model.completion_args["max_tokens"], 12)

    def test_chat_rejects_invalid_roles(self):
        engine = LocalEngine()
        engine.model = FakeLlama()
        with self.assertRaises(ValueError):
            engine.chat([{"role": "tool", "content": "not supported"}])

    def test_stop_releases_runtime(self):
        engine = LocalEngine()
        engine.model = FakeLlama()
        engine.model_path = "fake.gguf"
        engine.stop()
        self.assertIsNone(engine.model)
        self.assertIsNone(engine.model_path)


if __name__ == "__main__":
    unittest.main()
