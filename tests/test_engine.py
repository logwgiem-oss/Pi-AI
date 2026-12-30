"""Tests for PiAI's in-process local inference adapter."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from piai.engine import LocalEngine
from piai.config import Settings


def make_gguf(path):
    key=b"general"
    value=b"qwen"
    data=b"GGUF"+(3).to_bytes(4,"little")+(1).to_bytes(8,"little")+(1).to_bytes(8,"little")
    data+=len(key).to_bytes(8,"little")+key+(8).to_bytes(4,"little")
    data+=len(value).to_bytes(8,"little")+value
    path.write_bytes(data+b"\\0"*64)


class EngineTests(unittest.TestCase):
    def test_rejects_invalid_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.gguf"; path.write_bytes(b"not GGUF")
            with self.assertRaises(ValueError): LocalEngine(Settings()).start(path)

    def test_load_and_chat_use_in_process_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.gguf"; make_gguf(path)
            fake=MagicMock()
            fake.create_chat_completion.return_value={"choices":[{"message":{"content":"Hello from local model"}}]}
            module=MagicMock(); module.Llama.return_value=fake
            with patch.dict("sys.modules",{"llama_cpp":module}):
                engine=LocalEngine(Settings()); engine.start(path)
                self.assertTrue(engine.is_running())
                self.assertEqual(engine.chat([{"role":"user","content":"Hi"}]),"Hello from local model")
                module.Llama.assert_called_once()
                fake.create_chat_completion.assert_called_once()
                engine.stop(); self.assertFalse(engine.is_running())

    def test_missing_library_is_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.gguf"; make_gguf(path)
            engine=LocalEngine(Settings())
            with patch.dict("sys.modules",{"llama_cpp":None}):
                with self.assertRaisesRegex(RuntimeError,"not installed"): engine.start(path)


if __name__=="__main__": unittest.main()
