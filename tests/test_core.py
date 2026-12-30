"""Unit tests for conversation persistence, hardware guidance and settings."""

import tempfile
import unittest
from pathlib import Path
from piai.database import ConversationStore
from piai.hardware import model_advice
from piai.config import Settings


class CoreTests(unittest.TestCase):
    def test_database_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ConversationStore(Path(tmp) / "test.sqlite")
            cid = db.create("Chat")
            db.add_message(cid, "user", "Hello")
            db.add_message(cid, "assistant", "Hi")
            self.assertEqual(db.history(cid), [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}])
            db.set_title_if_new(cid, "Hello")
            self.assertEqual(db.list_conversations()[0][1], "Hello")
            db.delete(cid)
            self.assertEqual(db.list_conversations(), [])
            db.close()

    def test_hardware_advice(self):
        self.assertIn("limited RAM", model_advice(512))
        self.assertTrue(model_advice(8192))

    def test_settings_default_to_local_mode(self):
        settings = Settings()
        self.assertFalse(hasattr(settings, "online_mode"))
        self.assertFalse(hasattr(settings, "online_model"))
        self.assertFalse(hasattr(settings, "server_path"))


if __name__ == "__main__": unittest.main()
