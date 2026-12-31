"""Regression tests for conversation-aware GUI reply rendering."""
import unittest
from unittest.mock import Mock

from piai.ui import PiAIWindow


class ConversationReplyRoutingTests(unittest.TestCase):
    def make_window(self, current_id):
        window = PiAIWindow.__new__(PiAIWindow)
        window.current_id = current_id
        window.append = Mock()
        return window

    def test_reply_is_rendered_when_originating_chat_is_open(self):
        window = self.make_window(12)

        window._display_answer(12, "Hello from PiAI")

        window.append.assert_called_once_with("assistant", "Hello from PiAI")

    def test_reply_is_not_rendered_into_a_different_open_chat(self):
        window = self.make_window(99)

        window._display_answer(12, "Reply for another conversation")

        window.append.assert_not_called()


if __name__ == "__main__":
    unittest.main()
