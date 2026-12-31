"""Tests for PiAI's local multi-turn chat prompt and generation flow."""
import unittest
from unittest.mock import Mock

from piai.engine import LocalEngine


class FakeTokenizer:
    def __init__(self):
        self.tokens = ["zero", "answer", "<|im_end|>", "<|eos|>"]
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.eos_id = 3
        self.bos_id = None
        self.add_bos = False

    def encode(self, text, add_special_tokens=False):
        return [0]

    def decode(self, token_ids):
        return " ".join(self.tokens[token_id] for token_id in token_ids)


class ChatPromptTests(unittest.TestCase):
    def make_engine(self, template):
        engine = LocalEngine()
        engine.store = Mock()
        engine.store.metadata = {"tokenizer.chat_template": template}
        engine.tokenizer = FakeTokenizer()
        return engine

    def test_chatml_prompt_has_assistant_generation_header(self):
        engine = self.make_engine("{% for message in messages %}<|im_start|>{{ message.role }}<|im_sep|>{% endfor %}")
        prompt = engine._format_chat_prompt([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ])
        self.assertEqual(
            prompt,
            "<|im_start|>system\nBe concise.<|im_sep|>\n"
            "<|im_start|>user\nHello<|im_sep|>\n"
            "<|im_start|>assistant\n",
        )

    def test_llama3_prompt_closes_each_message_and_opens_assistant(self):
        engine = self.make_engine("<|start_header_id|>assistant<|eot_id|>")
        prompt = engine._format_chat_prompt([{"role": "user", "content": "Hello"}])
        self.assertEqual(
            prompt,
            "<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
        )

    def test_gemma_prompt_uses_model_role(self):
        engine = self.make_engine("<start_of_turn>model")
        prompt = engine._format_chat_prompt([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ])
        self.assertEqual(
            prompt,
            "<start_of_turn>user\nHello<end_of_turn>\n"
            "<start_of_turn>model\nHi<end_of_turn>\n"
            "<start_of_turn>model\n",
        )

    def test_chat_stops_at_end_of_turn_token(self):
        engine = self.make_engine("<|im_start|>{{ message }}<|im_end|>")
        engine.config = Mock(context_length=16)

        class Decoder:
            def __init__(self):
                self.calls = 0

            def reset(self):
                self.calls = 0

            def forward(self, token_id):
                self.calls += 1
                # First generated token is 1; next candidate is the stop token 2.
                return [0.0, 2.0, 1.0, 0.0] if self.calls == 1 else [0.0, 0.0, 3.0, 0.0]

        engine.decoder = Decoder()
        result = engine.generate("hello", max_new_tokens=4, stop_token_ids={2})
        self.assertEqual(result, "answer")
        self.assertEqual(engine.decoder.calls, 2)

    def test_stop_ids_include_eos_and_chatml_end_token(self):
        engine = self.make_engine("<|im_start|>{{ message }}<|im_end|>")
        engine.store.metadata["tokenizer.ggml.eot_token_id"] = 2
        self.assertEqual(engine._stop_token_ids(), {2, 3})


if __name__ == "__main__":
    unittest.main()
