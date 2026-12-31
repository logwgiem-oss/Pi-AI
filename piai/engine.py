"""PiAI's independent GGUF inference and chat entry point."""
from pathlib import Path
import threading

from .native.tensor_store import TensorStore
from .native.model import (
    build_tokenizer,
    load_decoder_config,
    validate_decoder_tensors,
    validate_decoder_shapes,
)
from .native.transformer import Decoder, greedy_sample


class LocalEngine:
    """Own PiAI's GGUF reader, tokenizer and decoder for local generation.

    A re-entrant lock keeps model replacement, generation and shutdown from
    racing when the desktop UI dispatches work to background threads.
    """

    def __init__(self, settings=None):
        self.settings = settings
        self.store = None
        self.model_path = None
        self.config = None
        self.tokenizer = None
        self.decoder = None
        self._lock = threading.RLock()

    def is_running(self):
        with self._lock:
            return self.store is not None

    def stop(self):
        with self._lock:
            if self.store is not None:
                self.store.close()
            self.store = None
            self.model_path = None
            self.config = None
            self.tokenizer = None
            self.decoder = None

    def start(self, model_path):
        path = Path(model_path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise ValueError("Select a valid GGUF model.")
        with self._lock:
            if self.model_path == path and self.store is not None:
                return
            self.stop()
            store = TensorStore(path)
            try:
                config = load_decoder_config(store.metadata)
                tokenizer = build_tokenizer(store.metadata)
                validate_decoder_tensors(config, store.names())
                validate_decoder_shapes(config, store.tensors)
                decoder = Decoder(store, config)
            except Exception:
                store.close()
                raise
            self.store = store
            self.model_path = path
            self.config = config
            self.tokenizer = tokenizer
            self.decoder = decoder

    def _stop_token_ids(self):
        """Find common end-of-turn tokens from metadata and vocabulary."""
        if self.tokenizer is None:
            return set()
        ids = set()
        metadata = self.store.metadata if self.store is not None else {}
        for key in (
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.fim_suffix_token_id",
        ):
            value = metadata.get(key)
            if isinstance(value, int) and 0 <= value < len(self.tokenizer.tokens):
                ids.add(value)
        for spelling in (
            "<|im_end|>",
            "<|eot_id|>",
            "<|fim_suffix|>",
            "<|end_of_turn|>",
            "</s>",
        ):
            token_id = self.tokenizer.token_to_id.get(spelling)
            if token_id is not None:
                ids.add(token_id)
        if self.tokenizer.eos_id is not None:
            ids.add(self.tokenizer.eos_id)
        return ids

    def generate(self, prompt, max_new_tokens=64, stop_token_ids=None):
        with self._lock:
            if self.decoder is None or self.tokenizer is None:
                raise RuntimeError("Load a GGUF model before starting a local chat.")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Prompt must contain text.")
            if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
                raise ValueError("max_new_tokens must be between 1 and 512.")
            self.decoder.reset()
            input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if self.tokenizer.add_bos and self.tokenizer.bos_id is not None:
                input_ids.insert(0, self.tokenizer.bos_id)
            if not input_ids:
                raise ValueError("Prompt produced no tokens.")
            available = self.config.context_length - max_new_tokens
            if available < 1:
                raise ValueError(
                    "Generation length leaves no room for a prompt in this model context."
                )
            if len(input_ids) > available:
                input_ids = input_ids[-available:]
            logits = None
            for token_id in input_ids:
                logits = self.decoder.forward(token_id)
            generated = []
            stops = set(stop_token_ids or ())
            if not stops and self.tokenizer.eos_id is not None:
                stops.add(self.tokenizer.eos_id)
            for _ in range(max_new_tokens):
                next_id = greedy_sample(logits)
                if next_id in stops:
                    break
                generated.append(next_id)
                logits = self.decoder.forward(next_id)
            return self.tokenizer.decode(generated)

    def _format_chat_prompt(self, messages):
        """Format messages for common GGUF ChatML, Llama 3, Gemma and Mistral templates."""
        template = str(self.store.metadata.get("tokenizer.chat_template", ""))
        roles = [(item["role"], item.get("content", "")) for item in messages]

        # ChatML (Qwen, many OpenHermes-style models).
        if "im_start" in template or "im_sep" in template:
            return "".join(
                "<|im_start|>" + role + "\n" + content + "<|im_sep|>\n"
                for role, content in roles
            ) + "<|im_start|>assistant\n"

        # Llama 3 / Llama 3.1 instruct format.
        if "start_header_id" in template or "eot_id" in template:
            prompt = ""
            for role, content in roles:
                prompt += (
                    "<|start_header_id|>" + role + "<|end_header_id|>\n\n"
                    + content + "<|eot_id|>"
                )
            return prompt + "<|start_header_id|>assistant<|end_header_id|>\n\n"

        # Gemma instruction models.
        if "start_of_turn" in template or "<start_of_turn>" in template:
            prompt = ""
            for role, content in roles:
                mapped = "model" if role == "assistant" else role
                prompt += "<start_of_turn>" + mapped + "\n" + content + "<end_of_turn>\n"
            return prompt + "<start_of_turn>model\n"

        # Mistral / Mixtral [INST] format.
        if "[INST]" in template or " [INST]" in template:
            system = ""
            turns = []
            for role, content in roles:
                if role == "system":
                    system = content
                elif role == "user":
                    turns.append([content, ""])
                elif turns:
                    turns[-1][1] = content
            prompt = ""
            for index, (user_text, answer) in enumerate(turns):
                prefix = (
                    "<<SYS>>\n" + system + "\n<</SYS>>\n\n"
                    if index == 0 and system else ""
                )
                prompt += "[INST] " + prefix + user_text + " [/INST]" + answer
                if answer:
                    prompt += " </s>"
            if not prompt:
                prompt = "[INST] " + system + " [/INST]"
            return prompt

        # Conservative plain-text fallback for older/custom GGUF models.
        lines = [role.capitalize() + ": " + content for role, content in roles]
        lines.append("Assistant:")
        return "\n".join(lines)

    def chat(self, messages, max_new_tokens=96):
        with self._lock:
            if self.store is None:
                raise RuntimeError("Load a GGUF model before starting a local chat.")
            if not isinstance(messages, list) or not messages:
                raise ValueError("Chat requires at least one message.")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in ("system", "user", "assistant")
                ):
                    raise ValueError(
                        "Chat messages must have system, user, or assistant roles."
                    )
                if not isinstance(message.get("content", ""), str):
                    raise ValueError("Chat message content must be text.")
            prompt = self._format_chat_prompt(messages)
            return self.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                stop_token_ids=self._stop_token_ids(),
            )
