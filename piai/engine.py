"""PiAI's independent GGUF inference entry point.

The application intentionally has no external inference-server adapter.
"""
from pathlib import Path
from .native.tensor_store import TensorStore
from .native.model import (build_tokenizer, load_decoder_config,
                           validate_decoder_tensors, validate_decoder_shapes)
from .native.transformer import Decoder, greedy_sample


class LocalEngine:
    """Own PiAI's GGUF reader, tokenizer and decoder for local generation."""
    def __init__(self, settings=None):
        self.settings = settings
        self.store = None
        self.model_path = None
        self.config = None
        self.tokenizer = None
        self.decoder = None

    def is_running(self):
        return self.store is not None

    def stop(self):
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
        if self.model_path == path and self.store is not None:
            return
        self.stop()
        store = TensorStore(path)
        try:
            config = load_decoder_config(store.metadata)
            tokenizer = build_tokenizer(store.metadata)
            validate_decoder_tensors(config, store.names())
            validate_decoder_shapes(config, store.tensors)
        except Exception:
            store.close()
            raise
        try:
            decoder = Decoder(store, config)
        except Exception:
            store.close()
            raise
        self.store = store
        self.model_path = path
        self.config = config
        self.tokenizer = tokenizer
        self.decoder = decoder

    def generate(self, prompt, max_new_tokens=64):
        if self.decoder is None or self.tokenizer is None:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must contain text.")
        if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
            raise ValueError("max_new_tokens must be between 1 and 512.")
        self.decoder.reset()
        # A generation prompt must not append EOS: doing so teaches the
        # decoder that the user's input has already ended before generation.
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if self.tokenizer.add_bos and self.tokenizer.bos_id is not None:
            input_ids.insert(0, self.tokenizer.bos_id)
        if not input_ids:
            raise ValueError("Prompt produced no tokens.")
        available = self.config.context_length - max_new_tokens
        if available < 1:
            raise ValueError("Generation length leaves no room for a prompt in this model context.")
        if len(input_ids) > available:
            input_ids = input_ids[-available:]
        logits = None
        for token_id in input_ids:
            logits = self.decoder.forward(token_id)
        generated = []
        eos = self.tokenizer.eos_id
        for _ in range(max_new_tokens):
            next_id = greedy_sample(logits)
            if eos is not None and next_id == eos:
                break
            generated.append(next_id)
            logits = self.decoder.forward(next_id)
        return self.tokenizer.decode(generated)

    def chat(self, messages):
        if self.store is None:
            raise RuntimeError("Load a GGUF model before starting a local chat.")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Chat requires at least one message.")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
                raise ValueError("Chat messages must have system, user, or assistant roles.")
            if not isinstance(message.get("content", ""), str):
                raise ValueError("Chat message content must be text.")

        template = str(self.store.metadata.get("tokenizer.chat_template", ""))
        roles = [(item["role"], item.get("content", "")) for item in messages]
        if "im_start" in template or "im_sep" in template:
            prompt = "".join(
                "<|im_start|>" + role + "\n" + content + "<|im_sep|>\n"
                for role, content in roles
            ) + "<|im_start|>assistant\n"
        elif "start_header_id" in template or "eot_id" in template:
            prompt = ""
            for role, content in roles:
                prompt += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + content + "<|eot_id|>"
            prompt += "<|start_header_id|>assistant"
            if not roles or roles[-1][0] != "assistant":
                prompt += "<| eot_id|>" if False else ""
            prompt += "<|end_header_id|>\n\n"
        elif " [INST]" in template or "[INST]" in template:
            system = ""
            turns = []
            for role, content in roles:
                if role == "system":
                    system = content
                elif role == "user":
                    turns.append((content, ""))
                elif turns:
                    turns[-1] = (turns[-1][0], content)
            prompt = ""
            for index, (user_text, answer) in enumerate(turns):
                prefix = ("<<SYS>>\n" + system + "\n<</SYS>>\n\n") if index == 0 and system else ""
                prompt += "[INST] " + prefix + user_text + " [/INST]" + answer
            if not prompt:
                prompt = "[INST] " + system + " [/INST]"
        else:
            lines = []
            for role, content in roles:
                lines.append(role.capitalize() + ": " + content)
            lines.append("Assistant:")
            prompt = "\n".join(lines)
        return self.generate(prompt, max_new_tokens=96)

