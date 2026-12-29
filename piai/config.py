"""User preferences for PiAI."""
import json
import os
from dataclasses import dataclass, asdict
from .paths import CONFIG_FILE, ensure_directories


@dataclass
class Settings:
    server_path: str = "llama-server"
    host: str = "127.0.0.1"
    port: int = 8089
    context_size: int = 2048
    threads: int = 0
    temperature: float = 0.7
    max_tokens: int = 700
    online_mode: bool = True
    hf_token: str = ""
    online_model: str = "Qwen/Qwen2.5-7B-Instruct"

    @classmethod
    def load(cls):
        ensure_directories()
        try:
            raw = json.loads(CONFIG_FILE.read_text())
            allowed = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            return cls(**allowed)
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self):
        ensure_directories()
        CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2))
        try:
            os.chmod(CONFIG_FILE, 0o600)
        except OSError:
            pass
