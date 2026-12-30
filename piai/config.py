"""User preferences for PiAI."""
import json
import os
from dataclasses import dataclass, asdict
from .paths import CONFIG_FILE, ensure_directories


@dataclass
class Settings:
    temperature: float = 0.7
    max_tokens: int = 700

    @classmethod
    def load(cls):
        ensure_directories()
        try:
            raw = json.loads(CONFIG_FILE.read_text())
            allowed = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            settings = cls(**allowed)
            return settings
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self):
        ensure_directories()
        CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2))
        try:
            os.chmod(CONFIG_FILE, 0o600)
        except OSError:
            pass
