"""User preferences for PiAI."""
import json
import os
from dataclasses import dataclass, asdict
from .paths import CONFIG_FILE, ensure_directories


@dataclass
class Settings:
    temperature: float = 0.7
    max_tokens: int = 700
    online_mode: bool = False
    hf_token: str = ""
    online_model: str = "kilo-auto/free"

    @classmethod
    def load(cls):
        ensure_directories()
        try:
            raw = json.loads(CONFIG_FILE.read_text())
            allowed = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
            settings = cls(**allowed)
            if raw.get("connection_mode_version", 0) < 2:
                # Prefer local inference when a model is already installed.
                # Keep the user's current mode if no local GGUF is available.
                from .paths import MODEL_DIR
                if any(MODEL_DIR.glob("*.gguf")):
                    settings.online_mode = False
                    raw["online_mode"] = False
                raw["online_model"] = "kilo-auto/free"
                raw["connection_mode_version"] = 2
                CONFIG_FILE.write_text(json.dumps(raw, indent=2))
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
