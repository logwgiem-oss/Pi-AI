"""Centralises user-data paths so settings, models and chat history stay organised."""

from pathlib import Path
import os

APP_HOME = Path(os.environ.get("PIAI_HOME", Path.home() / ".local/share/piai"))
MODEL_DIR = Path(os.environ.get("PIAI_MODELS", Path.home() / "PiAI/models"))
CONFIG_FILE = APP_HOME / "config.json"
DATABASE_FILE = APP_HOME / "conversations.sqlite3"


def ensure_directories():
    """Create the writable directories PiAI needs before using them."""
    APP_HOME.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
