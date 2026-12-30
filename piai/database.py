"""SQLite-backed conversation history, isolated from the UI layer."""

import sqlite3
import threading
import time
from .paths import DATABASE_FILE, ensure_directories


class ConversationStore:
    """Thread-safe, small persistence layer for conversations and messages."""
    def __init__(self, path=None):
        ensure_directories()
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path or DATABASE_FILE), check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("""CREATE TABLE IF NOT EXISTS conversations(
            id INTEGER PRIMARY KEY, title TEXT NOT NULL, mode TEXT NOT NULL,
            created REAL NOT NULL, updated REAL NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, created REAL NOT NULL,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE)""")
        self.db.commit()

    def create(self, mode="Chat"):
        with self.lock:
            now = time.time()
            cur = self.db.execute("INSERT INTO conversations(title,mode,created,updated) VALUES(?,?,?,?)", ("New conversation", mode, now, now))
            self.db.commit()
            return cur.lastrowid

    def add_message(self, cid, role, content):
        if role not in ("user", "assistant", "system"):
            raise ValueError("Unsupported message role")
        with self.lock:
            now = time.time()
            self.db.execute("INSERT INTO messages(conversation_id,role,content,created) VALUES(?,?,?,?)", (cid, role, content, now))
            self.db.execute("UPDATE conversations SET updated=? WHERE id=?", (now, cid))
            self.db.commit()

    def set_title_if_new(self, cid, text):
        title = " ".join(text.split())[:54] or "New conversation"
        with self.lock:
            self.db.execute("UPDATE conversations SET title=? WHERE id=? AND title='New conversation'", (title, cid))
            self.db.commit()

    def list_conversations(self):
        with self.lock:
            return self.db.execute("SELECT id,title,mode FROM conversations ORDER BY updated DESC").fetchall()

    def history(self, cid, limit=30):
        """Return recent messages in chronological order for a chat request."""
        with self.lock:
            rows = self.db.execute("SELECT role,content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT ?", (cid, limit)).fetchall()
            return [{"role": role, "content": content} for role, content in reversed(rows)]

    def delete(self, cid):
        with self.lock:
            self.db.execute("DELETE FROM messages WHERE conversation_id=?", (cid,))
            self.db.execute("DELETE FROM conversations WHERE id=?", (cid,))
            self.db.commit()

    def clear(self):
        with self.lock:
            self.db.execute("DELETE FROM messages")
            self.db.execute("DELETE FROM conversations")
            self.db.commit()

    def close(self):
        """Close the SQLite connection during application shutdown."""
        with self.lock:
            self.db.close()
