"""Tests the local engine's OpenAI-compatible HTTP request handling."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from piai.engine import LocalEngine
from piai.config import Settings


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        assert body["messages"][-1]["content"] == "Hello"
        payload = json.dumps({"choices": [{"message": {"content": "Hello from local test"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class EngineTests(unittest.TestCase):
    def test_openai_compatible_chat_api(self):
        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            settings = Settings(port=server.server_port)
            engine = LocalEngine(settings)
            result = engine.chat([{"role": "user", "content": "Hello"}])
            self.assertEqual(result, "Hello from local test")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
