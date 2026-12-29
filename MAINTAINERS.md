# Maintainer notes

PiAI is split into small modules so contributors can change one area without mixing UI, inference, persistence and model-file handling.

## Module map

- `piai/ui.py` — Tkinter window, widgets, dialogs and background-task coordination.
- `piai/engine.py` — starts/stops `llama-server` and sends local chat-completions requests.
- `piai/models.py` — imports and downloads `.gguf` files.
- `piai/database.py` — SQLite conversation and message storage.
- `piai/config.py` — serialises user preferences.
- `piai/paths.py` — central user-data paths and directory creation.
- `piai/hardware.py` — basic host/RAM detection and conservative model guidance.
- `piai/installer.py` — optional llama.cpp source build helper.

## Development checks

Run `python3 -m unittest discover -s tests -v` and `python3 -m compileall -q piai run.py` before committing. Run `bash -n scripts/*.sh` for shell syntax checks. Tests use a temporary SQLite database and a local mock HTTP server; they do not prove real model inference works on every Raspberry Pi.

## Runtime design

The GUI uses Tkinter. Long-running model loads, inference and downloads run in worker threads; results are passed back through a queue and handled by the Tk event loop. The inference server binds to `127.0.0.1` so the local API is not exposed to the network by default. Model files are not bundled in the repository.

## Packaging and compatibility

The desktop installer copies Python modules into `~/.local/opt/piai`, creates a launcher in `~/.local/bin`, and writes a `.desktop` menu entry. It does not install llama.cpp or a model. Those are separate setup steps. Verify changes on real Raspberry Pi OS hardware before claiming board support.
