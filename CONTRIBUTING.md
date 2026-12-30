# Maintaining PiAI

## Architecture

- `piai/ui.py` contains the Tkinter interface and application workflow. Keep widget updates on Tk's main thread. Background workers send results through the window's `events` queue; `_poll` applies them on the UI thread.
- `piai/engine.py` contains the local and hosted chat adapters. Local inference imports `llama-cpp-python` lazily and loads GGUF models in-process.
- `piai/gguf.py` reads GGUF headers, metadata and tensor descriptors. It intentionally does not load tensor weights or perform inference.
- `piai/models.py` imports and downloads model files. Downloads use a temporary `.part` file and are promoted only after validation.
- `piai/config.py` and `piai/paths.py` manage settings and per-user paths.
- `piai/database.py` stores conversation history in SQLite.
- `piai/hardware.py` detects the host and provides model-size guidance.
- `scripts/` contains desktop installation and removal scripts; `tests/` contains unit tests.

## Maintenance rules

1. Preserve the separation between UI, model storage and inference.
2. Do not load full tensor payloads into Python just to inspect a GGUF file.
3. Keep downloads atomic: validate the temporary file before replacing the final model.
4. Keep local inference optional at import time so online mode can start without the native dependency.
5. Treat memory and thread settings as hardware-dependent; verify changes on actual Raspberry Pi boards.
6. Add or update tests whenever parsing, persistence, downloading or engine behaviour changes.
7. Do not claim a board/model combination is supported until it has been tested on that hardware.

## Tests

From the repository root run:

```sh
python3 -m unittest discover -s tests -v
```

The local engine tests mock `llama_cpp`. They verify PiAI's adapter wiring, not real model compatibility or Raspberry Pi performance. A hardware smoke test should install PiAI, import or download a real GGUF, switch Settings to local mode, load the model, send a short prompt and confirm a reply. Record the board model, RAM, OS/Python version and GGUF filename with any test report.

## Installer note

The Debian installer installs `llama-cpp-python` in PiAI's virtual environment. Native compilation varies by CPU, RAM, OS image and Python version. Do not change compiler flags or build dependencies without checking target hardware and documenting the reason.
