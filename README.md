# PiAI — Local AI desktop assistant

PiAI is a Python desktop application for Raspberry Pi OS. It provides a graphical chat and coding interface for local GGUF language models using llama.cpp.

## Requirements

- Raspberry Pi OS with a graphical desktop session (32-bit or 64-bit Python supported where the OS provides Tkinter)
- Python 3 and Tkinter (`python3-tk`)
- A compatible `llama-server` executable
- A GGUF model that fits the device's available memory

The interface is lightweight and can run on Raspberry Pi boards that support Raspberry Pi OS Desktop, Python 3 and Tkinter. Local model inference speed and usable model size vary greatly with the board's CPU and RAM; older/low-memory boards may run the interface but may not run useful language models. Raspberry Pi Pico is not supported.

## Install

```bash
sudo apt update
sudo apt install -y git python3 python3-tk cmake build-essential
git clone https://github.com/logwgiem-oss/Pi-AI.git
cd Pi-AI
chmod +x scripts/install-debian.sh
./scripts/install-debian.sh
```

The installer creates an Applications-menu entry and a `PiAI.desktop` shortcut on the Desktop (where supported). Open it from the menu or double-click the desktop shortcut. It opens a normal application window, not a terminal.

## Build the local inference engine

```bash
./scripts/build-llama-cpp.sh
```

This builds llama.cpp for the current device. It can take a long time. PiAI does not bundle llama.cpp or model files. In Settings, set the path to `llama-server` if it is not detected automatically.

## Add a model

Use Model Manager to import a local `.gguf` file or download a direct HTTPS URL ending in `.gguf`. Check available disk space and choose a model appropriate for your device. Model licences are separate from PiAI's licence.

## Run from source

```bash
sudo apt install -y python3-tk
python3 -m piai
```

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q piai run.py
```

Tests do not replace testing on a physical Raspberry Pi with a real llama-server and model.

## Project layout

- `piai/` — application modules (UI, local engine, models, settings, database, hardware)
- `assets/` — application icons
- `scripts/` — desktop install/uninstall and llama.cpp build helpers
- `tests/` — automated unit tests

## Data locations

- Settings and conversations: `~/.local/share/piai/`
- Models: `~/PiAI/models/`

## Licence

MIT. See `LICENSE`.

### Starter model and display support

PiAI includes a one-click starter-model download in Model Manager. It downloads the Qwen2.5 0.5B Instruct Q2_K GGUF model (approximately 415 MB) from the Qwen publisher on Hugging Face. The download is optional and requires internet access and storage. A Raspberry Pi 3 with 1 GB RAM may struggle to run it; the desktop interface can run on more boards than local model inference can. The interface adapts its window dimensions for small touchscreens and larger displays, but exact usability depends on the screen resolution and desktop environment. Raspberry Pi Pico is not supported.

### Free online AI (no token)

PiAI defaults to Kilo Gateway's anonymous free-model route (`kilo-auto/free`). No account or API token is required. Internet access is required; anonymous free access is rate-limited by IP (documented limit: 200 requests per hour), and model availability can change. Avoid sending private or sensitive information to third-party hosted services. Local GGUF inference remains available as an optional offline mode.
