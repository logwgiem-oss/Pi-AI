# PiAI — Local AI desktop assistant

PiAI is a Python desktop application for Raspberry Pi OS. It provides a graphical chat and coding interface for local GGUF language models using llama.cpp.

## Requirements

- Raspberry Pi OS with a graphical desktop session (32-bit or 64-bit Python supported where the OS provides Tkinter)
- Python 3 and Tkinter (`python3-tk`)
- Internet access for the first local-runtime setup and model download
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

## Local AI runtime

PiAI prepares its local inference runtime automatically the first time you load a downloaded model. You do not need to find or install `llama-server` yourself. The first setup downloads the runtime source and compiles it for the Raspberry Pi, so it needs Wi-Fi, build tools (`git`, `cmake`, and a C++ compiler), free storage, stable power, and can take a long time. The runtime is then reused for later chats; the GGUF model is kept in PiAI's model folder and can be used offline.

## Add a model

Use Model Manager to download PiAI's recommended Qwen2.5 0.5B Instruct Q2_K_L GGUF model from Hugging Face over Wi-Fi, or import a local `.gguf` file. The downloaded model is saved in `~/PiAI/models/` and is not downloaded again on later launches. Check available disk space. The 1 GB Raspberry Pi 3 may still be too constrained for practical local inference. Model licences are separate from PiAI's licence.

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

PiAI includes a one-click recommended-model download in Model Manager. It downloads the Qwen2.5 0.5B Instruct Q2_K_L GGUF model (approximately 339 MB) from Hugging Face. The download is optional and requires internet access and storage. A Raspberry Pi 3 with 1 GB RAM may struggle to run it; the desktop interface can run on more boards than local model inference can. The interface adapts its window dimensions for small touchscreens and larger displays, but exact usability depends on the screen resolution and desktop environment. Raspberry Pi Pico is not supported.

### Free online AI (no token)

PiAI defaults to Kilo Gateway's anonymous free-model route (`kilo-auto/free`). No account or API token is required. Internet access is required; anonymous free access is rate-limited by IP (documented limit: 200 requests per hour), and model availability can change. Avoid sending private or sensitive information to third-party hosted services. Local GGUF inference is available after the one-time runtime setup and model download.
