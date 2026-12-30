# PiAI — Local AI desktop assistant

PiAI is a Python desktop application for Raspberry Pi OS. It provides a graphical chat and coding interface for hosted AI and local GGUF models.

## Requirements

- Raspberry Pi OS with a graphical desktop session and Python 3/Tkinter
- Internet access for hosted AI and optional GGUF model downloads
- A GGUF model and a compatible prebuilt `llama-server` runtime for local inference

The interface is designed for Raspberry Pi desktop systems. Local model performance and supported model size depend on CPU, RAM and the runtime build. Raspberry Pi Pico is not supported.

## Install

```bash
sudo apt update
sudo apt install -y python3 python3-tk
git clone https://github.com/logwgiem-oss/Pi-AI.git
cd Pi-AI
chmod +x scripts/install-debian.sh
./scripts/install-debian.sh
```

The installer creates an Applications-menu entry and a `PiAI.desktop` shortcut where supported. PiAI opens as a normal desktop window.

## Models and local inference

Model Manager can download the recommended Qwen2.5 0.5B Instruct Q2_K_L GGUF model from Hugging Face, or import a GGUF file. The model is saved locally for reuse and offline access.

**PiAI does not download, clone or compile llama.cpp.** Local GGUF inference requires a compatible prebuilt `llama-server` executable to be supplied by the PiAI package and configured as the server path. Until that runtime is bundled, local inference is unavailable; downloading a GGUF model alone is not sufficient. PiAI's online mode remains available with internet access.

## Run from source

```bash
python3 -m piai
```

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q piai run.py
```

## Data locations

- Settings and conversations: `~/.local/share/piai/`
- Models: `~/PiAI/models/`

## Licence

MIT. See `LICENSE`.
