# PiAI — Local AI desktop assistant

PiAI is a desktop chat and coding assistant for Raspberry Pi OS. It supports hosted chat and local GGUF models.

## Install

On Raspberry Pi OS Desktop:

```bash
sudo apt update
sudo apt install -y git
git clone https://github.com/logwgiem-oss/Pi-AI.git
cd Pi-AI
chmod +x scripts/install-debian.sh
./scripts/install-debian.sh
```

The installer creates a desktop menu entry and desktop shortcut. It creates an isolated Python environment and builds/installs `llama-cpp-python`, which provides in-process GGUF inference. PiAI does not launch llama-server or another inference application. The first install can take a long time on Raspberry Pi 3 because native components may need compiling.

## Models and offline chat

Use Model Manager to download the recommended Qwen2.5 0.5B Instruct Q2_K_L GGUF model over Wi-Fi, or import another compatible GGUF file. After the model and inference library are installed, local chat does not require an internet connection.

The local adapter uses GGUF metadata and the model's embedded chat template through llama-cpp-python. Context is conservatively limited on low-memory boards. Raspberry Pi 3 performance may be slow, and a 1 GB board may run out of memory depending on desktop use and model size. Pi 4/5 devices with more RAM are recommended for a better experience. Raspberry Pi Pico is not supported.

## Run from source

Install the package into your Python environment, then run:

```bash
python3 -m pip install -r requirements.txt
python3 -m piai
```

Tkinter must also be installed from the OS package manager.

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q piai run.py
```

## Data locations

- Settings and conversations: `~/.local/share/piai/`
- Models: `~/PiAI/models/`

## Licence

MIT. See LICENSE.
