# PiAI — Local AI desktop assistant

PiAI is a desktop chat and coding assistant for Raspberry Pi OS. It supports hosted chat and local GGUF models. Raspberry Pi Pico boards are not supported; Pico is a microcontroller platform rather than a desktop Linux target.

## Raspberry Pi compatibility

PiAI aims to support Raspberry Pi computers that can run a compatible Raspberry Pi OS desktop and Python/Tkinter environment. This includes older and newer Pi families in principle, but compatibility is not guaranteed for every board, operating-system image, CPU architecture, or dependency combination until tested. The installer and native inference dependency may not build on every older 32-bit system.

PiAI detects the host model, architecture, total RAM, and currently available RAM. Before local inference it estimates whether the selected GGUF has a reasonable memory budget, then chooses conservative context, batch, and thread settings. These are safeguards, not a guarantee against out-of-memory conditions: actual use varies by model, desktop load, operating system, and native library. On low-memory devices, online AI is the recommended route.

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

The installer creates a desktop menu entry and desktop shortcut. It creates an isolated Python environment and builds/installs `llama-cpp-python`, which provides in-process GGUF inference. PiAI does not launch llama-server or another inference application. The first install can take a long time on older Raspberry Pi boards because native components may need compiling.

## Models and offline chat

Use Model Manager to download the recommended Qwen2.5 0.5B Instruct Q2_K_L GGUF model over Wi-Fi, or import another compatible GGUF file. After the model and inference library are installed, local chat does not require an internet connection.

The local adapter uses GGUF metadata and the model's embedded chat template through llama-cpp-python. Pi 3 performance may be slow, and a 1 GB board may not have enough free memory for local inference. Pi 4/5 devices with more RAM are recommended for a better experience.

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
