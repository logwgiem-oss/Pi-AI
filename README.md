<div align="center">

<img src="assets/piai-icon.png" alt="PiAI logo" width="220" />

# PiAI
### A Raspberry Pi desktop AI assistant

Local GGUF chat when hardware permits, with online AI for devices that cannot comfortably run a local model.

</div>

---

## About

PiAI is a Python and Tkinter desktop chat and coding assistant for Raspberry Pi OS. It provides a graphical interface intended for compact touchscreens and larger desktop displays.

It has two modes:

- **Local AI:** runs a downloaded GGUF model on the device using the in-process `llama-cpp-python` runtime. After the model and runtime are installed, local chat can work offline.
- **Online AI:** sends chat requests to PiAI's configured hosted AI service. This requires internet access and is useful on devices with limited resources.

PiAI does not launch a separate `llama-server` process.

## Raspberry Pi compatibility

PiAI aims to support Raspberry Pi computers capable of running a compatible Linux desktop, Python and Tkinter. Raspberry Pi Pico boards are excluded because they are microcontrollers, not desktop Linux computers.

Broad compatibility is a project goal, **not a claim that every Raspberry Pi model or OS configuration has been verified**. Compatibility depends on the board, CPU architecture, 32-bit or 64-bit Raspberry Pi OS, Python version, available memory and whether native inference dependencies can be built for that environment. Older boards may still be useful with the interface and online mode even when local inference is impractical.

## Hardware detection and memory management

PiAI detects the device model where available, CPU architecture, processor count, total RAM and currently available RAM.

Before loading a local model, it estimates a cautious memory budget from the GGUF file size. If available memory appears too low, it refuses the load and recommends online mode or a smaller model. If the model appears to fit, PiAI selects conservative starting values for context length, batch size and CPU threads.

These checks are safeguards, not guarantees. Model file size is not the same as total runtime memory use. Actual usage depends on model architecture, context length, native runtime, operating-system workload and other running applications. A model can still fail to load or cause memory pressure after passing the estimate.

**Practical guidance:** use online mode on very low-memory boards. Start with a small quantised model on devices with more RAM. A 1 GB board may struggle even with the recommended small model; a Pi 4 or Pi 5 with more memory is a more practical starting point for local inference.

## Installation

The following instructions target Raspberry Pi OS Desktop and have not been verified on every board or release.

```bash
sudo apt update
sudo apt install -y git
git clone https://github.com/logwgiem-oss/Pi-AI.git
cd Pi-AI
chmod +x scripts/install-debian.sh
./scripts/install-debian.sh
```

The installer prepares a Python virtual environment and creates a desktop menu entry and shortcut. It does not compile an inference engine during app installation. To build the CPU-only llama.cpp server for the architecture of the OS currently running on the Pi, install the build tools and run:\n\n```bash\nsudo apt update\nsudo apt install -y git cmake build-essential\n./scripts/install-llama-cpp.sh\n```\n\nThe build uses one job by default to reduce memory pressure; set `PIAI_BUILD_JOBS=2` only on a device with enough RAM/swap. PiAI then starts this server privately on localhost and keeps all chat UI, conversation history and controls inside PiAI. The script builds for the current OS architecture: a 32-bit OS produces a 32-bit ARM build where supported; a 64-bit OS produces ARM64. This is a source build, not a prebuilt binary, and can take a long time or fail on a 1 GB Pi 3.

**Build note:** installing `llama-cpp-python` may compile native code. This can take considerable time and memory on a Raspberry Pi, and may fail on older architectures or software combinations. A successful install on one board does not prove compatibility with another.

## First use and models

1. Launch PiAI from the desktop menu or shortcut.
2. Choose online mode if local inference is not installed or the device has limited memory.
3. For local mode, use Model Manager to download the recommended Qwen2.5 0.5B Instruct Q2_K_L GGUF model over Wi-Fi, or import another compatible GGUF file.
4. Select the model and load it.
5. If PiAI reports insufficient available memory, close other applications or use online mode. Do not repeatedly force a load that the memory check rejects.

The first model download requires internet access. Once a model is stored locally and the local inference runtime is installed, local chat does not require Wi-Fi. Download models only from sources you trust and check their licences and usage terms.

## Running from source

Install Tkinter from the operating system package manager, then install the Python requirements and start PiAI from the repository root:

```bash
sudo apt install -y python3-tk
python3 -m pip install -r requirements.txt
python3 -m piai
```

Depending on the Python installation, use a virtual environment or the project installer rather than installing packages into system Python.

## Project layout

| Path | Purpose |
| --- | --- |
| `piai/ui.py` | Tkinter interface and application workflow |
| `piai/engine.py` | Online and local inference adapters |
| `piai/hardware.py` | Hardware detection and memory-aware runtime planning |
| `piai/gguf.py` | GGUF metadata and tensor-directory inspection |
| `piai/models.py` | Model import, download and validation |
| `piai/config.py` | Application settings |
| `piai/database.py` | SQLite conversation history |
| `piai/paths.py` | Application data and model paths |
| `assets/` | App logo and visual assets |
| `scripts/` | Installation and removal helpers |
| `tests/` | Automated tests |

See [CONTRIBUTING.md](CONTRIBUTING.md) for architecture and maintenance guidance.

## Tests and hardware reports

Run from the repository root:

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q piai run.py
```

Unit tests and mocked inference tests do not prove that a real model runs or that the native dependency builds on a particular Raspberry Pi. For hardware reports, include the Pi model and RAM, Raspberry Pi OS version, 32-bit/64-bit architecture, Python version, installer outcome, GGUF filename and whether generation succeeded.

## Data and privacy

PiAI stores data in the user's home directory:

- Settings and conversations: `~/.local/share/piai/`
- Models: `~/PiAI/models/`

Local-mode prompts are processed by the local model. Online-mode prompts are sent to the configured hosted service to generate a response. Avoid entering sensitive information into online chats unless you are comfortable with that service's privacy terms.

## Contributing

Bug reports, compatibility reports and improvements are welcome. Include board and OS details when reporting Raspberry Pi-specific issues. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

MIT. See [LICENSE](LICENSE).
