<div align="center">

<img src="assets/piai-icon.png" alt="PiAI logo" width="220" />

# PiAI
### A Raspberry Pi desktop AI assistant

Offline GGUF chat powered by PiAI's own reader, tokenizer and inference engine.

</div>

---

## About

PiAI is a Python and Tkinter desktop chat and coding assistant for Raspberry Pi OS. Chat and typing stay inside the PiAI window. The GGUF reader, tokenizer, tensor decoders and transformer inference engine are implemented in this repository. Chat inference is local and does not use cloud APIs, API keys, hosted model services or third-party inference runtimes.

The engine is an in-progress reference implementation. Model compatibility depends on architecture, tokenizer metadata and tensor quantization formats supported by the current source. A successful GGUF import or metadata check does not by itself prove that a model can generate a response.

## Feature status

| Feature | Status |
| --- | --- |
| Existing responsive Tkinter GUI | Implemented |
| Native GGUF reader | Implemented |
| Native GGUF writer | Implemented |
| Local AI text generation | Implemented in the engine; real-model/device testing is still required |
| Chat with conversation history | Implemented; real-model testing is still required |
| Typing messages in the GUI and receiving replies | Connected to the local engine; end-to-end testing with a supported real GGUF model is still required |
| Microphone input | Not implemented |
| Spoken AI replies (text-to-speech) | Not implemented |

The GUI sends messages on a worker thread so generation does not freeze the window. Replies are stored against the conversation that started the request, and are only drawn into the transcript when that conversation is still selected. Voice input and spoken output are separate future features and are not currently available.

## Raspberry Pi compatibility

The source is pure Python and has no compiled inference-runtime dependency. The compatibility test target includes:

| Target | Test approach |
| --- | --- |
| Raspberry Pi 3, 32-bit Raspberry Pi OS | ARMv7 CI emulation plus real-device testing |
| Raspberry Pi 3, 64-bit Raspberry Pi OS | ARM64 CI emulation plus real-device testing |
| Raspberry Pi 4 and 5, 64-bit Raspberry Pi OS | ARM64 CI emulation plus real-device testing |
| x86_64 Linux development machines | Native CI |

ARM CI checks Python imports, unit tests, bytecode compilation and headless diagnostics. Emulation is useful for catching architecture-specific Python issues, but it does not replace testing on a physical Pi.

The 32-bit process address space is smaller than the 64-bit one, so very large GGUF files may not be mappable in a 32-bit process. The Pi 3's memory also limits which models can run. Supporting the GGUF file format does not mean every recent model architecture, tokenizer or quantization is supported by the inference engine.

## Installation

The installer prepares PiAI's own application directory and virtual environment, installs the desktop prerequisites, and creates a desktop shortcut. It does not download, compile, link or install llama.cpp or another third-party inference runtime. The reader and inference engine are the source files shipped in this repository.

```bash
sudo apt update
sudo apt install -y git
git clone https://github.com/logwgiem-oss/Pi-AI.git
cd Pi-AI
chmod +x scripts/install-debian.sh
./scripts/install-debian.sh
```

## Platform diagnostics

Before trying to load a model, run this headless check and keep its output if reporting a problem:

```bash
python3 -m piai --diagnose
```

It reports the Python process architecture (32-bit or 64-bit), detected hardware and RAM, Tkinter availability, and the decoder/tensor formats implemented by this version. It does not download a model or start the desktop window.

## Models

Use Model Manager to import a GGUF file already on the device or download a supported model. Model downloads require internet access; once the model file is stored locally, inference is designed to run offline. Import validation checks the GGUF structure; full generation support also requires the model's architecture, tokenizer and all tensor types to be implemented by PiAI.

## Local chat engine

The chat window sends the current conversation history to PiAI's own local decoder. The engine formats common ChatML, Llama 3, Gemma and Mistral-style prompts, and stops generation on common end-of-turn tokens as well as the model EOS token. The model-load and generation operations are serialized so background UI tasks cannot replace or close a model while another task is using it.

These prompt formats are best-effort support for common templates, not a full Jinja chat-template interpreter. Some GGUF models use custom templates, tokenizers or tensor types that are not implemented yet. If a model produces empty, repetitive or malformed answers, report its exact GGUF filename and model metadata rather than assuming the display window is at fault.

## Real-model smoke test

After importing or downloading a GGUF model, run a short generation test from a terminal (this works over SSH and does not open the desktop window):

```bash
python3 -m piai --smoke-test ~/PiAI/models/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

PiAI loads the file through its own reader, tokenizer and decoder, then attempts to generate up to eight tokens. A successful result verifies that this particular model completed a real generation pass on this device; it does not prove compatibility with every GGUF model. On a Raspberry Pi 3, the first generation can take a while. If it fails, keep the full error output together with the `--diagnose` output.

## Running from source

Install Tkinter from the operating system package manager, then start PiAI:

```bash
sudo apt install -y python3-tk
python3 -m piai
```

## Project layout

| Path | Purpose |
| --- | --- |
| `piai/ui.py` | Tkinter interface and application workflow |
| `piai/engine.py` | Local generation and chat prompt construction |
| `piai/native/tokenizer.py` | GGUF tokenizer implementation |
| `piai/native/kernels.py` | Quantized tensor decoding kernels |
| `piai/native/tensor_store.py` | Memory-mapped GGUF tensor access |
| `piai/native/transformer.py` | Transformer decoder and inference operations |
| `piai/gguf.py` | GGUF metadata and tensor-directory reader |
| `piai/models.py` | Model import, download and validation |
| `piai/database.py` | SQLite conversation history |
| `scripts/` | Installation and removal helpers |
| `tests/` | Automated tests |

## Tests

Run from the repository root:

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q piai run.py
python3 -m piai --diagnose
```

Unit tests and mocked inference tests do not establish compatibility with every real model or Raspberry Pi board. Record the board model, RAM, OS version, architecture, GGUF filename and error output when reporting a hardware issue.

## Data and privacy

PiAI stores settings and conversations in `~/.local/share/piai/` and models in `~/PiAI/models/`. Local-mode prompts are processed by the model on the device. Model downloading is a separate internet operation.

## Licence

MIT. See [LICENSE](LICENSE).
