# Maintaining PiAI

## Architecture

- `piai/ui.py` contains the Tkinter interface and application workflow. Keep widget updates on Tk's main thread; background workers send results through the window's event queue.
- `piai/engine.py` owns local GGUF model loading, prompt construction and generation.
- `piai/gguf.py` reads GGUF headers, metadata and tensor descriptors without loading all weights.
- `piai/native/tokenizer.py` implements tokenization from GGUF metadata.
- `piai/native/kernels.py` implements tensor decoding and numerical primitives.
- `piai/native/tensor_store.py` memory-maps GGUF payloads and decodes requested tensor slices.
- `piai/native/transformer.py` implements the decoder and KV cache.
- `piai/models.py` imports and downloads model files. Downloads are validated before publication.
- `piai/database.py` stores conversation history in SQLite.
- `scripts/` contains installation and removal scripts; `tests/` contains automated tests.

## Maintenance rules

1. PiAI owns its GGUF reader, tokenizer, tensor kernels and inference engine. Do not add llama.cpp, llama-cpp-python or another external inference runtime.
2. Do not load full tensor payloads into Python just to inspect a GGUF file.
3. Keep model downloads atomic: validate the temporary file before replacing the final file.
4. Validate model architecture, tensor shapes and quantization types before generation.
5. Keep memory use bounded; avoid materializing full multi-gigabyte matrices.
6. Add tests whenever parsing, tokenization, quantization, persistence or engine behaviour changes.
7. Do not claim model/board compatibility until the implementation supports its complete tensor and tokenizer contract.

## Tests

From the repository root run:

```sh
python3 -m unittest discover -s tests -v
python3 -m compileall -q piai
```

Numerical unit tests are necessary but do not replace testing a real GGUF model on the target Raspberry Pi.

## Installer

The Debian installer installs PiAI's own source tree into the user's application directory and creates a virtual environment for the application. It must not compile or install a third-party inference runtime.
