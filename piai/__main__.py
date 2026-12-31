"""PiAI application entry point and headless diagnostics command."""
import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="PiAI local GGUF assistant")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--diagnose",
        action="store_true",
        help="print local platform and inference compatibility information, then exit",
    )
    actions.add_argument(
        "--smoke-test",
        metavar="MODEL.gguf",
        help="load a real GGUF model and generate a short reply without opening the GUI",
    )
    args = parser.parse_args(argv)

    if args.diagnose:
        from .diagnostics import collect_diagnostics
        print(json.dumps(collect_diagnostics(), indent=2, sort_keys=True))
        return 0

    if args.smoke_test:
        # Keep the real-model test headless so it works over SSH and on systems
        # where Tkinter is not installed. This deliberately exercises the same
        # LocalEngine path used by the chat window.
        from .engine import LocalEngine
        engine = LocalEngine()
        try:
            engine.start(args.smoke_test)
            answer = engine.generate(
                "Reply with a short greeting.",
                max_new_tokens=8,
            )
            print("PiAI loaded the model and completed an 8-token generation test.")
            print("Generated text:")
            print(answer if answer else "(no visible text was decoded)")
            return 0
        except Exception as exc:
            print("PiAI model smoke test failed: {}".format(exc), file=sys.stderr)
            return 2
        finally:
            engine.stop()

    # Import Tkinter only for the graphical application. Diagnostics and the
    # model smoke test therefore remain usable on headless systems.
    import tkinter as tk
    from tkinter import messagebox
    from .ui import PiAIWindow

    root = tk.Tk()
    try:
        PiAIWindow(root)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("PiAI startup error", str(exc))
        root.destroy()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
