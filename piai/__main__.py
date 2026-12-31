"""PiAI application entry point and headless diagnostics command."""
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description="PiAI local GGUF assistant")
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="print local platform and inference compatibility information, then exit",
    )
    args = parser.parse_args(argv)

    if args.diagnose:
        from .diagnostics import collect_diagnostics
        print(json.dumps(collect_diagnostics(), indent=2, sort_keys=True))
        return 0

    # Import Tkinter only for the graphical application. Diagnostics therefore
    # remain usable on headless systems and installations without python3-tk.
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
