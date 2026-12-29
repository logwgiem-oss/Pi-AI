"""Application entry point; creates the Tkinter window and starts its event loop."""

import tkinter as tk
from tkinter import messagebox
from .ui import PiAIWindow


def main():
    root = tk.Tk()
    try:
        PiAIWindow(root)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("PiAI startup error", str(exc))
        root.destroy()


if __name__ == "__main__":
    main()
