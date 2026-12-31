"""Tkinter desktop interface for PiAI. UI actions delegate to the engine and storage modules."""
import queue, threading, subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from .config import Settings
from .database import ConversationStore
from .engine import LocalEngine
from .hardware import detect_hardware, model_advice
from .models import ModelManager, recommended_model

BG="#10121A"; PANEL="#191D2A"; PANEL2="#252B3B"; FG="#F4F5FA"; MUTED="#A8AEC1"; PURPLE="#8B5CF6"; TEAL="#42DCC5"
CHAT_PROMPT="You are PiAI, a helpful assistant running locally on this device. Be accurate, clear and honest."
CODE_PROMPT="You are PiAI Coding Assistant. Help write, explain and debug code. Give clear, complete examples. Never claim code was run unless it was."

class PiAIWindow:
    """Coordinate the Tkinter UI, model manager, chat engines and history.

    Tk widgets must only be updated on the main thread. Worker threads place
    results on ``events``; ``_poll`` applies them through Tk's event loop.
    """
    def __init__(self,root):
        self.root=root; self.settings=Settings.load(); self.store=ConversationStore()
        self.models=ModelManager(); self.engine=LocalEngine(self.settings)
        self.events=queue.Queue(); self.busy=False; self.mode=tk.StringVar(value="Chat")
        self.selected_model=tk.StringVar(); self.status=tk.StringVar(value="Offline · load a local GGUF model")
        self.current_id=self.store.create("Chat"); self.logo=None
        self._style(); self._build(); self.refresh_models(); self.refresh_conversations(); self.show_history()
        self.root.after(100,self._poll); self.root.protocol("WM_DELETE_WINDOW",self.close)
        # Do not force the model manager or trigger a download on startup.
        # Users can open Model Manager and download a model only when they choose.
        if not self.models.list_models():
            self.status.set("No local model installed · open Model Manager to import or download a GGUF")

    def _style(self):
        self.root.title("PiAI — Local AI Assistant")
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.compact = sw <= 800 or sh <= 600
        width = min(sw, 1120)
        # Leave room for the desktop panel and window decorations on small displays.
        height = min(max(240, sh - 72) if self.compact else sh, 740)
        self.root.geometry(f"{width}x{height}+0+0")
        self.root.minsize(min(sw, 320), min(sh, 240))
        self.root.configure(bg=BG)
        style=ttk.Style()
        try: style.theme_use("clam")
        except tk.TclError: pass
        style.configure("TCombobox",fieldbackground=PANEL2,background=PANEL2,foreground=FG)
        style.map("TCombobox",fieldbackground=[("readonly",PANEL2)],foreground=[("readonly",FG)])

    def lbl(self,parent,text,**kw):
        return tk.Label(parent,text=text,bg=kw.pop("bg",parent.cget("bg")),fg=kw.pop("fg",FG),
                        font=kw.pop("font",("DejaVu Sans",10)),**kw)
    def btn(self,parent,text,command,primary=False):
        compact = getattr(self,"compact",False)
        return tk.Button(parent,text=text,command=command,bg=PURPLE if primary else PANEL2,fg="white" if primary else FG,
            activebackground="#7046D0",activeforeground="white",relief="flat",bd=0,
            padx=7 if compact else 12,pady=5 if compact else 9,
            font=("DejaVu Sans",8 if compact else 9,"bold" if primary else "normal"),cursor="hand2")

    def _build(self):
        if self.compact:
            self._build_compact()
            return
        head=tk.Frame(self.root,bg=PANEL); head.pack(fill="x")
        self.lbl(head,"PiAI",bg=PANEL,font=("DejaVu Sans",19,"bold")).pack(side="left",pady=10,padx=12)
        self.lbl(head,"LOCAL AI · PRIVATE BY DESIGN",bg=PANEL,fg=TEAL,font=("DejaVu Sans",8,"bold")).pack(side="left",padx=8)
        main=tk.Frame(self.root,bg=BG); main.pack(fill="both",expand=True,padx=12,pady=12)
        side=tk.Frame(main,bg=PANEL,width=215); side.pack(side="left",fill="y",padx=(0,10)); side.pack_propagate(False)
        self.lbl(side,"WORKSPACE",bg=PANEL,fg=MUTED,font=("DejaVu Sans",8,"bold")).pack(anchor="w",padx=14,pady=(15,8))
        for t,fn in [("＋  New chat",self.new_chat),("⌘  Coding assistant",self.toggle_code),("▣  Model manager",self.model_manager),("⚙  Settings",self.settings_dialog),("ⓘ  About",self.about)]:
            self.btn(side,t,fn).pack(fill="x",padx=9,pady=3)
        self.lbl(side,"RECENT CONVERSATIONS",bg=PANEL,fg=MUTED,font=("DejaVu Sans",8,"bold")).pack(anchor="w",padx=14,pady=(17,5))
        self.chatlist=tk.Listbox(side,bg=PANEL,fg=FG,selectbackground="#514080",relief="flat",highlightthickness=0,activestyle="none")
        self.chatlist.pack(fill="both",expand=True,padx=9,pady=5); self.chatlist.bind("<<ListboxSelect>>",self.open_conversation)
        tk.Label(side,textvariable=self.status,bg=PANEL,fg=TEAL,wraplength=185,justify="left").pack(anchor="w",padx=13,pady=12)
        center=tk.Frame(main,bg=BG); center.pack(side="left",fill="both",expand=True)
        self._build_chat(center,compact=False)

    def _build_compact(self):
        # Keep the conversation list model available to shared refresh/open methods,
        # but hide the list on tiny screens to preserve chat space.
        self.chatlist=tk.Listbox(self.root)
        head=tk.Frame(self.root,bg=PANEL); head.pack(fill="x")
        self.lbl(head,"PiAI",bg=PANEL,font=("DejaVu Sans",13,"bold")).pack(side="left",padx=7,pady=4)
        menu=tk.Menubutton(head,text="Menu ▾",bg=PANEL2,fg=FG,relief="flat",padx=8,pady=5)
        menu.pack(side="right",padx=5,pady=3)
        options=tk.Menu(menu,tearoff=0)
        for label,fn in [("New chat",self.new_chat),("Coding assistant",self.toggle_code),("Model manager",self.model_manager),("Settings",self.settings_dialog),("About",self.about)]:
            options.add_command(label=label,command=fn)
        menu.configure(menu=options)
        center=tk.Frame(self.root,bg=BG); center.pack(fill="both",expand=True,padx=4,pady=4)
        self._build_chat(center,compact=True)

    def _build_chat(self,center,compact=False):
        bar=tk.Frame(center,bg=BG); bar.pack(fill="x",pady=(0,4))
        if compact:
            # Split controls across rows so the 3.5-inch 480x320 display
            # keeps every control touchable instead of squeezing one toolbar.
            self.lbl(bar,"Mode",bg=BG,fg=MUTED,font=("DejaVu Sans",8)).pack(side="left")
            modebox=ttk.Combobox(bar,textvariable=self.mode,values=["Chat","Coding assistant"],state="readonly",width=11)
            modebox.pack(side="left",padx=3); modebox.bind("<<ComboboxSelected>>",lambda e:self.new_chat())
            modelbar=tk.Frame(center,bg=BG); modelbar.pack(fill="x",pady=(0,3))
            self.modelbox=ttk.Combobox(modelbar,textvariable=self.selected_model,state="readonly")
            self.modelbox.pack(side="left",padx=(0,3),fill="x",expand=True)
            self.load_button=self.btn(modelbar,"Load",self.load_model,True)
            self.load_button.pack(side="right",padx=(3,0),ipadx=5,ipady=3)
            self.btn(modelbar,"Download",self.download_recommended_model).pack(side="right",ipadx=3,ipady=3)
            self.status_label=tk.Label(center,textvariable=self.status,bg=BG,fg=TEAL,
                anchor="w",justify="left",font=("DejaVu Sans",8))
            self.status_label.pack(fill="x",pady=(0,3))
        else:
            self.lbl(bar,"Mode",bg=BG,fg=MUTED).pack(side="left")
            modebox=ttk.Combobox(bar,textvariable=self.mode,values=["Chat","Coding assistant"],state="readonly",width=18)
            modebox.pack(side="left",padx=7); modebox.bind("<<ComboboxSelected>>",lambda e:self.new_chat())
            self.modelbox=ttk.Combobox(bar,textvariable=self.selected_model,state="readonly",width=29)
            self.modelbox.pack(side="left",padx=(12,6))
            self.load_button=self.btn(bar,"Load model",self.load_model,True)
            self.load_button.pack(side="left")
            self.btn(bar,"Download model",self.download_recommended_model).pack(side="left",padx=6)
        transcript_frame=tk.Frame(center,bg=BG); transcript_frame.pack(fill="both",expand=True)
        self.transcript=tk.Text(transcript_frame,bg=PANEL,fg=FG,insertbackground=FG,relief="flat",wrap="word",
            padx=7 if compact else 18,pady=7 if compact else 15,
            font=("DejaVu Sans",8 if compact else 10),state="disabled")
        scroll=tk.Scrollbar(transcript_frame,command=self.transcript.yview)
        self.transcript.configure(yscrollcommand=scroll.set)
        self.transcript.pack(side="left",fill="both",expand=True)
        scroll.pack(side="right",fill="y")
        self.transcript.tag_configure("user",foreground="#BFC9FF",font=("DejaVu Sans",8 if compact else 10,"bold"),spacing1=4)
        self.transcript.tag_configure("assistant",foreground=TEAL,font=("DejaVu Sans",8 if compact else 10,"bold"),spacing1=4)
        self.transcript.tag_configure("body",foreground=FG,spacing3=4)
        compose=tk.Frame(center,bg=PANEL,padx=4 if compact else 10,pady=4 if compact else 10); compose.pack(fill="x",pady=(4,0))
        self.input=tk.Text(compose,height=2 if compact else 3,bg=PANEL2,fg=FG,insertbackground=FG,relief="flat",
            wrap="word",padx=5,pady=4,font=("DejaVu Sans",9 if compact else 10))
        self.input.pack(side="left",fill="x",expand=True); self.input.bind("<Control-Return>",self.send_key)
        self.send_button=self.btn(compose,"Send",self.send,True); self.send_button.pack(side="right",padx=(4,0),fill="y")
        if not compact:
            self.lbl(center,"Ctrl + Enter to send · Your chat history is stored on this device",bg=BG,fg=MUTED,font=("DejaVu Sans",8)).pack(anchor="w",pady=(7,0))

    def append(self,role,text):
        self.transcript.configure(state="normal")
        self.transcript.insert("end",("YOU\n" if role=="user" else "PIAI\n"),role)
        self.transcript.insert("end",text+"\n\n","body")
        self.transcript.configure(state="disabled"); self.transcript.see("end")

    def show_history(self):
        self.transcript.configure(state="normal"); self.transcript.delete("1.0","end")
        history=self.store.history(self.current_id,1000)
        if not history:
            self.transcript.insert("end","Welcome to PiAI\n","assistant")
            self.transcript.insert("end","Import or download a GGUF model, then load it to chat entirely offline.\n","body")
        for m in history:
            self.transcript.insert("end",("YOU\n" if m["role"]=="user" else "PIAI\n"),m["role"])
            self.transcript.insert("end",m["content"]+"\n\n","body")
        self.transcript.configure(state="disabled"); self.transcript.see("end")

    def refresh_conversations(self):
        self.rows=self.store.list_conversations(); self.chatlist.delete(0,"end")
        for _,title,mode in self.rows:self.chatlist.insert("end",title[:27])

    def new_chat(self):
        self.current_id=self.store.create(self.mode.get()); self.refresh_conversations(); self.show_history()
    def toggle_code(self):
        self.mode.set("Coding assistant" if self.mode.get()=="Chat" else "Chat"); self.new_chat()
    def open_conversation(self,_=None):
        sel=self.chatlist.curselection()
        if sel:
            self.current_id,self_title,self_mode=self.rows[sel[0]]
            self.mode.set(self_mode); self.show_history()

    def refresh_models(self):
        names=[p.name for p in self.models.list_models()]
        self.modelbox["values"]=names
        if self.selected_model.get() not in names:self.selected_model.set(names[0] if names else "")

    def open_chat_window(self):
        """Open a dedicated, touch-friendly window for chatting with the loaded model."""
        existing = getattr(self, "chat_window", None)
        if existing is not None and existing.winfo_exists():
            existing.deiconify()
            existing.lift()
            self.input.focus_set()
            return

        win = tk.Toplevel(self.root)
        self.chat_window = win
        win.title("PiAI — Chat")
        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        win.geometry(f"{sw}x{max(240, sh - 72)}+0+0" if self.compact else "900x650")
        win.configure(bg=BG)
        win.protocol("WM_DELETE_WINDOW", win.withdraw)

        header = tk.Frame(win, bg=PANEL)
        header.pack(fill="x")
        self.lbl(header, "Chat with PiAI", bg=PANEL,
                 font=("DejaVu Sans", 13 if self.compact else 16, "bold")).pack(side="left", padx=10, pady=8)
        self.lbl(header, "", textvariable=self.status, bg=PANEL, fg=TEAL,
                 font=("DejaVu Sans", 8), width=24, anchor="e").pack(side="right", padx=8)

        # Pack the composer before the expanding transcript so it always remains visible.
        compose = tk.Frame(win, bg=PANEL, padx=6, pady=6)
        compose.pack(side="bottom", fill="x", padx=5, pady=5)
        self.input = tk.Text(
            compose, height=3 if self.compact else 4, bg=PANEL2, fg=FG,
            insertbackground=FG, relief="flat", wrap="word", padx=8, pady=7,
            font=("DejaVu Sans", 11)
        )
        self.input.pack(side="top", fill="x", expand=False)
        self.input.bind("<Control-Return>", self.send_key)
        self.send_button = self.btn(compose, "Send message", self.send, True)
        self.send_button.pack(side="top", fill="x", pady=(6, 0))

        transcript_frame = tk.Frame(win, bg=BG)
        transcript_frame.pack(side="top", fill="both", expand=True, padx=5, pady=5)
        self.transcript = tk.Text(
            transcript_frame, bg=PANEL, fg=FG, insertbackground=FG,
            relief="flat", wrap="word", padx=10, pady=10,
            font=("DejaVu Sans", 9 if self.compact else 11), state="disabled"
        )
        scroll = tk.Scrollbar(transcript_frame, command=self.transcript.yview)
        self.transcript.configure(yscrollcommand=scroll.set)
        self.transcript.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.transcript.tag_configure("user", foreground="#BFC9FF", font=("DejaVu Sans", 9, "bold"), spacing1=5)
        self.transcript.tag_configure("assistant", foreground=TEAL, font=("DejaVu Sans", 9, "bold"), spacing1=5)
        self.transcript.tag_configure("body", foreground=FG, spacing3=5)
        self.show_history()
        self.input.focus_set()

    def load_model(self):
        """Load the selected GGUF model in a worker thread."""
        name=self.selected_model.get()
        if not name:
            messagebox.showinfo("PiAI","Import or download a GGUF model in Model Manager first.")
            return
        path=self.models.directory/name
        if getattr(self,"loading_model",False):
            return
        self.loading_model=True
        self.status.set(f"Loading {name}…")
        button=getattr(self,"load_button",None)
        if button is not None:
            button.configure(state="disabled",text="Loading…")
        def worker():
            try:
                self.engine.start(path)
                self.events.put(("model_loaded",f"Ready · {name}"))
            except Exception as e:
                self.events.put(("model_load_error",str(e)))
        threading.Thread(target=worker,daemon=True).start()

    def send_key(self,_):self.send(); return "break"
    def send(self):
        """Persist a user turn and generate its reply without blocking Tkinter.

        Capture the conversation ID before starting the worker so a reply is
        stored in the chat where its request originated, even if the user
        switches conversations while generation is running.
        """
        if self.busy:return
        text=self.input.get("1.0","end").strip()
        if not text:return
        name=self.selected_model.get()
        if not name:
            messagebox.showinfo("No model","Choose a GGUF model in Model Manager first.");return
        self.input.delete("1.0","end"); cid=self.current_id
        self.append("user",text); self.store.add_message(cid,"user",text); self.store.set_title_if_new(cid,text); self.refresh_conversations()
        system=CODE_PROMPT if self.mode.get()=="Coding assistant" else CHAT_PROMPT
        messages=[{"role":"system","content":system}]+self.store.history(cid,30)
        model=self.models.directory/name; self.busy=True; self.send_button.configure(state="disabled",text="Thinking…")
        def worker():
            try:
                self.engine.start(model)
                answer=self.engine.chat(messages)
                self.store.add_message(cid,"assistant",answer)
                self.events.put(("answer",(cid,answer)))
            except Exception as e:self.events.put(("error",str(e)))
        threading.Thread(target=worker,daemon=True).start()

    def _display_answer(self, conversation_id, answer):
        """Render a reply only when its originating conversation is selected."""
        if conversation_id == self.current_id:
            self.append("assistant", answer)

    def _poll(self):
        """Apply worker results on Tk's main thread and schedule the next poll."""
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=="answer":
                    cid, answer = value
                    self._display_answer(cid, answer)
                    self.status.set("Ready · local inference")
                    self.busy=False; self.send_button.configure(state="normal",text="Send ↗")
                elif kind=="status":self.status.set(value)
                elif kind=="model_loaded":
                    self.status.set(value)
                    self.loading_model=False
                    self.open_chat_window()
                    button=getattr(self,"load_button",None)
                    if button is not None: button.configure(state="normal",text="Load")
                elif kind=="model_load_error":
                    self.status.set("Model load failed")
                    self.loading_model=False
                    button=getattr(self,"load_button",None)
                    if button is not None: button.configure(state="normal",text="Load")
                    messagebox.showerror("PiAI · Model load failed",value)
                elif kind=="error":
                    if getattr(self,"download_window",None) and self.download_window.winfo_exists():
                        self.download_window.destroy()
                    self.status.set("Engine needs attention"); messagebox.showerror("PiAI",value)
                    self.busy=False; self.send_button.configure(state="normal",text="Send ↗")
                elif kind=="download":
                    done,total=value
                    self.status.set(f"Downloading model: {done/1e6:.0f} MB")
                    if getattr(self,"download_label",None) and self.download_label.winfo_exists():
                        self.download_label.configure(text=(f"Downloaded {done/1e6:.0f} of {total/1e6:.0f} MB" if total else f"Downloaded {done/1e6:.0f} MB"))
                        if total:
                            self.download_bar.configure(value=min(100,done*100/total))
                elif kind=="downloaded":
                    if getattr(self,"download_window",None) and self.download_window.winfo_exists():
                        self.download_window.destroy()
                    self.refresh_models()
                    self.selected_model.set(Path(value).name)
                    self.status.set("Downloaded · select Load model to start")
                    messagebox.showinfo("PiAI","Model downloaded onto this Raspberry Pi and added to your model list.")
        except queue.Empty:pass
        self.root.after(100,self._poll)

    def download_recommended_model(self):
        """Download the recommended starter GGUF directly onto this Raspberry Pi."""
        choice = recommended_model(detect_hardware()["ram_mb"])
        name = choice["name"]
        existing=next((p for p in self.models.list_models() if p.name==name),None)
        if existing:
            self.selected_model.set(existing.name)
            self.status.set("Recommended model is already downloaded")
            messagebox.showinfo("PiAI","The recommended model is already downloaded on this Pi.")
            return
        if getattr(self,"download_window",None) and self.download_window.winfo_exists():
            self.download_window.lift()
            return
        if not messagebox.askyesno("Download recommended model",
            f"Download {choice['label']} (about {choice['size_mb']} MB) for this Raspberry Pi? "
            f"{choice['reason']} Internet and free storage are required.", parent=self.root):
            return
        win=tk.Toplevel(self.root)
        self.download_window=win
        win.title("Downloading PiAI model")
        win.configure(bg=BG)
        win.geometry("320x130")
        win.transient(self.root)
        self.download_label=tk.Label(win,text="Connecting to model host…",bg=BG,fg=FG)
        self.download_label.pack(fill="x",padx=14,pady=(18,8))
        self.download_bar=ttk.Progressbar(win,maximum=100,mode="determinate")
        self.download_bar.pack(fill="x",padx=14,pady=8)
        self.lbl(win,"Keep PiAI open while the model downloads.",bg=BG,fg=MUTED).pack(padx=10,pady=4)
        self.status.set("Downloading recommended model…")
        def progress(done,total):
            self.events.put(("download",(done,total)))
        def worker():
            try:
                path=self.models.download(choice["url"], progress=progress)
                self.events.put(("downloaded",str(path)))
            except Exception as exc:
                self.events.put(("error",f"Model download failed: {exc}"))
        threading.Thread(target=worker,daemon=True).start()

    def model_manager(self):
        w=tk.Toplevel(self.root); w.title("PiAI Model Manager")
        sw,sh=self.root.winfo_screenwidth(),self.root.winfo_screenheight()
        compact=sw<=640 or sh<=400
        w.geometry(f"{min(sw,680)}x{min(sh,480)}" if not compact else f"{sw}x{sh}")
        w.configure(bg=BG)
        self.lbl(w,"MODEL LIBRARY",bg=BG,font=("DejaVu Sans",12 if compact else 14,"bold")).pack(anchor="w",padx=8 if compact else 17,pady=(8,4))
        hw=detect_hardware()
        self.lbl(w,f"{hw['model']} · {hw['ram_mb'] or '?'} MB RAM",bg=BG,fg=MUTED,wraplength=max(180,sw-30)).pack(anchor="w",padx=8 if compact else 17)
        self.lbl(w,model_advice(hw["ram_mb"]),bg=BG,fg=TEAL,wraplength=max(180,sw-30),justify="left").pack(anchor="w",padx=8 if compact else 17,pady=5)
        choice = recommended_model(hw["ram_mb"])
        self.lbl(w,f"Recommended for this device: {choice['label']} · about {choice['size_mb']} MB. {choice['reason']} Download once; local chat can then work offline.",bg=BG,fg=MUTED,wraplength=max(180,sw-30),justify="left").pack(anchor="w",padx=8 if compact else 17)
        listing=tk.Listbox(w,bg=PANEL,fg=FG,selectbackground=PURPLE,relief="flat"); listing.pack(fill="both",expand=True,padx=8 if compact else 17,pady=7)
        def refresh():
            listing.delete(0,"end")
            for p in self.models.list_models(): listing.insert("end",f"{p.name} · {p.stat().st_size/1e6:.0f} MB")
        refresh()
        row=tk.Frame(w,bg=BG);row.pack(fill="x",padx=8 if compact else 17,pady=(0,8))
        def starter():
            self.download_recommended_model()
            w.after(300, refresh)
        self.btn(row,"Download recommended model",starter,True).pack(side="left",fill="x",expand=True)
        def import_file():
            path=filedialog.askopenfilename(parent=w,filetypes=[("GGUF models","*.gguf")])
            if path:
                try:self.models.import_model(path);refresh();self.refresh_models()
                except Exception as e:messagebox.showerror("Import failed",str(e),parent=w)
        self.btn(row,"Import",import_file).pack(side="left",padx=4)
        self.btn(row,"Folder",lambda:subprocess.Popen(["xdg-open",str(self.models.directory)])).pack(side="right")

    def settings_dialog(self):
        w=tk.Toplevel(self.root);w.title("PiAI Settings")
        sw,sh=self.root.winfo_screenwidth(),self.root.winfo_screenheight()
        compact=sw<=640 or sh<=400
        w.geometry(f"{min(sw,460)}x{min(sh,240)}" if not compact else f"{sw}x{sh}")
        w.configure(bg=BG)
        self.lbl(w,"OFFLINE OPERATION",bg=BG,font=("DejaVu Sans",12,"bold")).pack(anchor="w",padx=12,pady=(10,5))
        self.lbl(w,"PiAI runs chat locally from a GGUF model stored on this device. No cloud chat, API key, account, or network connection is used for inference. Downloading a model requires internet; once downloaded, chat works offline.",bg=BG,fg=MUTED,wraplength=max(190,sw-30),justify="left").pack(anchor="w",padx=12,pady=8)
        self.btn(w,"Close",w.destroy,True).pack(anchor="e",padx=12,pady=10)

    def about(self):
        hw=detect_hardware()
        messagebox.showinfo("About PiAI",f"PiAI 0.3.0\nLocal-first AI desktop assistant\n\n{hw['model']}\n{hw['ram_mb']} MB RAM · {hw['architecture']}\n\nLocal GGUF inference is handled by PiAI's independent reader and inference engine. PiAI keeps its own chat interface and history.")

    def close(self):
        """Release the loaded model and database before closing the window."""
        self.engine.stop();self.store.close();self.root.destroy()
