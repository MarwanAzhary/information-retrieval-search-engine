import contextlib, io, os, sys
import tkinter as tk
from tkinter import filedialog, scrolledtext, ttk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import run, show_custom
from pipeline import DOCS

state = {"res": None, "full": ""}
BG = "#f4f6f8"
CARD = "#ffffff"
FG = "#1f2937"
MUTED = "#6b7280"
ACCENT = "#2563eb"


def setup_style():
    style = ttk.Style()
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=FG, font=("Segoe UI", 10))
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD)
    style.configure("TLabel", background=BG, foreground=FG)
    style.configure("Card.TLabel", background=CARD, foreground=FG)
    style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
    style.configure("CardMuted.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
    style.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI", 17, "bold"))
    style.configure("Sub.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
    style.configure("Section.TLabelframe", background=CARD)
    style.configure("Section.TLabelframe.Label", background=CARD, foreground=ACCENT, font=("Segoe UI", 10, "bold"))
    style.configure("TButton", font=("Segoe UI", 9), padding=5)
    style.configure("Accent.TButton", background=ACCENT, foreground="white", font=("Segoe UI", 9, "bold"), padding=6)
    style.map("Accent.TButton", background=[("active", "#1d4ed8")])
    style.configure("TEntry", padding=4)
    style.configure("TCombobox", padding=3)


def main(auto_close_ms=0):
    root = tk.Tk()
    setup_style()
    root.title("IR Search Studio - Positional Index")
    root.geometry("1040x720")
    root.minsize(900, 620)
    root.configure(bg=BG)

    folder_var = tk.StringVar(value="data")
    mode_var = tk.StringVar(value="Auto")
    query_var = tk.StringVar()
    summary_var = tk.StringVar(value="No dataset loaded yet. Choose a folder, then click Load dataset.")
    status_var = tk.StringVar(value="Ready")

    header = ttk.Frame(root, padding=(18, 14, 18, 6))
    header.pack(fill="x")
    ttk.Label(header, text="Information Retrieval Search", style="Title.TLabel").pack(anchor="w")
    ttk.Label(header, text="Import a folder of .txt documents, build the index, and rank results.", style="Sub.TLabel").pack(anchor="w", pady=(2, 0))

    body = ttk.Frame(root, padding=(18, 6, 18, 10))
    body.pack(fill="both", expand=True)
    body.columnconfigure(1, weight=1)
    body.rowconfigure(3, weight=1)

    ds = ttk.LabelFrame(body, text=" 1  Dataset import ", padding=12, style="Section.TLabelframe")
    ds.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
    ds.columnconfigure(1, weight=1)
    ttk.Label(ds, text="Folder", style="Card.TLabel").grid(row=0, column=0, sticky="w")
    ttk.Entry(ds, textvariable=folder_var).grid(row=0, column=1, sticky="ew", padx=6)

    def set_folder(value):
        folder_var.set(value)
        state["res"] = None
        state["full"] = ""
        summary_var.set("Ready to load: " + value)
        status_var.set("Folder selected: " + value)

    def choose_folder():
        path = filedialog.askdirectory(initialdir=os.getcwd())
        if path:
            set_folder(path)

    ttk.Button(ds, text="Browse…", command=choose_folder).grid(row=0, column=2, padx=3)
    ttk.Button(ds, text="Load dataset", command=lambda: load_dataset(), style="Accent.TButton").grid(row=0, column=3, padx=(6, 0))

    quick = ttk.Frame(ds, style="Card.TFrame")
    quick.grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))
    ttk.Label(quick, text="Quick select:", style="CardMuted.TLabel").pack(side="left", padx=(0, 6))
    ttk.Button(quick, text="Official (data)", command=lambda: set_folder("data")).pack(side="left", padx=2)
    ttk.Button(quick, text="Health example (data_example)", command=lambda: set_folder("data_example")).pack(side="left", padx=2)
    ttk.Label(ds, textvariable=summary_var, style="CardMuted.TLabel").grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 0))

    qf = ttk.LabelFrame(body, text=" 2  Query ", padding=12, style="Section.TLabelframe")
    qf.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 10))
    qf.columnconfigure(1, weight=1)
    ttk.Label(qf, text="Mode", style="Card.TLabel").grid(row=0, column=0, sticky="w")
    mode = ttk.Combobox(qf, textvariable=mode_var, values=["Auto", "Term", "Phrase", "AND", "AND NOT"], state="readonly", width=14)
    mode.current(0)
    mode.grid(row=0, column=1, sticky="w")
    ttk.Label(qf, text="Query", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(8, 0))
    query_entry = ttk.Entry(qf, textvariable=query_var)
    query_entry.grid(row=1, column=1, sticky="ew", padx=6, pady=(8, 0))
    query_entry.bind("<Return>", lambda _event: run_query())
    ttk.Button(qf, text="Run query", command=lambda: run_query(), style="Accent.TButton").grid(row=1, column=2, padx=(6, 0), pady=(8, 0))
    ttk.Label(qf, text='Tip: for AND / AND NOT use "part one, part two".', style="CardMuted.TLabel").grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))

    rf = ttk.LabelFrame(body, text=" 3  Results ", padding=8, style="Section.TLabelframe")
    rf.grid(row=3, column=0, columnspan=2, sticky="nsew")
    rf.columnconfigure(0, weight=1)
    rf.rowconfigure(0, weight=1)
    out = scrolledtext.ScrolledText(rf, wrap="word", height=18, font=("Consolas", 9), bg=CARD, fg=FG, insertbackground=FG, relief="flat", padx=10, pady=8)
    out.grid(row=0, column=0, columnspan=2, sticky="nsew")
    out.tag_configure("head", foreground=ACCENT, font=("Consolas", 9, "bold"))
    out.tag_configure("rank", foreground="#047857", font=("Consolas", 9, "bold"))
    out.tag_configure("muted", foreground=MUTED)
    actions = ttk.Frame(rf, style="Card.TFrame")
    actions.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
    ttk.Button(actions, text="Show full output", command=lambda: show_full()).pack(side="left", padx=2)
    ttk.Button(actions, text="Clear", command=lambda: clear()).pack(side="left", padx=2)

    ttk.Label(root, textvariable=status_var, padding=(18, 6, 18, 8), style="Muted.TLabel").pack(side="bottom", fill="x")

    def display(text):
        out.delete("1.0", "end")
        out.insert("end", text)

    def clear():
        out.delete("1.0", "end")
        status_var.set("Ready")

    def set_status(value):
        status_var.set(value)
        root.update_idletasks()

    def read_dataset():
        folder = folder_var.get().strip()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = run(folder or None)
        state["res"] = result
        state["full"] = buf.getvalue()
        return result

    def engine_line(text):
        for line in text.splitlines():
            if line.startswith("Positional index built with:"):
                return line.split(":", 1)[1].strip()
        return "unknown"

    def show_summary(folder):
        result = state["res"]
        docs = list(DOCS)
        tokens = sum(len(v) for v in result["tokens"].values())
        terms = len(result["terms"])
        out.delete("1.0", "end")
        out.insert("end", "Dataset loaded\n", "head")
        out.insert("end", f"Folder: {folder}\n")
        out.insert("end", f"Engine: {engine_line(state['full'])}\n")
        out.insert("end", f"Documents: {len(docs)}    Tokens: {tokens}    Unique terms: {terms}\n\n")
        out.insert("end", "Processed files\n", "head")
        out.insert("end", ", ".join(docs) + "\n\n")
        out.insert("end", "Try a query above. Example: machine learning\n", "muted")
        summary_var.set(f"{len(docs)} documents, {tokens} tokens, {terms} terms")
        set_status("Dataset loaded: " + folder)

    def load_dataset():
        folder = folder_var.get().strip() or "data"
        try:
            read_dataset()
        except Exception as exc:
            out.delete("1.0", "end")
            out.insert("end", "Could not load dataset.\n\n", "head")
            out.insert("end", str(exc))
            summary_var.set("Load failed")
            set_status("Load failed")
            return
        show_summary(folder)

    def show_full():
        if not state["full"]:
            display("Load a dataset first.")
            return
        display(state["full"])
        set_status("Showing full pipeline output")

    def build_query(text, selected):
        text = " ".join(text.strip().split())
        if not text:
            return ""
        if selected == "Auto" and "," in text:
            selected = "AND"
        if selected == "Term":
            return text.split()[0]
        if selected == "Phrase":
            return '"' + text.replace('"', "") + '"'
        if selected in ("AND", "AND NOT"):
            parts = [p.strip() for p in text.split(",", 1)]
            if len(parts) < 2:
                parts = text.split(None, 1)
            if len(parts) >= 2:
                return f"{parts[0]} {selected} {parts[1]}"
        return text

    def run_query():
        query = build_query(query_var.get(), mode_var.get())
        if not query:
            display("Enter a query first.")
            return
        if state["res"] is None:
            try:
                read_dataset()
            except Exception as exc:
                out.delete("1.0", "end")
                out.insert("end", "Could not load dataset.\n\n", "head")
                out.insert("end", str(exc))
                return
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            show_custom(query, state["res"])
        out.delete("1.0", "end")
        out.insert("end", "Query results\n", "head")
        out.insert("end", f"Query: {query}\n\n", "muted")
        for line in buf.getvalue().splitlines():
            if line.startswith("Ranking"):
                out.insert("end", line + "\n", "rank")
            elif line.startswith(("USER QUERY", "Mode:", "Matched doc", "Query term")):
                out.insert("end", line + "\n", "head")
            else:
                out.insert("end", line + "\n")
        set_status("Query finished")

    if auto_close_ms:
        root.after(auto_close_ms, root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
