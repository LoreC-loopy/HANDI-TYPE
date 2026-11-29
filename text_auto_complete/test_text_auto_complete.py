import tkinter as tk
from tkinter import ttk
from collections import defaultdict
from pathlib import Path
import re

# ---------------------------------------------------------------------------
# Tokenizer rules per mode kind.
#   code  : keeps case, allows dotted paths (self.data_frame.dropna)
#   prose : lowercased words, keeps apostrophes (don't, I'm)
# ---------------------------------------------------------------------------
CODE_TOKEN_RE = re.compile(r'[a-zA-Z_][a-zA-Z0-9_\.]*')
CODE_PREFIX_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_\.]*)$')

PROSE_TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)*")
PROSE_PREFIX_RE = re.compile(r"([a-zA-Z][a-zA-Z']*)$")


def looks_like_code(text):
    """A preset is treated as code if a noticeable share of its characters are code symbols."""
    symbols = sum(text.count(c) for c in "(){}[]=;<>")
    return symbols / max(len(text), 1) > 0.02


def discover_presets(folder=None):
    """Every *.txt beside this script is a preset. 'email_.txt' -> mode 'email' (underscores discarded)."""
    folder = Path(folder) if folder else Path(__file__).resolve().parent
    presets = {}
    for path in sorted(folder.glob("*.txt")):
        name = path.stem.replace("_", "").strip()
        if not name:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        presets[name] = presets.get(name, "") + "\n" + text
    return presets


class CodeAdaptivePredictor:
    def __init__(self, decay_rate=0.9995):
        self.decay_rate = decay_rate
        self.l1, self.l2, self.l3 = 0.15, 0.35, 0.50
        self.step = 0
        self.code_modes = set()  # modes that use the code tokenizer; everything else is prose

        self.unigrams = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        self.total_words = defaultdict(float)

        self.bigrams = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.bigram_totals = defaultdict(lambda: defaultdict(float))

        self.trigrams = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.trigram_totals = defaultdict(lambda: defaultdict(float))

        # O(1) Prefix Index
        self.prefix_index = defaultdict(lambda: defaultdict(set))

    def _get_decayed_unigram(self, k, token):
        score, last_step = self.unigrams[k][token]
        if score == 0.0:
            return 0.0
        return score * (self.decay_rate ** (self.step - last_step))

    def is_code(self, k):
        return k is None or k in self.code_modes

    def prefix_re(self, k):
        return CODE_PREFIX_RE if self.is_code(k) else PROSE_PREFIX_RE

    def tokenize(self, text, k=None):
        if self.is_code(k):
            return CODE_TOKEN_RE.findall(text)
        return [t.lower() for t in PROSE_TOKEN_RE.findall(text)]

    def ingest_codebase(self, full_code, k="python"):
        tokens = self.tokenize(full_code, k)
        for i, w_t in enumerate(tokens):
            w_t1 = tokens[i - 1] if i >= 1 else None
            w_t2 = tokens[i - 2] if i >= 2 else None
            self.update(w_t, w_t1, w_t2, k=k, boost=1.0)

    def update(self, w_t, w_t1=None, w_t2=None, k="python", boost=1.0):
        # Strip trailing dots (e.g., if user typed "self.")
        w_t = w_t.rstrip(".")
        if not w_t:
            return

        self.step += 1

        current_score = self._get_decayed_unigram(k, w_t)
        self.unigrams[k][w_t] = [current_score + boost, self.step]
        self.total_words[k] = (self.total_words[k] * self.decay_rate) + boost

        lower_t = w_t.lower()
        for i in range(1, min(len(lower_t) + 1, 15)):
            self.prefix_index[k][lower_t[:i]].add(w_t)

        if w_t1:
            w_t1 = w_t1.rstrip(".")
            self.bigrams[k][w_t1][w_t] += boost
            self.bigram_totals[k][w_t1] += boost

        if w_t2 and w_t1:
            ctx = (w_t2.rstrip("."), w_t1.rstrip("."))
            self.trigrams[k][ctx][w_t] += boost
            self.trigram_totals[k][ctx] += boost

    def compute_probability(self, w_t, w_t1=None, w_t2=None, k="python"):
        p1 = self._get_decayed_unigram(k, w_t) / max(self.total_words[k], 1e-5)

        p2 = 0.0
        if w_t1 and self.bigram_totals[k][w_t1] > 0:
            p2 = self.bigrams[k][w_t1][w_t] / self.bigram_totals[k][w_t1]

        p3 = 0.0
        if w_t2 and w_t1 and self.trigram_totals[k][(w_t2, w_t1)] > 0:
            p3 = self.trigrams[k][(w_t2, w_t1)][w_t] / self.trigram_totals[k][(w_t2, w_t1)]

        return (self.l3 * p3) + (self.l2 * p2) + (self.l1 * p1)

    def predict(self, prefix, history_tokens, k="python", top_n=4):
        w_t1 = history_tokens[-1].rstrip(".") if len(history_tokens) >= 1 else None
        w_t2 = history_tokens[-2].rstrip(".") if len(history_tokens) >= 2 else None

        if prefix:
            candidates = self.prefix_index[k][prefix.lower()]
        elif w_t1:
            candidates = self.bigrams[k][w_t1].keys()
        else:
            return []

        # Prose tokens are stored lowercase, so compare against the lowercased prefix
        own = prefix if self.is_code(k) else prefix.lower()

        scored = []
        for token in candidates:
            if token != own:
                prob = self.compute_probability(token, w_t1, w_t2, k=k)
                if prob > 0:
                    scored.append((token, prob))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]


class CodeEditorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("O(1) Adaptive Auto-Complete (Hardened)")
        self.root.geometry("780x520")

        self.model = CodeAdaptivePredictor()
        self.lang_k = tk.StringVar()
        self.loaded_modes = set()
        self.suggestions = []
        self.tooltip_visible = False
        self.last_learned_sig = None  # Prevents duplicate learning on repeated spaces/tabs
        self.skip_next_release = False  # Ctrl+Space's own key-release must not hide the tooltip

        top = tk.Frame(root, pady=6, padx=10, bg="#252526")
        top.pack(fill="x")
        tk.Label(top, text="Mode:", bg="#252526", fg="#cccccc", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.mode_box = ttk.Combobox(top, textvariable=self.lang_k, values=[], state="readonly", width=14)
        self.mode_box.pack(side="left", padx=8)
        self.mode_box.bind("<<ComboboxSelected>>", self.on_mode_changed)
        ttk.Button(top, text="Reload presets", command=self.load_presets).pack(side="left")
        tk.Label(top, text="[Tab] Accept Prefix | [Ctrl+Space] Next-Word | [Esc] Dismiss", bg="#252526", fg="#888888").pack(side="right")

        self.text = tk.Text(
            root, font=("Consolas", 12), bg="#1e1e1e", fg="#d4d4d4",
            insertbackground="white", wrap="none", undo=True, tabs=("4c",)
        )
        self.text.pack(expand=True, fill="both")

        self.tooltip = tk.Toplevel(root)
        self.tooltip.wm_overrideredirect(True)
        self.tooltip.withdraw()

        self.tooltip_label = tk.Label(
            self.tooltip, text="", background="#252526", foreground="#4fc1ff",
            font=("Consolas", 10), padx=8, pady=4, relief="solid", borderwidth=1
        )
        self.tooltip_label.pack()

        self.text.bind("<KeyRelease>", self.on_key_release)
        self.text.bind("<Tab>", self.on_tab_pressed)
        self.text.bind("<Control-space>", self.force_next_word_predict)
        self.text.bind("<Button-1>", lambda e: self.hide_tooltip())

        self.load_presets()

    # ----- presets / modes -------------------------------------------------
    def load_presets(self):
        """Scan the script's folder for *.txt files. Only modes not loaded yet are added,
        so pressing Reload never double-counts or wipes what a mode has already learned."""
        for name, text in discover_presets().items():
            if name in self.loaded_modes:
                continue
            if looks_like_code(text):
                self.model.code_modes.add(name)
            self.model.ingest_codebase(text, k=name)
            self.loaded_modes.add(name)

        if not self.loaded_modes:  # no .txt files found: still usable, just starts empty
            self.loaded_modes.add("default")

        modes = sorted(self.loaded_modes)
        self.mode_box["values"] = modes
        if self.lang_k.get() not in modes:
            self.lang_k.set(modes[0])

    def on_mode_changed(self, event=None):
        self.hide_tooltip()
        self.last_learned_sig = None
        self.text.focus_set()

    # ----- tooltip ---------------------------------------------------------
    def hide_tooltip(self):
        self.tooltip.withdraw()
        self.tooltip_visible = False
        self.suggestions = []

    def show_tooltip(self, suggestions):
        bbox = self.text.bbox(tk.INSERT)
        if not bbox:
            self.hide_tooltip()
            return

        x, y, _, h = bbox
        sx = self.text.winfo_rootx() + x
        sy = self.text.winfo_rooty() + y + h + 3
        labels = [f"{tok} ({prob:.2f})" for tok, prob in suggestions]
        self.tooltip_label.config(text=" | ".join(labels) + "  [Tab]")
        self.tooltip.geometry(f"+{sx}+{sy}")
        self.tooltip.deiconify()
        self.tooltip_visible = True

    # ----- context / events ------------------------------------------------
    def parse_context(self):
        cursor = self.text.index(tk.INSERT)
        text_before = self.text.get(f"{cursor} - 500 chars", cursor)
        k = self.lang_k.get()

        if not text_before:
            return "", []

        # Check if the character right before cursor is part of a word/identifier
        match = self.model.prefix_re(k).search(text_before)
        if match:
            prefix = match.group(1)
            earlier_text = text_before[:match.start()]
            history = self.model.tokenize(earlier_text, k)
            return prefix, history
        else:
            history = self.model.tokenize(text_before, k)
            return "", history

    def on_key_release(self, event):
        if event.keysym in ("Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Tab", "Up", "Down", "Left", "Right"):
            return
        if self.skip_next_release:
            self.skip_next_release = False
            return
        if event.keysym == "Escape":
            self.hide_tooltip()
            return

        prefix, history = self.parse_context()
        k = self.lang_k.get()

        if prefix == "" and len(history) >= 1:
            # Learn a word only at the moment it is finished: the character just typed is a
            # delimiter AND the text before it ends in a word. Typing "hello, " therefore learns
            # "hello" once (at the comma), not again at the space.
            cursor = self.text.index(tk.INSERT)
            before = self.text.get(f"{cursor} - 50 chars", cursor)
            if before and self.model.prefix_re(k).search(before[:-1]):
                w_t = history[-1]
                sig = (cursor, w_t)
                if sig != self.last_learned_sig:
                    w_t1 = history[-2] if len(history) >= 2 else None
                    w_t2 = history[-3] if len(history) >= 3 else None
                    self.model.update(w_t, w_t1, w_t2, k=k, boost=1.0)
                    self.last_learned_sig = sig

            # Don't auto-pop next-word tooltips on blank lines or after punctuation; keeps Tab safe for indenting
            self.hide_tooltip()
            return

        # Only auto-show tooltip when actively typing a prefix
        if len(prefix) >= 1:
            self.suggestions = self.model.predict(prefix, history, k=k)
            if self.suggestions:
                self.show_tooltip(self.suggestions)
            else:
                self.hide_tooltip()
        else:
            self.hide_tooltip()

    def force_next_word_predict(self, event):
        """Manually trigger next-word prediction via Ctrl+Space."""
        prefix, history = self.parse_context()
        self.suggestions = self.model.predict(prefix, history, k=self.lang_k.get())
        self.skip_next_release = True  # the release of this same Space key would otherwise hide the tooltip
        if self.suggestions:
            self.show_tooltip(self.suggestions)
        return "break"

    def on_tab_pressed(self, event):
        # Only accept if tooltip is actively visible and we have suggestions
        if not self.tooltip_visible or not self.suggestions:
            return  # Falls through to normal Tab indentation

        chosen, _ = self.suggestions[0]
        prefix, history = self.parse_context()
        k = self.lang_k.get()

        w_t1 = history[-1] if len(history) >= 1 else None
        w_t2 = history[-2] if len(history) >= 2 else None
        self.model.update(chosen, w_t1, w_t2, k=k, boost=1.5)

        # Prose is stored lowercase; restore the capital if the user started the word with one
        if not self.model.is_code(k) and prefix[:1].isupper():
            chosen = chosen[:1].upper() + chosen[1:]

        if prefix:
            self.text.delete(f"insert-{len(prefix)}c", tk.INSERT)
        self.text.insert(tk.INSERT, chosen)

        self.hide_tooltip()
        return "break"


if __name__ == "__main__":
    root = tk.Tk()
    app = CodeEditorUI(root)
    root.mainloop()