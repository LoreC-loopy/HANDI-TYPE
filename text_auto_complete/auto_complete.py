import json
import os
import re
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MEMORY_DIR = BASE_DIR / "user_memory"      # one <mode>.json per mode, written automatically

INTERP_WEIGHTS = (0.15, 0.35, 0.50)        # unigram, bigram, trigram
USER_DECAY = 0.9998                        # per learned word; old habits fade slowly (half-life ~3,500 words)
PERSONAL_PRIOR = 300                       # words of your own typing at which you and the preset count 50/50
PRUNE_BELOW = 0.05                         # entries that faded below this are dropped when saving
AUTOSAVE_MS = 30_000
MAX_PREFIX = 15                            # prefix index depth

PUNCT = ",.!?:;"                           # punctuation marks are tokens too (prose modes), so they can be suggested
PUNCT_MIN = 0.25                           # a mark is only suggested when it is at least this likely
FORMAL_MODES = {"email"}                   # modes that get auto-capitalization and I'm/don't fixes
CATEGORY_MODES = {"coding"}                # modes whose files split by language: coding_py.txt -> 'coding-py'

GREETING_RE = re.compile(r"(?i)\b(?:dear|hi|hello|hey)[ \t]+$")   # the name after a greeting gets a capital
FIXES = {"i": "I", "im": "I'm", "i'm": "I'm", "ive": "I've", "i've": "I've", "i'll": "I'll", "i'd": "I'd",
         "dont": "don't", "cant": "can't", "wont": "won't", "didnt": "didn't", "doesnt": "doesn't",
         "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "couldnt": "couldn't",
         "wouldnt": "wouldn't", "shouldnt": "shouldn't", "thats": "that's", "youre": "you're",
         "theyre": "they're"}
BRANDS = {"gdrive": "GDrive", "google": "Google", "gmail": "Gmail", "github": "GitHub", "youtube": "YouTube",
          "powerpoint": "PowerPoint", "excel": "Excel", "outlook": "Outlook", "zoom": "Zoom", "slack": "Slack",
          "windows": "Windows", "linux": "Linux", "python": "Python", "javascript": "JavaScript",
          "minecraft": "Minecraft", "discord": "Discord", "arduino": "Arduino", "matlab": "MATLAB"}

# ---------------------------------------------------------------------------
# Language detection for CATEGORY_MODES. The file name picks the category
# (coding_py.txt -> 'py'); the text you are typing picks which one is used.
# Add a coding_<lang>.txt for any key below (or an alias) and it works automatically.
# ---------------------------------------------------------------------------
LANG_ALIASES = {"python": "py", "javascript": "js", "csharp": "cs", "rust": "rs", "golang": "go", "c++": "cpp"}
LANG_SIGNS = {k: re.compile(v, re.M) for k, v in {
    "py":   r"^\s*(?:def |import |from \S+ import |elif |class \w+.*:\s*$|if __name__)|\bself\.|\bprint\(|\w:\s*$",
    "cpp":  r"#include|\bstd::|\bcout\b|\bcin\b|\bnullptr\b|\btemplate\s*<|\w+::\w+",
    "c":    r"#include\s*<std|\bprintf\(|\bscanf\(|\bmalloc\(|\btypedef\b|\bint main\(",
    "java": r"\bpublic (?:static |final )*(?:class|void|int|String)\b|System\.out|\bString\[\]|\bimport java\.",
    "js":   r"\bconsole\.log|\bfunction\b|\b(?:const|let|var) \w+\s*=|=>|\brequire\(|\bdocument\.",
    "cs":   r"\busing System|\bConsole\.Write|\bnamespace \w+|\bpublic \w+ \w+\(",
    "rs":   r"\bfn \w+\(|\blet mut\b|\bprintln!|\bimpl\b|\buse std::",
    "go":   r"\bfunc \w+\(|\bpackage \w+|\bfmt\.|:=",
}.items()}


def detect_language(sample, cats):
    """Best-matching category among `cats` for the code in `sample`, or None if nothing matches."""
    best, best_n = None, 0
    for cat in sorted(cats):
        pat = LANG_SIGNS.get(cat)
        n = sum(1 for _ in pat.finditer(sample)) if pat else 0
        if n > best_n:
            best, best_n = cat, n
    return best


# ---------------------------------------------------------------------------
# Tokenizer rules per mode kind.
#   code  : keeps case; member access is split (animals.append -> animals . append) so '.append' is
#           predicted after ANY variable, not just ones seen before
#   prose : lowercased words, keeps apostrophes (don't, I'm), punctuation marks are tokens
# ---------------------------------------------------------------------------
CODE_TOKEN_RE = re.compile(r'[a-zA-Z_][a-zA-Z0-9_]*|(?<=[a-zA-Z0-9_\)\]])\.')   # self.size -> self . size
CODE_PREFIX_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)$')

PROSE_TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)*|[,.!?:;]")
PROSE_PREFIX_RE = re.compile(r"([a-zA-Z][a-zA-Z']*)$")


def _clean(t):
    """Strip the trailing dot of a code token ('self.' -> 'self') but keep a lone '.' token."""
    return t.rstrip(".") or t


def looks_like_code(text):
    """A preset is treated as code if a noticeable share of its characters are code symbols."""
    symbols = sum(text.count(c) for c in "(){}[]=;<>")
    return symbols / max(len(text), 1) > 0.02


def discover_presets(folder=None):
    """Presets are the *.txt files beside this script whose name contains an underscore
    (README.txt has none, so it is ignored).
      email_.txt, email_more.txt   -> mode 'email'  (files of one mode are merged)
      coding_py.txt                -> mode 'coding', language 'py'  (key 'coding-py', for CATEGORY_MODES)
      coding_.txt                  -> generic coding text, merged into every coding language
    Returns {key: text}."""
    folder = Path(folder) if folder else BASE_DIR
    base, cats = {}, {}
    for path in sorted(folder.glob("*.txt")):
        mode, sep, cat = path.stem.partition("_")
        mode, cat = mode.strip(), cat.replace("_", "").strip().lower()
        if not sep or not mode:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        if cat and mode in CATEGORY_MODES:
            cat = LANG_ALIASES.get(cat, cat)
            cats.setdefault(mode, {})[cat] = cats.get(mode, {}).get(cat, "") + "\n" + text
        else:
            base[mode] = base.get(mode, "") + "\n" + text
    presets = dict(base)
    for mode, by_cat in cats.items():
        for cat, text in by_cat.items():
            presets[f"{mode}-{cat}"] = base.get(mode, "") + "\n" + text
    return presets


# ---------------------------------------------------------------------------
# One layer of n-gram statistics (unigram / bigram / trigram counts).
# Every count is stored as [score, step_when_last_updated] and decayed lazily,
# so an update is O(1) and nothing has to be re-scanned.
# ---------------------------------------------------------------------------
class NgramLayer:
    def __init__(self, decay):
        self.decay = decay           # 1.0 = never fades (used for the frozen preset layer)
        self.step = 0
        self.n_tokens = 0
        self.uni = {}                # token -> [score, step]
        self.uni_total = [0.0, 0]
        self.bi = {}                 # w1 -> {token: [score, step]}
        self.bi_total = {}           # w1 -> [score, step]
        self.tri = {}                # (w2, w1) -> {token: [score, step]}
        self.tri_total = {}
        self.prefix_index = {}       # lowercase prefix -> set(tokens)

    # --- decay helpers ---
    def _decayed(self, e):
        return e[0] * (self.decay ** (self.step - e[1]))

    def _bump_entry(self, e, boost):
        e[0] = e[0] * (self.decay ** (self.step - e[1])) + boost
        e[1] = self.step

    def _bump(self, table, key, boost):
        e = table.get(key)
        if e is None:
            table[key] = [boost, self.step]
        else:
            self._bump_entry(e, boost)

    def _index(self, token):
        low = token.lower()
        for i in range(1, min(len(low), MAX_PREFIX) + 1):
            self.prefix_index.setdefault(low[:i], set()).add(token)

    # --- learning ---
    def update(self, w_t, w_t1=None, w_t2=None, boost=1.0):
        w_t = _clean(w_t)               # strip trailing dots (user typed "self.")
        if not w_t:
            return
        self.step += 1
        self.n_tokens += 1

        self._bump(self.uni, w_t, boost)
        self._bump_entry(self.uni_total, boost)
        self._index(w_t)

        if w_t1:
            w_t1 = _clean(w_t1)
            self._bump(self.bi.setdefault(w_t1, {}), w_t, boost)
            self._bump(self.bi_total, w_t1, boost)
            if w_t2:
                ctx = (_clean(w_t2), w_t1)
                self._bump(self.tri.setdefault(ctx, {}), w_t, boost)
                self._bump(self.tri_total, ctx, boost)

    # --- probability ---
    def scorer(self, w_t1, w_t2):
        """Return f(token) -> P(token | w_t2, w_t1) for this layer, or None if the layer is empty.
        Orders whose context was never seen are dropped and the weights renormalized,
        so the result is a proper probability distribution."""
        total = self._decayed(self.uni_total)
        if total <= 1e-9:
            return None
        l1, l2, l3 = INTERP_WEIGHTS

        bi_d = self.bi.get(w_t1) if w_t1 else None
        bi_tot = self._decayed(self.bi_total[w_t1]) if bi_d else 0.0
        use_bi = bi_tot > 1e-9

        tri_key = (w_t2, w_t1) if (w_t1 and w_t2) else None
        tri_d = self.tri.get(tri_key) if tri_key else None
        tri_tot = self._decayed(self.tri_total[tri_key]) if tri_d else 0.0
        use_tri = tri_tot > 1e-9

        weight_sum = l1 + (l2 if use_bi else 0.0) + (l3 if use_tri else 0.0)

        def p(token):
            s = 0.0
            e = self.uni.get(token)
            if e is not None:
                s += l1 * self._decayed(e) / total
            if use_bi and token in bi_d:
                s += l2 * self._decayed(bi_d[token]) / bi_tot
            if use_tri and token in tri_d:
                s += l3 * self._decayed(tri_d[token]) / tri_tot
            return s / weight_sum

        return p

    # --- save / load ---
    def to_dict(self):
        def pack(table):
            return {w: [round(e[0], 4), e[1]] for w, e in table.items() if self._decayed(e) >= PRUNE_BELOW}

        bi = {c: t for c, t in ((c, pack(t)) for c, t in self.bi.items()) if t}
        tri = {" ".join(c): t for c, t in ((c, pack(t)) for c, t in self.tri.items()) if t}
        return {"version": 1, "step": self.step, "n_tokens": self.n_tokens,
                "uni": pack(self.uni), "bi": bi, "tri": tri}

    @classmethod
    def from_dict(cls, d, decay):
        if d.get("version") != 1:
            raise ValueError("unsupported memory file version")
        layer = cls(decay)
        layer.step = int(d["step"])
        layer.n_tokens = int(d["n_tokens"])

        def unpack(table):
            return {w: [float(e[0]), int(e[1])] for w, e in table.items()}

        for w, e in unpack(d["uni"]).items():
            layer.uni[w] = e
            layer._index(w)
        for c, t in d["bi"].items():
            layer.bi[c] = unpack(t)
        for c, t in d["tri"].items():
            a, b = c.split(" ")
            layer.tri[(a, b)] = unpack(t)

        # Totals are recomputed from the children, so they can never drift out of sync with them
        layer.uni_total = [sum(layer._decayed(e) for e in layer.uni.values()), layer.step]
        layer.bi_total = {c: [sum(layer._decayed(e) for e in t.values()), layer.step] for c, t in layer.bi.items()}
        layer.tri_total = {c: [sum(layer._decayed(e) for e in t.values()), layer.step] for c, t in layer.tri.items()}
        return layer


# ---------------------------------------------------------------------------
# Two layers per mode:
#   preset layer : built from the mode's .txt every launch, never changes while running (the prior)
#   user layer   : learned from your typing, decays slowly, saved to disk (your habits)
# P(w | context) = (1 - lam) * P_preset + lam * P_user,   lam = n / (n + PERSONAL_PRIOR)
# so a brand-new user gets the preset, and the more you type the more it follows you.
# ---------------------------------------------------------------------------
class AdaptivePredictor:
    def __init__(self):
        self.code_modes = set()
        self.preset = {}             # mode -> NgramLayer (frozen)
        self.user = {}               # mode -> NgramLayer (persisted)
        self.use_personal = True     # set False to get the frozen baseline (useful for comparisons)

    # --- tokenizing ---
    def is_code(self, k):
        return k is None or k in self.code_modes

    def prefix_re(self, k):
        return CODE_PREFIX_RE if self.is_code(k) else PROSE_PREFIX_RE

    def tokenize(self, text, k=None):
        if self.is_code(k):
            return CODE_TOKEN_RE.findall(text)
        return [t.lower() for t in PROSE_TOKEN_RE.findall(text)]

    # --- preset layer ---
    def set_preset(self, k, text):
        layer = NgramLayer(decay=1.0)
        tokens = self.tokenize(text, k)
        for i, w_t in enumerate(tokens):
            layer.update(w_t, tokens[i - 1] if i >= 1 else None, tokens[i - 2] if i >= 2 else None)
        self.preset[k] = layer

    # --- user layer ---
    def user_layer(self, k):
        if k not in self.user:
            self.user[k] = NgramLayer(USER_DECAY)
        return self.user[k]

    def learn(self, w_t, w_t1=None, w_t2=None, k="default", boost=1.0):
        self.user_layer(k).update(w_t, w_t1, w_t2, boost)

    def personal_weight(self, k):
        if not self.use_personal or k not in self.user:
            return 0.0
        n = self.user[k].n_tokens
        return n / (n + PERSONAL_PRIOR)

    # --- persistence ---
    @staticmethod
    def memory_path(k):
        return MEMORY_DIR / f"{k}.json"

    def save_user(self, k):
        layer = self.user.get(k)
        if layer is None:
            return
        MEMORY_DIR.mkdir(exist_ok=True)
        path = self.memory_path(k)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(layer.to_dict()), encoding="utf-8")
        os.replace(tmp, path)        # atomic: a crash mid-save can't corrupt the old file

    def load_user(self, k):
        """Returns True if loaded (or nothing to load), False if the file was unreadable and set aside."""
        path = self.memory_path(k)
        self.user[k] = NgramLayer(USER_DECAY)
        if not path.exists():
            return True
        try:
            self.user[k] = NgramLayer.from_dict(json.loads(path.read_text(encoding="utf-8")), USER_DECAY)
            return True
        except Exception:
            try:
                os.replace(path, Path(str(path) + ".bad"))
            except OSError:
                pass
            self.user[k] = NgramLayer(USER_DECAY)
            return False

    def forget_user(self, k):
        self.user[k] = NgramLayer(USER_DECAY)
        try:
            self.memory_path(k).unlink()
        except FileNotFoundError:
            pass

    # --- prediction ---
    @staticmethod
    def _mixer(pre, usr, lam, w_t1, w_t2):
        """Return score(token) blending preset and user layers for this context, or None if both are empty."""
        sp = pre.scorer(w_t1, w_t2) if pre is not None else None
        su = usr.scorer(w_t1, w_t2) if (usr is not None and lam > 0) else None
        if sp is None and su is None:
            return None

        def score(token):
            if sp is not None and su is not None:
                return (1.0 - lam) * sp(token) + lam * su(token)
            return sp(token) if sp is not None else su(token)

        return score

    def predict(self, prefix, history_tokens, k="default", top_n=4):
        w_t1 = _clean(history_tokens[-1]) if len(history_tokens) >= 1 else None
        w_t2 = _clean(history_tokens[-2]) if len(history_tokens) >= 2 else None

        pre = self.preset.get(k)
        usr = self.user.get(k) if self.use_personal else None
        layers = [l for l in (pre, usr) if l is not None]
        lam = self.personal_weight(k)
        own = prefix if self.is_code(k) else prefix.lower()   # never suggest exactly what is already typed

        # Punctuation (prose only): right after a finished word, offer the mark that usually follows it
        punct = []
        if prefix and not self.is_code(k) and any(own in l.uni for l in layers):
            ps = self._mixer(pre, usr, lam, own, w_t1)
            if ps:
                marks = sorted(((p, ps(p)) for p in PUNCT), key=lambda x: x[1], reverse=True)
                punct = [(p, s) for p, s in marks if s >= PUNCT_MIN][:1]

        # Candidates: known words that start with the typed prefix (or, with no prefix, words seen after w_t1)
        if prefix:
            low = prefix.lower()
            candidates = set()
            for layer in layers:
                candidates |= layer.prefix_index.get(low[:MAX_PREFIX], set())
            candidates = {c for c in candidates if c.lower().startswith(low)}
        elif w_t1:
            candidates = set()
            for layer in layers:
                candidates |= set(layer.bi.get(w_t1, ()))
        else:
            return []

        candidates.discard(own)
        score = self._mixer(pre, usr, lam, w_t1, w_t2)
        scored = []
        if candidates and score is not None:
            scored = [(t, score(t)) for t in candidates]
            scored = [(t, s) for t, s in scored if s > 0]
            total = sum(s for _, s in scored)
            if total > 0:
                # Normalized over the candidates => P(w | context, typed prefix), the quantity in the proposal's formula
                scored = sorted(((t, s / total) for t, s in scored), key=lambda x: x[1], reverse=True)
            else:
                scored = []
        return (punct + scored)[:top_n]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
class CodeEditorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Adaptive Auto-Complete")
        self.root.geometry("780x540")

        self.model = AdaptivePredictor()
        self.lang_k = tk.StringVar()
        self.learning = tk.BooleanVar(value=True)
        self.loaded_modes = set()       # preset keys, e.g. 'email', 'coding', 'coding-py'
        self.categories = {}            # mode -> {languages}, e.g. 'coding' -> {'py', 'cpp'}
        self.dirty = set()
        self.suggestions = []
        self.tooltip_visible = False
        self.last_learned_sig = None    # Prevents duplicate learning on repeated spaces/tabs
        self.skip_next_release = False  # Ctrl+Space's own key-release must not hide the tooltip

        top = tk.Frame(root, pady=6, padx=10, bg="#252526")
        top.pack(fill="x")
        tk.Label(top, text="Mode:", bg="#252526", fg="#cccccc", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.mode_box = ttk.Combobox(top, textvariable=self.lang_k, values=[], state="readonly", width=14)
        self.mode_box.pack(side="left", padx=8)
        self.mode_box.bind("<<ComboboxSelected>>", self.on_mode_changed)
        ttk.Button(top, text="Reload presets", command=self.load_presets).pack(side="left")
        ttk.Button(top, text="Forget this mode", command=self.forget_mode).pack(side="left", padx=6)
        ttk.Checkbutton(top, text="Learn from my typing", variable=self.learning).pack(side="left", padx=6)
        tk.Label(top, text="[Tab] Accept | [Ctrl+Space] Next-Word | [Esc] Dismiss", bg="#252526", fg="#888888").pack(side="right")

        self.status = tk.Label(root, text="", anchor="w", bg="#252526", fg="#888888", padx=10, pady=3)
        self.status.pack(side="bottom", fill="x")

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
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(AUTOSAVE_MS, self.autosave)

    # ----- presets / memory ------------------------------------------------
    def load_presets(self):
        """(Re)build every mode's preset layer from the .txt files beside the script.
        What you have learned (the user layer) is never touched by this."""
        for key, text in discover_presets().items():
            if looks_like_code(text):
                self.model.code_modes.add(key)
            else:
                self.model.code_modes.discard(key)
            self.model.set_preset(key, text)
            self.loaded_modes.add(key)

        if not self.loaded_modes:  # no usable .txt files found: still usable, learns from you only
            self.loaded_modes.add("default")

        self.categories = {}
        for key in self.loaded_modes:
            mode, _, cat = key.partition("-")
            if cat:
                self.categories.setdefault(mode, set()).add(cat)

        modes = sorted({key.partition("-")[0] for key in self.loaded_modes})
        self.mode_box["values"] = modes
        if self.lang_k.get() not in modes:
            self.lang_k.set(modes[0])
        self.update_status()

    def current_key(self):
        """The mode picked in the box, refined by the language detected in the text (coding -> coding-py)."""
        mode = self.lang_k.get()
        cats = self.categories.get(mode)
        key = mode
        if cats:
            lang = detect_language(self.text.get("1.0", tk.END)[-3000:], cats)
            if lang:
                key = f"{mode}-{lang}"
        if key not in self.model.user:
            self.model.load_user(key)
        return key

    def is_formal(self, k):
        return k.partition("-")[0] in FORMAL_MODES and not self.model.is_code(k)

    def on_mode_changed(self, event=None):
        self.hide_tooltip()
        self.last_learned_sig = None
        self.update_status()
        self.text.focus_set()

    def forget_mode(self):
        mode = self.lang_k.get()
        if messagebox.askyesno("Forget this mode",
                               f"Erase everything learned from your typing in '{mode}' mode?\n"
                               f"The preset text is kept."):
            for key in {mode} | {k for k in self.loaded_modes if k.partition("-")[0] == mode}:
                self.model.forget_user(key)
                self.dirty.discard(key)
            self.hide_tooltip()
            self.update_status()
            self.text.focus_set()

    def save_dirty(self):
        for k in list(self.dirty):
            try:
                self.model.save_user(k)
                self.dirty.discard(k)
            except OSError:
                pass  # retried on the next autosave

    def autosave(self):
        self.save_dirty()
        self.root.after(AUTOSAVE_MS, self.autosave)

    def on_close(self):
        self.save_dirty()
        self.root.destroy()

    def update_status(self):
        k = self.current_key()
        layer = self.model.user.get(k)
        n = layer.n_tokens if layer else 0
        w = self.model.personal_weight(k)
        self.status.config(text=f"'{k}': {n} words learned from you  |  following you {w:.0%}  |  "
                                f"saved in {MEMORY_DIR.name}/{k}.json")

    def learn(self, w_t, w_t1, w_t2, k, boost):
        if not self.learning.get():
            return
        self.model.learn(w_t, w_t1, w_t2, k=k, boost=boost)
        self.dirty.add(k)
        self.update_status()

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
        labels = [f"{tok} ({prob:.0%})" for tok, prob in suggestions]
        self.tooltip_label.config(text=" | ".join(labels) + "  [Tab]")
        self.tooltip.geometry(f"+{sx}+{sy}")
        self.tooltip.deiconify()
        self.tooltip_visible = True

    # ----- capitalization (formal modes) ----------------------------------
    def smart_case(self, word, start, k):
        """`word` as it should be written at text index `start`: I'm/don't fixes, brand names, and a capital
        at the start of a line or sentence or after Dear/Hi/Hello/Hey. Other modes are left untouched."""
        if not self.is_formal(k):
            return word
        low = word.lower()
        new = FIXES.get(low) or BRANDS.get(low) or word
        before = self.text.get(f"{start} - 80 chars", start)
        tail = before.rstrip(" \t")
        if not tail or tail[-1] in ".!?\n" or GREETING_RE.search(before):
            new = new[:1].upper() + new[1:]
        return new

    def autoformat(self, before, cursor, k):
        """Fix the word that was just finished (the char before the cursor is the delimiter just typed)."""
        if not self.is_formal(k):
            return False
        m = self.model.prefix_re(k).search(before[:-1])
        if not m:
            return False
        word = m.group(1)
        end = self.text.index(f"{cursor} - 1 chars")
        start = self.text.index(f"{end} - {len(word)} chars")
        new = self.smart_case(word, start, k)
        if new == word:
            return False
        self.text.delete(start, end)
        self.text.insert(start, new)
        return True

    # ----- context / events ------------------------------------------------
    def parse_context(self):
        cursor = self.text.index(tk.INSERT)
        text_before = self.text.get(f"{cursor} - 500 chars", cursor)
        k = self.current_key()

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

    def learn_finished(self, before, history, k):
        """Learn the word that was just finished, plus the punctuation mark that ended it (prose modes)."""
        prose = not self.model.is_code(k)
        n = len(history)
        punct = history[-1] in (PUNCT if prose else ".") and n >= 2   # word + the mark/dot that ended it
        last = n - 2 if punct else n - 1
        cursor = self.text.index(tk.INSERT)
        sig = (cursor, history[last])
        if last < 0 or sig == self.last_learned_sig:
            return
        for i in ([last, n - 1] if punct else [last]):
            self.learn(history[i], history[i - 1] if i >= 1 else None, history[i - 2] if i >= 2 else None, k, 1.0)
        self.last_learned_sig = sig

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
        k = self.current_key()
        typing = event.keysym not in ("BackSpace", "Delete")

        if prefix == "" and len(history) >= 1:
            # Learn a word only at the moment it is finished: the character just typed is a
            # delimiter AND the text before it ends in a word. Typing "hello, " therefore learns
            # "hello" (and ",") once at the comma, not again at the space.
            cursor = self.text.index(tk.INSERT)
            before = self.text.get(f"{cursor} - 50 chars", cursor)
            if typing and before and self.model.prefix_re(k).search(before[:-1]):
                if self.autoformat(before, cursor, k):      # e.g. "dear" -> "Dear", "im" -> "I'm"
                    prefix, history = self.parse_context()
                    before = self.text.get(f"{self.text.index(tk.INSERT)} - 50 chars", tk.INSERT)
                if history:
                    self.learn_finished(before, history, k)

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
        self.suggestions = self.model.predict(prefix, history, k=self.current_key())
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
        k = self.current_key()
        code = self.model.is_code(k)

        w_t1 = history[-1] if len(history) >= 1 else None
        w_t2 = history[-2] if len(history) >= 2 else None

        if not code and chosen in PUNCT:
            # A punctuation mark is appended to the finished word (nothing is replaced)
            if prefix:
                word = prefix.lower()
                self.learn(word, w_t1, w_t2, k, 1.0)
                self.learn(chosen, word, w_t1, k, 1.5)
            else:
                self.learn(chosen, w_t1, w_t2, k, 1.5)
                if self.text.get("insert-1c") in (" ", "\t"):   # "stop |" -> "stop,"
                    self.text.delete("insert-1c")
            self.text.insert(tk.INSERT, chosen)
            self.hide_tooltip()
            return "break"

        self.learn(chosen, w_t1, w_t2, k, 1.5)

        if not code:
            # Prose is stored lowercase; restore capitals (sentence start, names, I'm) where they belong
            start = self.text.index(f"insert-{len(prefix)}c")
            chosen = self.smart_case(chosen, start, k)
            if prefix[:1].isupper():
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