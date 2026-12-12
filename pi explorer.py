import multiprocessing as mp
import queue, re
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog

import numpy as np
import gmpy2
from gmpy2 import mpz


def compute_pi(n):
    """n decimal places: Chudnovsky + binary splitting."""
    c = mpz(640320) ** 3 // 24

    def split(a, b):
        if b - a == 1:
            k = mpz(a)
            p = (6*k - 5) * (2*k - 1) * (6*k - 1) if a else mpz(1)
            q = k**3 * c if a else mpz(1)
            t = p * (13591409 + 545140134*k)
            return p, q, -t if a % 2 else t
        m = (a + b) // 2
        p1, q1, t1 = split(a, m)
        p2, q2, t2 = split(m, b)
        return p1*p2, q1*q2, t1*q2 + p1*t2

    prec = n + 10
    _, q, t = split(0, int(n / 14.18) + 2)
    root = gmpy2.isqrt(10005 * mpz(10) ** (2 * prec))
    return (426880 * root * q // t).digits()[1:n + 1]


def worker(n, out):
    try:
        out.put(("ok", compute_pi(n)))
    except Exception as e:
        out.put(("err", repr(e)))


COLORS = np.array([
    (17, 17, 17), (230, 25, 75), (245, 130, 49), (255, 225, 25), (60, 180, 75),
    (66, 212, 244), (67, 99, 216), (145, 30, 180), (240, 50, 230), (255, 255, 255)
], dtype=np.uint8)


BG, PANEL, FIELD = "#111827", "#1b2436", "#26324a"
FG, MUTED, ACCENT = "#e8edf7", "#8d9ab5", "#ffb020"
MAX_WIDTH = 4096  # anything wider than the screen is not visible anyway


class App:
    def __init__(self, root):
        self.root = root
        root.title("π Explorer")
        root.configure(bg=BG)
        self.digits, self.arr = "", np.empty(0, np.uint8)
        self.letters, self.letter_pos = "", np.empty(0, np.int64)
        self.start, self.mark, self.proc = 0, np.empty(0, np.int64), None
        self.job = self.image = None
        self.pattern = np.zeros((6, 6), np.uint8)
        self.style()

        top = ttk.Frame(root, style="Panel.TFrame", padding=(20, 12)); top.pack(fill="x")
        ttk.Label(top, text="π Explorer", style="Title.TLabel").pack(side="left", padx=(0, 28))
        ttk.Label(top, text="Digits", style="Panel.TLabel").pack(side="left")
        self.n = tk.StringVar(value="100000")
        box = ttk.Combobox(top, textvariable=self.n, width=12, font=self.ui,
                           values=[10000, 100000, 1000000, 10000000, 50000000])
        box.pack(side="left", padx=8)
        box.bind("<Return>", lambda e: self.compute())
        self.go = ttk.Button(top, text="Compute π", style="Accent.TButton", command=self.toggle)
        self.go.pack(side="left")
        ttk.Button(top, text="Open .txt", command=self.open_file).pack(side="left", padx=8)
        ttk.Button(top, text="Analyze", command=self.analyze).pack(side="left")
        self.bar = ttk.Progressbar(top, mode="indeterminate", length=160)

        tools = ttk.Frame(root, padding=(20, 12)); tools.pack(fill="x")
        self.mode = tk.IntVar(value=0)
        for i, name in enumerate(["Digits", "Letters", "Colors", "Pixels"]):
            ttk.Radiobutton(tools, text=name, value=i, variable=self.mode, style="Tab.TRadiobutton",
                            command=self.reset_view).pack(side="left", padx=(0, 2))
        ttk.Label(tools, text="Width").pack(side="left", padx=(20, 8))
        self.width = tk.StringVar(value="128")
        self.shown = "128"
        spin = ttk.Spinbox(tools, from_=6, to=MAX_WIDTH, textvariable=self.width,
                           width=6, font=self.ui, command=self.reset_view)
        spin.pack(side="left")
        spin.bind("<Return>", lambda e: self.reset_view())
        self.make_search(root)

        nav = ttk.Frame(root, padding=(20, 10)); nav.pack(side="bottom", fill="x")
        ttk.Button(nav, text="Back", command=lambda: self.page(-1)).pack(side="left")
        ttk.Button(nav, text="Next", command=lambda: self.page(1)).pack(side="left", padx=8)
        self.status = tk.StringVar(value="Compute π or open a file.")
        ttk.Label(nav, textvariable=self.status, style="Muted.TLabel",
                  wraplength=700).pack(side="left", padx=12)

        view = ttk.Frame(root, width=780, height=200)
        view.pack(fill="both", expand=True, padx=20)
        view.pack_propagate(False)
        self.text = tk.Text(view, font=self.mono, wrap="none", state="disabled", bg=PANEL,
                            fg=FG, relief="flat", highlightthickness=0, padx=12, pady=12)
        self.text.tag_config("hit", background=ACCENT, foreground=BG)
        self.canvas = tk.Canvas(view, bg=PANEL, highlightthickness=0)

        self.full_screen()
        self.reset_view()
        view.bind("<Configure>", lambda e: self.draw())

    def style(self):
        have = set(tkfont.families(self.root))
        pick = lambda *names: next((f for f in names if f in have), names[-1])
        sans = pick("Segoe UI", "Helvetica Neue", "Noto Sans", "DejaVu Sans")
        self.ui = (sans, 11)
        self.mono = (pick("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Courier"), 14)
        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, font=self.ui, borderwidth=0,
                     bordercolor=FIELD, lightcolor=FIELD, darkcolor=FIELD, focuscolor=ACCENT,
                     troughcolor=FIELD, fieldbackground=FIELD, insertcolor=FG, arrowcolor=FG)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("Panel.TLabel", background=PANEL)
        st.configure("Title.TLabel", background=PANEL, font=(sans, 18, "bold"))
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("TButton", background=FIELD, padding=(14, 7))
        st.map("TButton", background=[("active", "#344363")])
        st.configure("Accent.TButton", background=ACCENT, foreground=BG)
        st.map("Accent.TButton", background=[("active", "#ffc451")])
        for name in ("TEntry", "TCombobox", "TSpinbox"):
            st.configure(name, padding=6)
        st.map("TCombobox", fieldbackground=[("readonly", FIELD)])
        st.configure("TProgressbar", background=ACCENT)
        # mode switch without radio circles
        st.layout("Tab.TRadiobutton", [("Radiobutton.padding", {"sticky": "nswe", "children": [
            ("Radiobutton.label", {"sticky": "nswe"})]})])
        st.configure("Tab.TRadiobutton", padding=(14, 7), foreground=MUTED)
        st.map("Tab.TRadiobutton", background=[("selected", FIELD), ("active", PANEL)],
               foreground=[("selected", ACCENT)])
        self.root.option_add("*TCombobox*Listbox.background", FIELD)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)

    def full_screen(self):
        self.root.minsize(1000, 600)
        try:
            self.root.state("zoomed")                  # Windows, macOS
        except tk.TclError:
            self.root.attributes("-zoomed", True)      # Linux
        self.root.bind("<F11>", lambda e: self.root.attributes(
            "-fullscreen", not self.root.attributes("-fullscreen")))
        self.root.bind("<Escape>", lambda e: self.root.attributes("-fullscreen", False))

    # ---------- data ----------
    def toggle(self):
        if not self.proc:
            return self.compute()
        self.root.after_cancel(self.job)
        self.proc.terminate()
        self.finish()
        self.status.set("Computation cancelled.")

    def finish(self):
        self.proc.join()
        self.proc = None
        self.bar.stop(); self.bar.pack_forget()
        self.go.config(text="Compute π")

    def compute(self):
        if self.proc:
            return
        try:
            n = int(self.n.get())
            if n < 1:
                raise ValueError
        except ValueError:
            return self.status.set("Enter a positive integer.")
        self.go.config(text="Cancel")
        self.bar.pack(side="right"); self.bar.start(12)
        self.status.set("Computing…")
        self.out = mp.Queue()
        self.proc = mp.Process(target=worker, args=(n, self.out), daemon=True)
        self.proc.start()
        self.job = self.root.after(100, self.poll)

    def poll(self):
        try:
            kind, value = self.out.get_nowait()
        except queue.Empty:
            if self.proc.is_alive():
                self.job = self.root.after(100, self.poll)
                return
            try:
                kind, value = self.out.get(timeout=1)
            except queue.Empty:
                kind, value = "err", "the process ended without a result"
        self.finish()
        if kind == "err":
            return self.status.set("Error: " + value)
        ok = value.startswith("14159265358979323846"[:len(value)])
        if len(value) >= 767:
            ok = ok and value.find("999999") + 1 == 762
        self.load(value, f"Done: {len(value)} digits. Check "
                         f"{'passed' if ok else 'FAILED'}.")

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("Text", "*.txt")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8-sig", errors="ignore") as f:
                text = re.sub(r"^\s*3(?:\s*[.,]|\s*(?=14159))", "", f.read())
        except (OSError, MemoryError) as e:
            return self.status.set(f"Could not open: {e}")
        s = re.sub(r"[^0-9]", "", text)
        if not s:
            return self.status.set("The file contains no digits.")
        self.load(s, f"Loaded {len(s)} digits. Positions start at 1.")

    def load(self, s, message):
        self.digits = s
        self.arr = np.frombuffer(s.encode("ascii"), np.uint8) - 48
        pairs = self.arr[:len(s) // 2 * 2].reshape(-1, 2)
        values = pairs[:, 0] * 10 + pairs[:, 1]
        keep = values < 78
        self.letters = (values[keep] % 26 + 65).astype(np.uint8).tobytes().decode()
        self.letter_pos = np.nonzero(keep)[0] * 2
        if not self.letters:
            message += " No letters: no pairs from 00 to 77."
        self.status.set(message)
        self.reset_view()

    def get_width(self):
        try:
            w = min(MAX_WIDTH, max(6, int(self.width.get())))
        except ValueError:
            w = 128
        self.width.set(str(w))
        return w

    def layout(self):
        view = self.text.master
        W, H = max(view.winfo_width(), 780), max(view.winfo_height(), 200)
        if self.mode.get() < 2:
            font = tkfont.Font(font=self.mono)
            cols = (W - 24) // font.measure("0")
            rows = (H - 24) // font.metrics("linespace")
            return cols - self.indent(), rows, 1
        w = self.get_width()
        scale = max(1, W // w)
        return w, max(6, H // scale), scale

    def indent(self):
        # в режиме цифр оставляем 2 знакоместа под "3."
        return 2 if self.mode.get() == 0 and self.digits.startswith("14159265"[:len(self.digits)]) else 0

    def source(self):
        return self.letters if self.mode.get() == 1 else self.digits

    def reset_view(self):
        self.start, self.mark = 0, np.empty(0, np.int64)
        for i, panel in enumerate(self.panels):
            if i == self.mode.get():
                panel.pack(fill="x")
            else:
                panel.pack_forget()
        if self.mode.get() == 2:
            self.chosen.pack(fill="x", pady=(8, 0))
            self.show_query()
        else:
            self.chosen.pack_forget()
        self.root.update_idletasks()
        self.draw()

    def draw(self):
        cols, rows, scale = self.layout()
        self.shown = self.width.get()
        end = min(self.start + cols * rows, len(self.source()))
        hits = self.mark[(self.mark >= self.start) & (self.mark < end)] - self.start
        if self.mode.get() < 2:
            self.canvas.pack_forget()
            self.text.pack(fill="both", expand=True)
            chunk = self.source()[self.start:end]
            self.text.config(state="normal")
            self.text.delete("1.0", "end")
            pad = self.indent()
            lines = [" " * pad + chunk[i:i + cols] for i in range(0, len(chunk), cols)]
            if pad and lines and self.start == 0:
                lines[0] = "3." + lines[0][pad:]
            self.text.insert("1.0", "\n".join(lines))
            for i in hits:
                r, c = divmod(int(i), cols)
                self.text.tag_add("hit", f"{r + 1}.{c + pad}")
            self.text.config(state="disabled")
            return
        self.text.pack_forget()
        self.canvas.pack(fill="both", expand=True)
        self.canvas.delete("all")
        part = self.arr[self.start:end]
        if not part.size:
            return
        rgb = np.zeros((cols * rows, 3), np.uint8)
        if self.mode.get() == 2:
            rgb[:part.size] = COLORS[part]
        else:
            rgb[:part.size] = ((part >= 5) * 255)[:, None]
        if hits.size:
            found = rgb[hits].copy()
            rgb //= 4
            rgb[hits] = found
        big = rgb.reshape(rows, cols, 3).repeat(scale, 0).repeat(scale, 1)
        header = f"P6 {cols * scale} {rows * scale} 255\n".encode()
        self.image = tk.PhotoImage(data=header + big.tobytes(), format="PPM")
        self.canvas.create_image(0, 0, image=self.image, anchor="nw")
        lines = {}
        for i in hits:
            r, c = divmod(int(i), cols)
            lines.setdefault(0 if self.mode.get() == 3 else r, []).append(c)
        for r, cs in lines.items():
            x1, y1 = min(cs) * scale - 3, r * scale - 3
            x2, y2 = (max(cs) + 1) * scale + 2, (r + 1) * scale + 2
            if self.mode.get() == 3:  # one frame around the whole 6×6 square
                y1, y2 = int(hits.min()) // cols * scale - 3, (int(hits.max()) // cols + 1) * scale + 2
            outline = ACCENT if self.mode.get() == 3 else "white"
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=outline, width=2)

    def page(self, direction):
        if self.mode.get() >= 2 and self.width.get() != self.shown:
            return self.reset_view()
        cols, rows, _ = self.layout()
        new = max(0, self.start + direction * cols * rows)
        if new != self.start and new < len(self.source()):
            self.start = new
            self.draw()

    def jump(self, mark):
        cols, rows, _ = self.layout()
        self.mark = mark
        self.start = max(0, (int(mark[0]) // cols - rows // 2) * cols)
        self.draw()

    # ---------- analysis ----------
    def analyze(self):
        a = self.arr
        if a.size < 2:
            return self.status.set("Load or compute digits first.")
        counts = np.bincount(a, minlength=10)
        expected = a.size / 10
        chi2 = float(((counts - expected) ** 2 / expected).sum())
        starts = np.r_[0, np.flatnonzero(np.diff(a)) + 1]
        lengths = np.diff(np.r_[starts, a.size])
        k = int(lengths.argmax())
        pairs = np.bincount(a[:-1] * 10 + a[1:], minlength=100)

        lines = [f"Digits analyzed: {a.size:,}", "", "Digit     Count   Share"]
        for d, c in enumerate(counts):
            bar = "█" * round(20 * c / counts.max())
            lines.append(f"  {d}  {c:>10,}  {100 * c / a.size:6.3f}%  {bar}")
        verdict = ("consistent with uniform digits" if chi2 < 16.92
                   else "unusual for uniform digits")
        lines += ["", f"Chi-square: {chi2:.2f} ({verdict}, 5% limit 16.92)",
                  f"Longest run: digit {a[starts[k]]} repeated {lengths[k]} times, "
                  f"position {starts[k] + 1:,}",
                  f"Most common pair: {pairs.argmax():02d} ({pairs.max():,} times)",
                  f"Least common pair: {pairs.argmin():02d} ({pairs.min():,} times)"]

        win = tk.Toplevel(self.root)
        win.title("Analysis")
        win.configure(bg=BG, padx=16, pady=16)
        text = tk.Text(win, width=64, height=len(lines), font=self.mono, bg=PANEL, fg=FG,
                       relief="flat", padx=12, pady=12)
        text.insert("1.0", "\n".join(lines))
        text.config(state="disabled")
        text.pack(fill="both", expand=True)

    # ---------- search: each mode has its own ----------
    def make_search(self, root):
        holder = ttk.Frame(root, padding=(20, 0, 20, 10)); holder.pack(fill="x")
        self.panels = [ttk.Frame(holder) for _ in range(4)]
        digits, letters, colors, pixels = self.panels
        self.queries = [tk.StringVar(), tk.StringVar()]
        for panel, var, label in ((digits, self.queries[0], "Find digits"),
                                  (letters, self.queries[1], "Find letters (A–Z)")):
            ttk.Label(panel, text=label).pack(side="left", padx=(0, 8))
            entry = ttk.Entry(panel, textvariable=var, width=28, font=self.ui)
            entry.pack(side="left")
            entry.bind("<Return>", lambda e: self.search())
            ttk.Button(panel, text="Find", command=self.search).pack(side="left", padx=8)

        self.color_query = []
        ttk.Label(colors, text="Click colors:").pack(side="left", padx=(0, 8))
        for d, rgb in enumerate(COLORS):
            sw = tk.Canvas(colors, width=28, height=28, highlightthickness=0, cursor="hand2",
                           bg="#%02x%02x%02x" % tuple(rgb))
            sw.pack(side="left", padx=1)
            sw.create_text(14, 14, text=str(d), font=self.ui,
                           fill="white" if d in (0, 1, 6, 7, 8) else "black")
            sw.bind("<Button-1>", lambda e, d=d: self.add_color(d))
        self.chosen = tk.Canvas(holder, height=40, bg=PANEL, highlightthickness=0)
        ttk.Button(colors, text="Find", command=self.search).pack(side="left")
        ttk.Button(colors, text="Erase", command=lambda: self.add_color(None)).pack(side="left", padx=8)

        ttk.Label(pixels, text="Draw 6×6\n(click: white / black)").pack(side="left", padx=(0, 12))
        grid = tk.Canvas(pixels, width=121, height=121, bg=MUTED, highlightthickness=0, cursor="hand2")
        grid.pack(side="left")

        def paint():
            grid.delete("all")
            for (r, c), v in np.ndenumerate(self.pattern):
                grid.create_rectangle(c*20 + 1, r*20 + 1, c*20 + 20, r*20 + 20,
                                      fill="white" if v else "black", width=0)

        def click(e):
            r, c = e.y // 20, e.x // 20
            if 0 <= r < 6 and 0 <= c < 6:
                self.pattern[r, c] ^= 1
                paint()

        def fill(v):
            self.pattern[:] = v
            paint()

        grid.bind("<Button-1>", click)
        paint()
        ttk.Button(pixels, text="Find pattern", style="Accent.TButton",
                   command=self.find_shape).pack(side="left", padx=12)
        ttk.Button(pixels, text="All white", command=lambda: fill(1)).pack(side="left")
        ttk.Button(pixels, text="Clear", command=lambda: fill(0)).pack(side="left", padx=8)

    def add_color(self, digit):
        if digit is None:
            self.color_query.clear()
        elif len(self.color_query) < 16:
            self.color_query.append(digit)
        self.show_query()

    def show_query(self):
        self.chosen.delete("all")
        if not self.color_query:
            self.chosen.create_text(10, 20, anchor="w", fill=MUTED, font=self.ui,
                                    text="Searching for: nothing yet. Click the colors above.")
            return
        self.chosen.create_text(10, 20, anchor="w", fill=FG, font=self.ui, text="Searching for:")
        for i, d in enumerate(self.color_query):
            x = 140 + i*34
            self.chosen.create_rectangle(x, 5, x + 30, 35, outline=FG,
                                         fill="#%02x%02x%02x" % tuple(COLORS[d]))
            self.chosen.create_text(x + 15, 20, text=str(d), font=self.ui,
                                    fill="white" if d in (0, 1, 6, 7, 8) else "black")

    def search(self):
        mode = self.mode.get()
        if not self.digits:
            return self.status.set("Load or compute digits first.")
        if mode == 2:
            q = "".join(map(str, self.color_query))
            pattern = r"[0-9]+"
        else:
            q = self.queries[mode].get().replace(" ", "").upper()
            pattern = r"[A-Z]+" if mode == 1 else r"[0-9]+"
        if not re.fullmatch(pattern, q):
            return self.status.set(["Enter digits.", "Enter Latin letters.",
                                    "Choose at least one color."][mode])
        src = self.source()
        first = src.find(q)
        if first < 0:
            self.reset_view()
            return self.status.set("Not found.")
        count = sum(1 for _ in re.finditer(f"(?={q})", src))
        self.jump(np.arange(first, first + len(q)))
        where = f"position {first + 1}"
        if mode == 1:
            where = f"letter {first + 1} (digit {self.letter_pos[first] + 1})"
        self.status.set(f"Found: {where}. Total matches: {count}.")

    def find_shape(self):
        if not self.digits:
            return self.status.set("Load or compute digits first.")
        w = self.get_width()
        h = self.arr.size // w
        if h < 6:
            return self.status.set("Not enough digits.")
        img = (self.arr[:h * w] >= 5).astype(np.uint8).reshape(h, w)
        diff = np.zeros((h - 5, w - 5), np.uint8)
        for r in range(6):
            for c in range(6):
                diff += img[r:h - 5 + r, c:w - 5 + c] ^ self.pattern[r, c]
        best = int(diff.min())
        row, col = divmod(int(diff.argmin()), w - 5)
        at = row * w + col
        self.mode.set(3)
        self.jump((at + np.arange(6)[:, None] * w + np.arange(6)).ravel())
        self.status.set(
            f"{'Closest match' if best else 'Exact match'}: position {at + 1}, "
            f"{36 - best}/36 cells match, places like this: {int((diff == best).sum())}.")


if __name__ == "__main__":
    mp.freeze_support()
    window = tk.Tk()
    App(window)
    window.mainloop()
