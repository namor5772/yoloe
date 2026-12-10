"""YOLOE Camera Analyser.

Press the big button: the app takes a photo with the laptop camera, asks YOLOE
to find the features you ticked, and shows the annotated photo in the viewer,
with a table of the objects found and the centre of each one's box.

Run it with:  .venv\\Scripts\\python.exe yoloe_app.py
or without a console: double-click run.bat, or the Desktop shortcut that
tools\\create_shortcut.py makes.
"""

from __future__ import annotations

import ctypes
import json
import queue
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

APP_TITLE = "YOLOE Camera Analyser"
APP_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = APP_DIR / "settings.json"
LOG_FILE = APP_DIR / "yoloe_app.log"
ICON_FILE = APP_DIR / "yoloe_app.ico"  # drawn by tools/make_icon.py
APP_ID = "YOLOE.CameraAnalyser"  # what Windows files the taskbar button under; the shortcut carries it too


def _ensure_streams() -> None:
    """Give the process somewhere to print when it has no console.

    Under pythonw.exe (run.bat) sys.stdout and sys.stderr are None, and the
    libraries below crash the moment they try to print a download progress bar.
    """
    if sys.stdout is None or sys.stderr is None:
        log = open(LOG_FILE, "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log


_ensure_streams()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageOps, ImageTk  # noqa: E402

import camera  # noqa: E402
import windows_shell  # noqa: E402
from detector import DEFAULT_MODEL_SIZE, MIN_CONFIDENCE, MODEL_SIZES, Analysis, Detector  # noqa: E402

VIEWER_BACKGROUND = "#1b1d21"
VIEWER_HINT = "#8b929c"
MAX_CONFIDENCE = 0.95
MAX_FEATURE_LENGTH = 40

# (name, ticked by default). Any text works as a feature: these are only a start.
DEFAULT_FEATURES = [
    ("person", True),
    ("face", False),
    ("glasses", True),
    ("hat", False),
    ("headphones", False),
    ("hand", False),
    ("cup", True),
    ("bottle", True),
    ("mobile phone", True),
    ("book", True),
    ("pen", False),
    ("laptop", False),
    ("keyboard", False),
    ("chair", True),
    ("plant", False),
    ("lamp", False),
    ("picture frame", False),
    ("window", False),
    ("door", False),
    ("clock", False),
    ("watch", False),
    ("backpack", False),
    ("cat", False),
    ("dog", False),
]


def default_features() -> list[dict]:
    return [{"name": name, "on": on} for name, on in DEFAULT_FEATURES]


def clean_feature_name(text: str) -> str:
    """Normalise what the user typed: lower case, single spaces, sensible length."""
    return " ".join(text.lower().split())[:MAX_FEATURE_LENGTH].strip()


def load_settings() -> dict:
    """Read settings.json, falling back to defaults for anything missing or malformed."""
    settings = {
        "features": default_features(),
        "mode": "selected",
        "confidence": 0.25,
        "model": DEFAULT_MODEL_SIZE,
        "camera": 0,
        "boxes": True,
        "masks": True,
        "labels": True,
        "centres": True,
    }
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return settings
    if not isinstance(saved, dict):
        return settings

    features, seen = [], set()
    for item in saved.get("features") or []:
        name = clean_feature_name(item.get("name", "")) if isinstance(item, dict) else ""
        if name and name not in seen:
            seen.add(name)
            features.append({"name": name, "on": bool(item.get("on"))})
    if features:
        settings["features"] = features
    if saved.get("mode") in ("selected", "everything"):
        settings["mode"] = saved["mode"]
    if saved.get("model") in MODEL_SIZES:
        settings["model"] = saved["model"]
    if isinstance(saved.get("confidence"), (int, float)):
        settings["confidence"] = min(MAX_CONFIDENCE, max(MIN_CONFIDENCE, float(saved["confidence"])))
    if isinstance(saved.get("camera"), int) and 0 <= saved["camera"] <= 9:
        settings["camera"] = saved["camera"]
    for key in ("boxes", "masks", "labels", "centres"):
        if isinstance(saved.get(key), bool):
            settings[key] = saved[key]
    return settings


def load_image(path: str) -> np.ndarray:
    """Read an image file as BGR. Pillow copes with non-ASCII paths and phone-photo rotation."""
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def _enable_dpi_awareness() -> None:
    """Stop Windows bitmap-stretching the window, so text and photos stay sharp on scaled displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


class FeatureChecklist(ttk.Frame):
    """A scrollable two-column grid of tick boxes, one per feature."""

    COLUMNS = 2

    def __init__(self, parent, features: list[dict], on_change, width: int, height: int) -> None:
        super().__init__(parent)
        self._on_change = on_change
        self._vars: dict[str, tk.BooleanVar] = {}
        self._enabled = True

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        background = ttk.Style().lookup("TFrame", "background") or "SystemButtonFace"
        self._canvas = tk.Canvas(
            self,
            width=width,
            height=height,
            background=background,
            highlightthickness=1,
            highlightbackground="#c4c4c4",
        )
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=scrollbar.set)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        self._inner = ttk.Frame(self._canvas, padding=4)
        self._window = self._canvas.create_window(0, 0, window=self._inner, anchor="nw")
        self._inner.bind("<Configure>", lambda _e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>", lambda e: self._canvas.itemconfigure(self._window, width=e.width))
        for widget in (self._canvas, self._inner):
            widget.bind("<MouseWheel>", self._on_wheel)

        self._menu = tk.Menu(self, tearoff=False)
        self.set_items(features)

    # -- reading ---------------------------------------------------------
    def items(self) -> list[dict]:
        return [{"name": name, "on": var.get()} for name, var in self._vars.items()]

    def selected(self) -> list[str]:
        return [name for name, var in self._vars.items() if var.get()]

    # -- changing --------------------------------------------------------
    def set_items(self, features: list[dict]) -> None:
        self._vars = {item["name"]: tk.BooleanVar(value=bool(item["on"])) for item in features}
        self._rebuild()

    def add(self, names: list[str]) -> list[str]:
        """Add features (ticked). A name that already exists is just ticked. Returns the new names."""
        added = []
        for name in names:
            if name in self._vars:
                self._vars[name].set(True)
            else:
                self._vars[name] = tk.BooleanVar(value=True)
                added.append(name)
        if added:
            self._rebuild()
            self._canvas.update_idletasks()
            self._canvas.yview_moveto(1.0)  # show the newcomers at the bottom
        return added

    def remove(self, name: str) -> None:
        if self._vars.pop(name, None) is not None:
            self._rebuild()
            self._on_change()

    def set_all(self, value: bool) -> None:
        for var in self._vars.values():
            var.set(value)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        for child in self._inner.winfo_children():
            child.state(["!disabled"] if enabled else ["disabled"])

    # -- internals -------------------------------------------------------
    def _rebuild(self) -> None:
        for child in self._inner.winfo_children():
            child.destroy()
        for column in range(self.COLUMNS):
            self._inner.columnconfigure(column, weight=1, uniform="feature")
        for i, (name, var) in enumerate(self._vars.items()):
            box = ttk.Checkbutton(self._inner, text=name, variable=var, command=self._on_change)
            box.grid(row=i // self.COLUMNS, column=i % self.COLUMNS, sticky="w", padx=(4, 8), pady=2)
            box.bind("<MouseWheel>", self._on_wheel)
            box.bind("<Button-3>", lambda event, n=name: self._show_menu(event, n))
            if not self._enabled:
                box.state(["disabled"])

    def _on_wheel(self, event) -> None:
        # Without this guard a list shorter than its box can be scrolled into empty space.
        if self._inner.winfo_reqheight() > self._canvas.winfo_height():
            self._canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _show_menu(self, event, name: str) -> None:
        if not self._enabled:
            return
        self._menu.delete(0, "end")
        self._menu.add_command(label=f"Remove “{name}”", command=lambda: self.remove(name))
        self._menu.tk_popup(event.x_root, event.y_root)


class App:
    """The main window: the photo and what was found in it on the left, the controls on the right."""

    def __init__(self) -> None:
        _enable_dpi_awareness()
        self.root = tk.Tk()
        self.root.withdraw()  # stay hidden until the window is built and Windows knows whose it is
        self.root.title(APP_TITLE)
        try:
            # The title-bar and Alt+Tab icon. `default=` also covers the dialogs this window opens.
            self.root.iconbitmap(default=str(ICON_FILE))
        except tk.TclError:
            pass  # no icon file, or not Windows: Tk's own icon will do
        self._identified_frame = 0
        # With DPI awareness on, Tk scales fonts by itself but not pixel sizes.
        self.scale = self.root.winfo_fpixels("1i") / 96.0

        self.settings = load_settings()
        self.detector = Detector(APP_DIR / "models")
        self.events: queue.Queue = queue.Queue()  # worker threads -> Tk thread
        self.busy = False  # a photo is being taken or analysed
        self.warming_up = False  # YOLOE is being loaded at start-up
        self.photo: np.ndarray | None = None  # the photo as taken (BGR)
        self.analysis: Analysis | None = None  # what YOLOE found in it
        self.analysed_request: tuple | None = None  # the request that produced self.analysis
        self.photo_is_dark = False
        self._tk_image: ImageTk.PhotoImage | None = None  # Tk drops images nobody references
        self._pending: dict[str, str] = {}  # see _later

        self._build_style()
        self._build_ui()
        self._place_window()
        self._on_mode_change(announce=False)
        self._on_display_change()
        self.root.update_idletasks()
        self._claim_taskbar_button()
        self.root.deiconify()
        self.root.bind("<Map>", lambda event: event.widget is self.root and self._claim_taskbar_button())

        self.root.bind("<F5>", lambda _e: self.take_photo())
        self.root.bind("<Control-o>", lambda _e: self.open_image())
        self.root.bind("<Control-s>", lambda _e: self.save_result())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.report_callback_exception = self._on_callback_error
        self.root.after(50, self._pump_events)
        self.root.after(300, self._warm_up)

    def _claim_taskbar_button(self) -> None:
        """Have the taskbar show this window as its own app, with its own icon, not as "Python"."""
        if sys.platform != "win32" or not ICON_FILE.exists():
            return
        try:
            # Tk's visible window sits inside a frame window that Windows owns: that is
            # the one the taskbar knows. Tk replaces it now and then (hence the <Map>
            # binding), and a new frame starts with no identity.
            frame = int(self.root.wm_frame(), 16)
            if frame == self._identified_frame:
                return
            pythonw = Path(sys.executable).with_name("pythonw.exe")
            program = pythonw if pythonw.exists() else Path(sys.executable)
            relaunch = f'"{program}" "{Path(__file__).resolve()}"'  # run if the button is pinned
            windows_shell.identify_window(frame, APP_ID, APP_TITLE, ICON_FILE, relaunch)
            self._identified_frame = frame
        except (OSError, ValueError, AttributeError):
            traceback.print_exc()  # cosmetic only: the app works without it

    def px(self, value: float) -> int:
        """Convert a size designed for 100 % display scaling into real pixels."""
        return int(round(value * self.scale))

    # ------------------------------------------------------------------
    # Building the window
    # ------------------------------------------------------------------
    def _build_style(self) -> None:
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family="Segoe UI", size=11)
        base = tkfont.nametofont("TkDefaultFont")
        self._big_font = base.copy()
        self._big_font.configure(size=16, weight="bold")

        style = ttk.Style(self.root)
        style.configure("TButton", padding=(self.px(8), self.px(6)))
        style.configure("Big.TButton", font=self._big_font, padding=(self.px(12), self.px(16)))
        # Treeview rows are a fixed pixel height: without this they clip text on scaled displays.
        style.configure("Treeview", rowheight=base.metrics("linespace") + self.px(8))
        style.configure("Hint.TLabel", foreground="#666666")

    def _build_ui(self) -> None:
        root, px = self.root, self.px
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        # Left: the photo, with what was found in it listed underneath. A landscape
        # photo leaves that strip of the window empty anyway.
        left = ttk.Frame(root)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(left, background=VIEWER_BACKGROUND, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._later("redraw", self._redraw))
        self._build_detections(left).grid(row=1, column=0, sticky="ew", padx=px(14), pady=px(12))

        # Right: the controls. The feature list takes whatever height is left over.
        side = ttk.Frame(root, padding=(0, px(14), px(14), px(14)))
        side.grid(row=0, column=1, sticky="ns")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(1, weight=1)
        self._build_actions(side).grid(row=0, column=0, sticky="ew")
        self._build_features(side).grid(row=1, column=0, sticky="nsew", pady=(px(14), 0))
        self._build_options(side).grid(row=2, column=0, sticky="ew", pady=(px(14), 0))

        ttk.Separator(root, orient="horizontal").grid(row=1, column=0, columnspan=2, sticky="ew")
        self._build_status(root).grid(row=2, column=0, columnspan=2, sticky="ew")

    def _build_actions(self, parent) -> ttk.Frame:
        px = self.px
        frame = ttk.Frame(parent)
        frame.columnconfigure((0, 1, 2), weight=1, uniform="actions")
        self.shoot_button = ttk.Button(
            frame, text="Take Photo & Analyse", style="Big.TButton", command=self.take_photo
        )
        self.shoot_button.grid(row=0, column=0, columnspan=3, sticky="ew")
        self.reanalyse_button = ttk.Button(frame, text="Re-analyse", command=self.reanalyse, state="disabled")
        self.open_button = ttk.Button(frame, text="Open Image…", command=self.open_image)
        self.save_button = ttk.Button(frame, text="Save Result…", command=self.save_result, state="disabled")
        for column, button in enumerate((self.reanalyse_button, self.open_button, self.save_button)):
            button.grid(row=1, column=column, sticky="ew", pady=(px(8), 0), padx=(0 if column == 0 else px(6), 0))
        return frame

    def _build_features(self, parent) -> ttk.LabelFrame:
        px = self.px
        frame = ttk.LabelFrame(parent, text="What to look for", padding=px(10))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(2, weight=1)

        self.mode_var = tk.StringVar(value=self.settings["mode"])
        ttk.Radiobutton(
            frame,
            text="Only the features ticked below",
            value="selected",
            variable=self.mode_var,
            command=self._on_mode_change,
        ).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(
            frame,
            text="Everything YOLOE can name by itself",
            value="everything",
            variable=self.mode_var,
            command=self._on_mode_change,
        ).grid(row=1, column=0, sticky="w", pady=(px(2), 0))

        self.checklist = FeatureChecklist(
            frame, self.settings["features"], on_change=self._on_request_change, width=px(390), height=px(340)
        )
        self.checklist.grid(row=2, column=0, sticky="nsew", pady=(px(8), 0))

        add_row = ttk.Frame(frame)
        add_row.grid(row=3, column=0, sticky="ew", pady=(px(8), 0))
        add_row.columnconfigure(1, weight=1)
        ttk.Label(add_row, text="Add your own:").grid(row=0, column=0, padx=(0, px(6)))
        self.new_feature_var = tk.StringVar()
        self.new_feature_entry = ttk.Entry(add_row, textvariable=self.new_feature_var)
        self.new_feature_entry.grid(row=0, column=1, sticky="ew")
        self.new_feature_entry.bind("<Return>", lambda _e: self._add_features())
        self.add_button = ttk.Button(add_row, text="Add", width=6, command=self._add_features)
        self.add_button.grid(row=0, column=2, padx=(px(6), 0))

        tools = ttk.Frame(frame)
        tools.grid(row=4, column=0, sticky="ew", pady=(px(8), 0))
        self.list_buttons = [
            ttk.Button(tools, text="Tick all", command=lambda: self._tick_all(True)),
            ttk.Button(tools, text="Untick all", command=lambda: self._tick_all(False)),
            ttk.Button(tools, text="Reset list", command=self._reset_features),
        ]
        for column, button in enumerate(self.list_buttons):
            button.grid(row=0, column=column, padx=(0 if column == 0 else px(6), 0))
        ttk.Label(frame, text="Right-click a feature to remove it from the list.", style="Hint.TLabel").grid(
            row=5, column=0, sticky="w", pady=(px(6), 0)
        )
        return frame

    def _build_options(self, parent) -> ttk.LabelFrame:
        px = self.px
        frame = ttk.LabelFrame(parent, text="Options", padding=px(10))
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Min. confidence").grid(row=0, column=0, sticky="w")
        self.confidence_var = tk.DoubleVar(value=self.settings["confidence"])
        ttk.Scale(
            frame,
            from_=MIN_CONFIDENCE,
            to=MAX_CONFIDENCE,
            variable=self.confidence_var,
            command=lambda _value: self._on_display_change(),
        ).grid(row=0, column=1, sticky="ew", padx=px(10))
        self.confidence_label = ttk.Label(frame, width=5, anchor="e")
        self.confidence_label.grid(row=0, column=2, sticky="e")

        show = ttk.Frame(frame)
        show.grid(row=1, column=0, columnspan=3, sticky="w", pady=(px(8), 0))
        ttk.Label(show, text="Show").grid(row=0, column=0, padx=(0, px(10)))
        self.boxes_var = tk.BooleanVar(value=self.settings["boxes"])
        self.masks_var = tk.BooleanVar(value=self.settings["masks"])
        self.labels_var = tk.BooleanVar(value=self.settings["labels"])
        self.centres_var = tk.BooleanVar(value=self.settings["centres"])
        toggles = (
            ("Boxes", self.boxes_var),
            ("Masks", self.masks_var),
            ("Labels", self.labels_var),
            ("Centres", self.centres_var),
        )
        self.show_checks = {}  # the things drawn on top of the photo
        for column, (text, var) in enumerate(toggles, start=1):
            check = ttk.Checkbutton(show, text=text, variable=var, command=self._on_display_change)
            check.grid(row=0, column=column, padx=(0, px(10)))
            self.show_checks[text] = check

        self.original_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frame,
            text="Original photo, with nothing drawn on it",
            variable=self.original_var,
            command=self._on_display_change,
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(px(6), 0))

        setup = ttk.Frame(frame)
        setup.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(px(10), 0))
        setup.columnconfigure(1, weight=1)
        ttk.Label(setup, text="Model").grid(row=0, column=0, padx=(0, px(8)))
        self.model_var = tk.StringVar(value=MODEL_SIZES[self.settings["model"]])
        self.model_box = ttk.Combobox(
            setup, textvariable=self.model_var, values=list(MODEL_SIZES.values()), state="readonly", width=24
        )
        self.model_box.grid(row=0, column=1, sticky="ew")
        self.model_box.bind("<<ComboboxSelected>>", lambda _e: self._on_request_change())
        ttk.Label(setup, text="Camera").grid(row=0, column=2, padx=(px(14), px(8)))
        self.camera_var = tk.IntVar(value=self.settings["camera"])
        ttk.Spinbox(setup, from_=0, to=9, textvariable=self.camera_var, width=3, state="readonly").grid(
            row=0, column=3
        )
        return frame

    def _build_detections(self, parent) -> ttk.LabelFrame:
        px = self.px
        frame = ttk.LabelFrame(parent, text="Detections", padding=px(10))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)

        header = ttk.Frame(frame)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.columnconfigure(0, weight=1)
        self.summary_var = tk.StringVar(value="No photo yet.")
        ttk.Label(header, textvariable=self.summary_var).grid(row=0, column=0, sticky="w")
        self.photo_size_var = tk.StringVar()  # says what the centre numbers are measured in
        ttk.Label(header, textvariable=self.photo_size_var, style="Hint.TLabel").grid(row=0, column=1, sticky="e")

        # One row per object. The tree column (#0) holds the number because it is the
        # only column that can carry an image: the colour swatch matching the object's
        # box. The number matches the one drawn beside the cross at the box's centre.
        self.table = ttk.Treeview(
            frame, columns=("feature", "confidence", "x", "y"), show="tree headings", height=5, selectmode="none"
        )
        self.table.heading("#0", text="No.", anchor="w")
        self.table.heading("feature", text="Feature", anchor="w")
        self.table.heading("confidence", text="Confidence")
        self.table.heading("x", text="Centre x")
        self.table.heading("y", text="Centre y")
        self.table.column("#0", anchor="w", width=px(86), stretch=False)
        self.table.column("feature", anchor="w", width=px(220), minwidth=px(90), stretch=True)
        self.table.column("confidence", anchor="center", width=px(110), stretch=False)
        self.table.column("x", anchor="center", width=px(100), stretch=False)
        self.table.column("y", anchor="center", width=px(100), stretch=False)
        self._swatches: dict[tuple, ImageTk.PhotoImage] = {}  # one per colour; Tk drops images nobody references
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.grid(row=1, column=0, sticky="nsew", pady=(px(6), 0))
        scrollbar.grid(row=1, column=1, sticky="ns", pady=(px(6), 0))
        return frame

    def _build_status(self, parent) -> ttk.Frame:
        px = self.px
        bar = ttk.Frame(parent, padding=(px(14), px(7)))
        bar.columnconfigure(0, weight=1)
        self.status_var = tk.StringVar(value="Starting…")
        ttk.Label(bar, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=px(200))
        self.progress.grid(row=0, column=1, padx=px(14))
        self.progress.grid_remove()
        self.info_var = tk.StringVar()
        ttk.Label(bar, textvariable=self.info_var, style="Hint.TLabel").grid(row=0, column=2, sticky="e")
        return bar

    def _place_window(self) -> None:
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width = min(int(screen_w * 0.86), self.px(1600))
        height = min(int(screen_h * 0.88), self.px(1040))
        x = (screen_w - width) // 2
        y = max(0, (screen_h - height) // 2 - self.px(24))
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(self.px(1000), self.px(680))

    # ------------------------------------------------------------------
    # What the user asked for
    # ------------------------------------------------------------------
    def _model_size(self) -> str:
        label = self.model_var.get()
        return next((size for size, text in MODEL_SIZES.items() if text == label), DEFAULT_MODEL_SIZE)

    def _current_request(self) -> tuple:
        """What an analysis started right now would look for: (model size, features or None)."""
        if self.mode_var.get() == "everything":
            return (self._model_size(), None)
        return (self._model_size(), tuple(self.checklist.selected()))

    def _on_mode_change(self, announce: bool = True) -> None:
        selecting = self.mode_var.get() == "selected"
        self.checklist.set_enabled(selecting)
        state = ["!disabled"] if selecting else ["disabled"]
        for widget in (self.new_feature_entry, self.add_button, *self.list_buttons):
            widget.state(state)
        if announce:
            self._on_request_change()

    def _on_request_change(self) -> None:
        """A tick box, the mode or the model changed: the photo on screen may now be out of date."""
        if self.busy or self.photo is None or self.analysis is None:
            return
        if self._current_request() != self.analysed_request:
            self._set_status("Changes not applied yet: press Re-analyse to apply them to this photo.")
        else:
            self._announce_result()

    def _add_features(self) -> None:
        names = [clean_feature_name(part) for part in self.new_feature_var.get().split(",")]
        names = list(dict.fromkeys(name for name in names if name))
        if not names:
            return
        self.checklist.add(names)
        self.new_feature_var.set("")
        self._on_request_change()

    def _tick_all(self, value: bool) -> None:
        self.checklist.set_all(value)
        self._on_request_change()

    def _reset_features(self) -> None:
        if messagebox.askyesno(
            APP_TITLE, "Replace the feature list with the original one?\n\nFeatures you added will be removed."
        ):
            self.checklist.set_items(default_features())
            self._on_request_change()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def take_photo(self) -> None:
        self._start_job("camera")

    def reanalyse(self) -> None:
        if self.photo is not None:
            self._start_job("current")

    def open_image(self) -> None:
        if self.busy:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Open an image to analyse",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            self._start_job("file", path)

    def save_result(self) -> None:
        image = self._image_to_show()
        if image is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save the picture shown in the viewer",
            initialfile=f"yoloe_{datetime.now():%Y%m%d_%H%M%S}.jpg",
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        )
        if not path:
            return
        try:
            Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(path, quality=95)
        except (OSError, ValueError) as exc:
            messagebox.showerror(APP_TITLE, f"Could not save the picture:\n\n{exc}", parent=self.root)
        else:
            self._set_status(f"Saved {path}")

    def _start_job(self, source: str, path: str | None = None) -> None:
        if self.busy:
            return
        request = self._current_request()
        if request[1] is not None and not request[1]:
            messagebox.showinfo(
                APP_TITLE,
                "Tick at least one feature to look for, or choose “Everything YOLOE can name by itself”.",
                parent=self.root,
            )
            return
        self._set_busy(True)
        self.original_var.set(False)
        threading.Thread(
            target=self._run_job,
            args=(source, path, self.photo, request, self.camera_var.get()),
            daemon=True,
        ).start()

    def _run_job(self, source: str, path: str | None, photo, request: tuple, camera_index: int) -> None:
        """Worker thread: never touches a widget, only posts events for the Tk thread."""
        try:
            if source == "camera":
                self._post("status", "Taking the photo…")
                photo = camera.capture_photo(camera_index)
                self._post("photo", photo)
            elif source == "file":
                self._post("status", "Opening the image…")
                photo = load_image(path)
                self._post("photo", photo)
            size, features = request
            analysis = self.detector.analyse(photo, features, size, on_status=lambda text: self._post("status", text))
            self._post("analysis", (analysis, request))
        except camera.CameraError as exc:
            self._post("error", ("The camera did not deliver a photo", str(exc)))
        except Exception as exc:  # noqa: BLE001 - anything else must reach the user, not vanish in a thread
            traceback.print_exc()
            self._post("error", ("Something went wrong", f"{type(exc).__name__}: {exc}"))
        finally:
            self._post("idle", None)

    def _warm_up(self) -> None:
        """Load YOLOE in the background at start-up so the first photo does not wait for it."""
        size, features = self._current_request()
        self.warming_up = True
        self._show_activity()

        def work() -> None:
            try:
                self.detector.prepare(features, size, on_status=lambda text: self._post("warmup", text))
                self._post("warmed", "Ready. Press “Take Photo & Analyse”.")
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self._post("warmed", f"YOLOE is not ready yet ({type(exc).__name__}: {exc})")

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # Events from worker threads
    # ------------------------------------------------------------------
    def _post(self, kind: str, payload) -> None:
        self.events.put((kind, payload))

    def _pump_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                getattr(self, f"_on_{kind}")(payload)
        except queue.Empty:
            pass
        self.root.after(50, self._pump_events)

    def _on_status(self, text: str) -> None:
        self._set_status(text)

    def _on_warmup(self, text: str) -> None:
        if not self.busy and self.photo is None:  # a running job's messages matter more
            self._set_status(text)

    def _on_warmed(self, text: str) -> None:
        self.warming_up = False
        self._on_warmup(text)
        self._update_info()
        self._show_activity()

    def _on_photo(self, photo: np.ndarray) -> None:
        self.photo = photo
        self.photo_is_dark = camera.is_dark(photo)
        self.analysis = None
        self.analysed_request = None
        self._redraw()
        self._update_table()

    def _on_analysis(self, payload: tuple) -> None:
        self.analysis, self.analysed_request = payload
        self._redraw()
        self._update_table()
        self._announce_result()
        self._update_info()

    def _on_error(self, payload: tuple) -> None:
        title, message = payload
        self._set_status(f"{title}.")
        messagebox.showerror(APP_TITLE, f"{title}.\n\n{message}", parent=self.root)

    def _on_idle(self, _payload) -> None:
        self._set_busy(False)

    def _on_callback_error(self, exc_type, exc, tb) -> None:
        traceback.print_exception(exc_type, exc, tb)
        messagebox.showerror(APP_TITLE, f"Something went wrong.\n\n{exc_type.__name__}: {exc}", parent=self.root)

    # ------------------------------------------------------------------
    # Showing things
    # ------------------------------------------------------------------
    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        for button in (self.shoot_button, self.open_button):
            button.state(["disabled"] if busy else ["!disabled"])
        has_photo = self.photo is not None and not busy
        for button in (self.reanalyse_button, self.save_button):
            button.state(["!disabled"] if has_photo else ["disabled"])
        self._show_activity()

    def _show_activity(self) -> None:
        """Run the progress bar in the status bar while anything is going on in the background."""
        if self.busy or self.warming_up:
            self.progress.grid()
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def _update_info(self) -> None:
        self.info_var.set(self.detector.description())

    def _confidence(self) -> float:
        return round(float(self.confidence_var.get()), 2)

    def _update_confidence_label(self) -> None:
        self.confidence_label.configure(text=f"{self._confidence():.0%}")

    def _on_display_change(self) -> None:
        """The slider or a Show box moved: redraw from the stored analysis, no new YOLOE run needed."""
        self._update_confidence_label()
        original = self.original_var.get()
        for name, check in self.show_checks.items():
            # Nothing is drawn on the original photo. And YOLOE's labels sit on the
            # boxes, so Labels only applies while Boxes is ticked.
            usable = not original and (name != "Labels" or self.boxes_var.get())
            check.state(["!disabled"] if usable else ["disabled"])
        self._later("refresh", self._refresh)

    def _refresh(self) -> None:
        self._redraw()
        self._update_table()
        if self.analysis is not None and not self.busy and self._current_request() == self.analysed_request:
            self._announce_result()

    def _later(self, name: str, action) -> None:
        """Run `action` shortly, once, however often this is asked for in the meantime.

        Dragging the slider or the window edge fires dozens of events a second;
        redrawing a full photo for each one would make the window stutter.
        """
        if name in self._pending:
            self.root.after_cancel(self._pending[name])

        def run() -> None:
            del self._pending[name]
            action()

        self._pending[name] = self.root.after(30, run)

    def _announce_result(self) -> None:
        if self.analysis is None:
            return
        count = self.analysis.count(self._confidence())
        things = "1 object" if count == 1 else f"{count} objects"
        hint = "  The photo is almost black: is the camera's privacy shutter closed?" if self.photo_is_dark else ""
        self._set_status(f"Found {things} in {self.analysis.seconds:.2f} s.{hint}")

    def _update_table(self) -> None:
        self.table.delete(*self.table.get_children())
        if self.photo is None:
            self.summary_var.set("No photo yet.")
            self.photo_size_var.set("")
            return
        height, width = self.photo.shape[:2]
        self.photo_size_var.set(f"Photo {width} × {height} pixels. Centres are measured from its top-left corner.")
        if self.analysis is None:
            self.summary_var.set("Analysing…")
            return

        shown = self.analysis.detections(self._confidence())
        for found in shown:
            self.table.insert(
                "",
                "end",
                text=f" {found.number}",
                image=self._swatch(found.colour),
                values=(found.feature, f"{found.confidence:.0%}", round(found.centre[0]), round(found.centre[1])),
            )
        if shown:
            things = "1 object" if len(shown) == 1 else f"{len(shown)} objects"
            # Counter keeps first-seen order, so the most confident feature comes first.
            counts = list(Counter(found.feature for found in shown).items())
            listing = ", ".join(f"{name} ×{count}" for name, count in counts[:8]) + (" …" if len(counts) > 8 else "")
            self.summary_var.set(f"{things} at {self._confidence():.0%} or better: {listing}")
        else:
            self.summary_var.set(f"Nothing found at {self._confidence():.0%} or better. Try a lower confidence.")

    def _swatch(self, colour: tuple[int, int, int]) -> ImageTk.PhotoImage:
        """A small square in a feature's box colour. The outline keeps pale colours visible on white."""
        if colour not in self._swatches:
            side = self.px(14)
            image = Image.new("RGB", (side, side), colour)
            ImageDraw.Draw(image).rectangle((0, 0, side - 1, side - 1), outline="#5a5a5a")
            self._swatches[colour] = ImageTk.PhotoImage(image)
        return self._swatches[colour]

    def _image_to_show(self) -> np.ndarray | None:
        if self.photo is None:
            return None
        if self.analysis is None or self.original_var.get():
            return self.photo
        return self.analysis.render(
            self._confidence(),
            boxes=self.boxes_var.get(),
            masks=self.masks_var.get(),
            labels=self.labels_var.get(),
            centres=self.centres_var.get(),
        )

    def _redraw(self) -> None:
        """Draw the current picture, scaled to fit, in the middle of the viewer."""
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 10 or height < 10:
            return
        image = self._image_to_show()
        if image is None:
            canvas.create_text(
                width // 2,
                height // 2,
                text="Press “Take Photo & Analyse”\nto photograph what the camera sees",
                fill=VIEWER_HINT,
                font=self._big_font,
                justify="center",
            )
            return
        margin = self.px(10)
        image_h, image_w = image.shape[:2]
        zoom = min((width - 2 * margin) / image_w, (height - 2 * margin) / image_h)
        new_size = (max(1, int(image_w * zoom)), max(1, int(image_h * zoom)))
        # INTER_AREA averages pixels when shrinking (no moiré); cubic is smoother when enlarging.
        method = cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC
        fitted = cv2.resize(image, new_size, interpolation=method)
        self._tk_image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)))
        canvas.create_image(width // 2, height // 2, image=self._tk_image, anchor="center")

    # ------------------------------------------------------------------
    # Closing
    # ------------------------------------------------------------------
    def _save_settings(self) -> None:
        settings = {
            "features": self.checklist.items(),
            "mode": self.mode_var.get(),
            "confidence": self._confidence(),
            "model": self._model_size(),
            "camera": self.camera_var.get(),
            "boxes": self.boxes_var.get(),
            "masks": self.masks_var.get(),
            "labels": self.labels_var.get(),
            "centres": self.centres_var.get(),
        }
        try:
            SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        except OSError:
            traceback.print_exc()

    def _on_close(self) -> None:
        self._save_settings()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    App().run()


if __name__ == "__main__":
    main()
