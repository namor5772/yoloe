# CLAUDE.md

Notes for working on this repository. `README.md` is the user-facing description; keep
both up to date when features or scripts change.

## What this is

A Tkinter desktop app for Windows. One button takes a photo with the laptop camera,
YOLOE (Ultralytics YOLOE-26, open-vocabulary detection and segmentation) looks for the
features the user ticked, and the annotated photo is shown in a viewer. A table under it
lists every object found, numbered to match a cross drawn at the centre of its box, with
that centre's position in pixels.

## Commands

```powershell
.venv\Scripts\python.exe yoloe_app.py                     # run with a console
run.bat                                                   # run without one (pythonw)
.venv\Scripts\python.exe tests\smoke_test.py              # end-to-end test, uses the real camera
.venv\Scripts\python.exe tests\smoke_test.py --no-camera  # same, without the camera steps
.venv\Scripts\python.exe tools\create_shortcut.py         # (re)create the Desktop shortcut
.venv\Scripts\python.exe tools\make_icon.py               # redraw yoloe_app.ico after editing the design
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The environment is Python 3.12 in `.venv` with CPU-only PyTorch. Developed against
`ultralytics 8.4.231`, `torch 2.15`, `opencv-python 5.1`, `pillow 13.0`, `numpy 2.5`.

Always run the smoke test after changing the app. It opens the real window, operates it
for about 20 seconds and prints PASS or FAIL per check; exit code 0 means all passed. It
redirects `SETTINGS_FILE` to a temp folder, so it never touches the user's settings.

## Layout

| File | Role |
| --- | --- |
| `yoloe_app.py` | `App` (the window) and `FeatureChecklist` (scrollable tick boxes). Entry point. |
| `detector.py` | `Detector` (loads models, sets prompts, runs YOLOE), `Analysis` (one photo's detections, redrawable) and `Detection` (one object: number, feature, confidence, box centre, colour). |
| `camera.py` | `capture_photo()`, one frame via OpenCV, with a watchdog thread. |
| `windows_shell.py` | COM through ctypes: `identify_window()` (taskbar identity) and `create_shortcut()` (.lnk files). |
| `yoloe_app.ico` | The icon, committed. Never edit it by hand: change `tools/make_icon.py` and re-run it. |
| `tools/make_icon.py` | Draws the icon with Pillow, each size separately so thin lines survive at 16 px. |
| `tools/create_shortcut.py` | Writes the Desktop shortcut for this checkout. |
| `run.bat` | Starts the app with `pythonw.exe`, so there is no console. |
| `tests/smoke_test.py` | Scripted end-to-end run of the real app. |
| `requirements.txt` | Direct dependencies. `clip` comes from Git, so pip needs Git on the PATH. |

Runtime files, all ignored by git: `models/` (downloaded weights), `settings.json`
(the user's list and options), `yoloe_app.log` (output when run without a console).

The Desktop shortcut is not in the repository: a `.lnk` holds full paths and belongs to
one PC. Ask Windows for the Desktop folder (`windows_shell.desktop_folder()`); on this
PC OneDrive has moved it, so `%USERPROFILE%\Desktop` is the wrong place.

## Rules that keep it working

- **Only the Tk thread touches widgets.** Camera and YOLOE work runs in worker threads
  that call `App._post(kind, payload)`; `_pump_events` dispatches to `_on_<kind>` on the
  Tk thread every 50 ms. A new kind of event needs a matching `_on_<kind>` method.
- **Pixel sizes go through `App.px()`.** The process is DPI-aware so photos and text stay
  sharp; Tk then scales fonts itself but not pixel values. A bare `width=400` is too small
  on a 150 % display.
- **`_ensure_streams()` must run before `cv2`, `torch` or `ultralytics` are imported.**
  Under `pythonw.exe` `sys.stdout` is `None` and those libraries crash when they print.
- **`ultralytics` is imported lazily, inside `Detector._model_for`**, on a worker thread.
  It takes about three seconds; importing it at the top of a module would delay the window.
- **YOLOE always runs at `MIN_CONFIDENCE` (5 %).** `Analysis` keeps every detection and
  the slider filters them. Do not pass the slider value to `predict()`: the slider would
  then need a new run for every move.
- **Objects are numbered once per analysis, by confidence over every stored detection.**
  `Analysis.detections(confidence)` is therefore always the first N of one fixed list,
  and an object keeps its number while the slider moves. Do not number per view: the
  cross on the photo and the table row would stop agreeing with what the user saw a
  moment ago.
- **Box centres are `boxes.xywh[:, :2]`**: photo pixels, origin top-left, y downwards.
  They are not screen positions; `_redraw` scales the photo to fit the viewer.
  `Analysis._mark_centres` draws on the array `Results.plot()` returns, which is a fresh
  copy each time, never on the stored photo.
- **The ticked features are the real prompts; do not prompt with the whole list and
  filter by tick afterwards.** Each anchor keeps only its best class, so prompts compete.
  Verified on the sample picture: `("man",)` finds two people, `("person", "man")` labels
  all four "person" and "man" finds none.
- **Ultralytics downloads into the current directory.** `Detector` wraps loading in
  `contextlib.chdir(models_dir)` so weights and the text encoder land in `models/`. The
  detector lock guarantees one thread at a time is inside that block.
- **Model files**: `yoloe-26{n,s,m,l,x}-seg.pt` take text prompts,
  `yoloe-26{size}-seg-pf.pt` are prompt-free ("Everything" mode, 4,585 built-in names),
  and `mobileclip2_b.ts` is the text encoder for the 26 family.

## Things learned the hard way

- In this Ultralytics version `YOLOE.set_classes()` works repeatedly on one loaded model
  (the head is no longer fused with the text embeddings at predict time). It does reset
  the predictor, so the first analysis after a change is about half a second slower.
- The laptop has a colour camera and an infrared (Windows Hello) camera. OpenCV exposes
  only the colour one, as index 0, at up to 1920x1080. A failed open prints a harmless
  `can't be used to capture by index` warning.
- The first frames from the camera are badly exposed, which is why `capture_photo`
  reads frames for a second and keeps the last.
- `.venv\Scripts\pythonw.exe` is a small launcher that starts the real interpreter as a
  child process. To close the app from a script, close its window (or target the child):
  killing the launcher kills the app before it can save `settings.json`.
- **The user may have the app open while you work.** A test that launched the app and then
  closed "the first process running `yoloe_app.py`" closed the user's own window instead
  of its own, and then deleted the `settings.json` that window had just saved. When a
  test launches the app: list the matching process ids first and close only one that is
  new; never delete or overwrite `settings.json` (it is the user's, not a test leftover);
  and prefer `tests/smoke_test.py`, which runs in its own process with its own settings
  file and closes only itself.
- Batch files need CRLF line endings (`.gitattributes` enforces this for `*.bat`).
- **Taskbar identity, tested on Windows 11 build 26320.** A window of `pythonw.exe` with
  no identity is grouped under whatever Start-menu shortcut points at `pythonw.exe` (here
  "IDLE (Python 3.12 64-bit)"). `SetCurrentProcessExplicitAppUserModelID` gives it a
  button of its own, but one named "Python" with Python's icon, whatever icon the window
  has, and it also stops the per-window properties below from working. What works is
  `App._claim_taskbar_button`: no process-wide ID, and `System.AppUserModel.ID`,
  `RelaunchIconResource`, `RelaunchCommand` and `RelaunchDisplayNameResource` set on the
  window's frame (`root.wm_frame()`, not `winfo_id()`). Do not add the process-wide call
  back. The name and icon on the running button were checked on screen. Pinning was not
  tested: `RelaunchCommand` is there so that a pinned button can start the app, and the
  shortcut carries the same ID so that a pinned shortcut and the running window should
  share one button.
- Tk replaces the frame window when `resizable()`, `overrideredirect()` or the
  `-toolwindow` attribute change (not for `-topmost`, minimising or maximising), and the
  new frame has no identity. A `<Map>` event follows, and the binding in `App.__init__`
  re-applies it; the smoke test checks the two still match. A frame made while the window
  is withdrawn is kept when it is shown, which is why the app starts withdrawn: the
  identity is in place before the taskbar button first appears.
- `iconbitmap(default=...)` sets the icon on the window class, so the title bar shows it
  even though `WM_GETICON` returns nothing for the window.
- To look at a taskbar button from a script, walk the UI Automation tree under
  `Shell_TrayWnd` with the raw view walker. Buttons have ids like `Appid: <identity>` and
  names like `<app name> - 1 running window`.

## Conventions

- User-facing text uses Australian spelling ("Analyse", "colour").
- This repository is public. Never commit photos, screenshots, `settings.json` or model
  files, and do not use `git add -f` on anything `.gitignore` excludes. Photos from the
  camera show the user and their surroundings.
