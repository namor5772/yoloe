"""End-to-end smoke test: drives the real window, the real camera and the real YOLOE model.

    .venv\\Scripts\\python.exe tests\\smoke_test.py              everything, including the camera
    .venv\\Scripts\\python.exe tests\\smoke_test.py --no-camera  skip the two camera steps
    .venv\\Scripts\\python.exe tests\\smoke_test.py --out DIR    choose where the report goes

The app window opens and operates itself for about 20 seconds. A JSON report,
screenshots and a test shortcut are written to a new temp folder (or DIR). Exit
code 0 means every check passed. Your own settings.json and your Desktop are never
touched. It also runs under pythonw.exe, where there is no console: read
report.json for the outcome.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

args = sys.argv[1:]
use_camera = "--no-camera" not in args
out = Path(args[args.index("--out") + 1]) if "--out" in args else Path(tempfile.mkdtemp(prefix="yoloe_smoke_"))
out.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()
import numpy as np  # noqa: E402
import windows_shell  # noqa: E402
import yoloe_app  # noqa: E402
from PIL import ImageGrab  # noqa: E402

yoloe_app.SETTINGS_FILE = out / "settings.json"  # never the user's real settings
yoloe_app.SETTINGS_FILE.unlink(missing_ok=True)
saved_picture = out / "saved.jpg"
saved_picture.unlink(missing_ok=True)
sample = REPO / ".venv" / "Lib" / "site-packages" / "ultralytics" / "assets" / "bus.jpg"

report: dict = {"executable": sys.executable, "camera": use_camera, "checks": [], "steps": [], "errors": []}
dialogs: list[tuple[str, str]] = []

# A modal dialog would stop the test dead: record it and carry on.
yoloe_app.messagebox.showerror = lambda _title, message="", **_k: dialogs.append(("error", message))
yoloe_app.messagebox.showinfo = lambda _title, message="", **_k: dialogs.append(("info", message))
yoloe_app.messagebox.askyesno = lambda *_a, **_k: True
yoloe_app.filedialog.asksaveasfilename = lambda **_k: str(saved_picture)

app = yoloe_app.App()
root = app.root
root.attributes("-topmost", True)  # screenshots grab the screen, so nothing may cover the window
root.lift()
report["window_ready_seconds"] = round(time.perf_counter() - started, 2)


def table_rows() -> list[list[str]]:
    """The Detections table as text: [number, feature, confidence, centre x, centre y] per object."""
    return [
        [app.table.item(i, "text").strip(), *(str(value) for value in app.table.item(i, "values"))]
        for i in app.table.get_children()
    ]


def found() -> set[str]:
    return {row[1] for row in table_rows()}


def check(name: str, passed: bool, detail: object = "") -> None:
    report["checks"].append({"check": name, "passed": bool(passed), "detail": str(detail)})


def note(step: str) -> None:
    report["steps"].append(
        {
            "step": step,
            "seconds": round(time.perf_counter() - started, 2),
            "status": app.status_var.get(),
            "summary": app.summary_var.get(),
            "rows": table_rows(),
        }
    )


def shot(name: str) -> None:
    root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    ImageGrab.grab(bbox=(x, y, x + root.winfo_width(), y + root.winfo_height())).save(out / f"{name}.png")


def idle() -> bool:
    return not app.busy


def script():
    """Each `yield` hands control back to Tk: a number waits that many ms, a function waits until it is true."""
    yield 400
    shot("01_start")
    yield lambda: app.status_var.get().startswith(("Ready", "YOLOE is not ready"))
    note("warm-up")
    check("YOLOE loads at start-up", app.status_var.get().startswith("Ready"), app.status_var.get())

    # The icon, the taskbar identity and the shortcut writer.
    check("the icon file is there", yoloe_app.ICON_FILE.exists())
    check(
        "the window on screen is the one Windows was told about",
        app._identified_frame == int(root.wm_frame(), 16),
        f"{app._identified_frame:#x} vs {root.wm_frame()}",
    )
    link = out / "test shortcut.lnk"
    link.unlink(missing_ok=True)
    windows_shell.create_shortcut(
        link,
        target=Path(sys.executable),
        arguments='"yoloe_app.py"',
        folder=REPO,
        icon=yoloe_app.ICON_FILE,
        description="Smoke test shortcut",
        app_id=yoloe_app.APP_ID,
    )
    check("a shortcut file can be written", link.exists() and link.stat().st_size > 500)

    # The sample picture, with text prompts.
    app.mode_var.set("selected")
    app._on_mode_change()
    app.checklist.set_items(yoloe_app.default_features())
    app.checklist.add(["bus"])
    app._start_job("file", str(sample))
    yield lambda: idle() and app.analysis is not None
    yield 200
    note("sample picture")
    shot("02_sample")
    check("finds the people and the bus", {"person", "bus"} <= found(), found())
    check("nothing is reported that was not ticked", found() <= set(app.checklist.selected()), found())

    # The centre of each box: in the table, and as a numbered cross on the photo.
    result = app.analysis._result
    corners = dict(zip(result.boxes.conf.tolist(), result.boxes.xyxy.tolist()))  # confidence -> x1, y1, x2, y2
    shown = app.analysis.detections(app._confidence())
    height, width = app.photo.shape[:2]

    def off_centre(detection) -> float:
        x1, y1, x2, y2 = corners[detection.confidence]
        return max(abs(detection.centre[0] - (x1 + x2) / 2), abs(detection.centre[1] - (y1 + y2) / 2))

    check("each centre is the middle of its box", max(off_centre(d) for d in shown) < 0.01)
    check("the centres lie inside the photo", all(0 <= d.centre[0] <= width and 0 <= d.centre[1] <= height for d in shown))
    check(
        "objects are numbered from the most confident",
        [d.number for d in shown] == list(range(1, len(shown) + 1))
        and [d.confidence for d in shown] == sorted((d.confidence for d in shown), reverse=True),
    )
    check(
        "the table lists each object with its centre",
        [(row[0], row[1], row[3], row[4]) for row in table_rows()]
        == [(str(d.number), d.feature, str(round(d.centre[0])), str(round(d.centre[1]))) for d in shown],
        table_rows(),
    )
    bus = next(d for d in shown if d.feature == "bus")  # in the sample it fills the picture from edge to edge
    check("the bus's centre is in the middle of the picture", abs(bus.centre[0] - width / 2) < 0.05 * width, bus.centre)
    marked = app.analysis.render(app._confidence(), centres=True).copy()
    plain = app.analysis.render(app._confidence(), centres=False).copy()
    check("crosses are drawn on the photo", not np.array_equal(marked, plain))
    check(
        "a cross sits exactly on the centre",
        marked[round(bus.centre[1]), round(bus.centre[0])].tolist() == [255, 255, 255],
        marked[round(bus.centre[1]), round(bus.centre[0])].tolist(),
    )
    app.centres_var.set(False)
    app._on_display_change()
    yield 200
    check("unticking Centres removes the crosses", np.array_equal(app._image_to_show(), plain))
    app.centres_var.set(True)
    app._on_display_change()
    yield 200

    # Display controls redraw from the stored analysis.
    at_25 = app.analysis.count(app._confidence())
    app.confidence_var.set(0.8)
    app._on_display_change()
    yield 200
    at_80 = app.analysis.count(app._confidence())
    check("the confidence slider filters without a new run", 0 < at_80 < at_25, f"{at_25} -> {at_80}")
    check("the table follows the slider", len(table_rows()) == at_80, table_rows())
    check(
        "objects keep their numbers when the slider moves",
        [row[0] for row in table_rows()] == [str(number) for number in range(1, at_80 + 1)],
        table_rows(),
    )
    app.confidence_var.set(0.25)
    app.boxes_var.set(False)
    app._on_display_change()
    yield 200
    shot("03_masks_only")
    check("Labels is disabled while Boxes is off", "disabled" in app.show_checks["Labels"].state())
    app.boxes_var.set(True)
    app.original_var.set(True)
    app._on_display_change()
    yield 200
    check("Original photo shows the untouched photo", app._image_to_show() is app.photo)
    check(
        "nothing was ever drawn on the stored photo",
        np.array_equal(app.photo, yoloe_app.load_image(str(sample))),
    )
    check(
        "the Show boxes are disabled for the original photo",
        all("disabled" in box.state() for box in app.show_checks.values()),
    )
    app.original_var.set(False)
    app._on_display_change()

    # A changed selection is flagged, and Re-analyse applies it.
    app.checklist.set_all(False)
    app.checklist.add(["person"])
    app._on_request_change()
    check("a changed selection is flagged", app.status_var.get().startswith("Changes not applied"), app.status_var.get())
    app.reanalyse()
    yield idle
    yield 200
    note("person only")
    check("re-analysing applies the new selection", found() == {"person"}, found())

    # Nothing ticked: a polite refusal, not a job.
    app.checklist.set_all(False)
    before = len(dialogs)
    app._start_job("current")
    check("nothing ticked is refused", not app.busy and len(dialogs) == before + 1 and dialogs[-1][0] == "info")

    # Features typed by the user.
    app.new_feature_var.set("  Stop   Sign, PERSON ,, wheel ")
    app._add_features()
    check(
        "typed features are tidied up and ticked",
        app.checklist.selected() == ["person", "stop sign", "wheel"] and app.new_feature_var.get() == "",
        app.checklist.selected(),
    )
    app.reanalyse()
    yield idle
    yield 200
    note("typed features")
    check("a typed feature is found", "stop sign" in found(), found())

    # Everything YOLOE can name (the prompt-free model).
    app.mode_var.set("everything")
    app._on_mode_change()
    check("the list is disabled in Everything mode", "disabled" in app.add_button.state())
    app.reanalyse()
    yield idle
    yield 200
    note("everything")
    shot("04_everything")
    check("Everything mode names things nobody ticked", len(found() - {"person", "stop sign", "wheel"}) >= 2, found())
    app.mode_var.set("selected")
    app._on_mode_change()

    if use_camera:
        # The real thing: the button, the camera, YOLOE.
        app.checklist.set_items(yoloe_app.default_features())
        clock = time.perf_counter()
        app.shoot_button.invoke()
        yield 100
        check("the button starts a job and disables itself", app.busy and "disabled" in app.shoot_button.state())
        yield idle
        yield 200
        report["camera_seconds"] = round(time.perf_counter() - clock, 2)
        note("camera")
        shot("05_camera")
        took_photo = app.photo is not None and app.photo.ndim == 3 and app.photo.shape[2] == 3
        check("the camera delivers a colour photo", took_photo and tuple(app.photo.shape[:2]) != (1080, 810),
              None if app.photo is None else app.photo.shape)
        check("the photo is not black", not app.photo_is_dark)
        check("the photo is analysed", app.analysis is not None and app.status_var.get().startswith("Found"),
              app.status_var.get())

    # Save what the viewer shows.
    app.save_result()
    check("Save Result writes the picture", saved_picture.exists() and saved_picture.stat().st_size > 10_000)

    if use_camera:
        # A camera that does not exist fails politely and leaves the app usable.
        before = len(dialogs)
        app.camera_var.set(7)
        app.take_photo()
        yield idle
        yield 200
        note("missing camera")
        check("a missing camera gives an error message", len(dialogs) == before + 1 and dialogs[-1][0] == "error",
              dialogs[-1][1][:60] if dialogs else "")
        check("the app is usable afterwards", "disabled" not in app.shoot_button.state())
        app.camera_var.set(0)


def finish() -> None:
    try:
        app._on_close()
        saved = json.loads(yoloe_app.SETTINGS_FILE.read_text(encoding="utf-8"))
        check(
            "settings are saved on closing",
            saved["mode"] == "selected" and len(saved["features"]) >= 24 and saved["centres"] is True,
        )
        check("saved settings load back", yoloe_app.load_settings()["features"] == saved["features"])
    except Exception:  # noqa: BLE001
        report["errors"].append(traceback.format_exc())
    report["dialogs"] = dialogs
    report["total_seconds"] = round(time.perf_counter() - started, 2)
    report["passed"] = not report["errors"] and all(item["passed"] for item in report["checks"])
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")


def advance(steps, waiting=None, deadline: float = 0.0) -> None:
    try:
        if waiting is not None and not waiting():
            if time.monotonic() > deadline:
                raise TimeoutError(f"still waiting after 4 minutes; status: {app.status_var.get()!r}")
            root.after(100, lambda: advance(steps, waiting, deadline))
            return
        item = next(steps)
    except StopIteration:
        finish()
        return
    except Exception:  # noqa: BLE001
        report["errors"].append(traceback.format_exc())
        finish()
        return
    if callable(item):
        root.after(100, lambda: advance(steps, item, time.monotonic() + 240))
    else:
        root.after(int(item), lambda: advance(steps))


root.report_callback_exception = lambda *exc: report["errors"].append("".join(traceback.format_exception(*exc)))
root.after(100, lambda: advance(script()))
app.run()

for item in report["checks"]:
    print(f"{'PASS' if item['passed'] else 'FAIL'}  {item['check']}" + ("" if item["passed"] else f"  [{item['detail']}]"))
for error in report["errors"]:
    print(error)
print(f"\n{'PASSED' if report.get('passed') else 'FAILED'} in {report.get('total_seconds')} s. Report: {out}")
sys.exit(0 if report.get("passed") else 1)
