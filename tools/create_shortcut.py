"""Put a shortcut to the app on the Desktop.

    .venv\\Scripts\\python.exe tools\\create_shortcut.py

The shortcut starts the app without a console window and carries the app's icon.
It stores full paths, so run this again if the project folder is moved or renamed;
an existing shortcut of the same name is replaced.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

import windows_shell  # noqa: E402
from yoloe_app import APP_ID, APP_TITLE, ICON_FILE  # noqa: E402

DESCRIPTION = "Take a photo with the camera and analyse it with YOLOE"


def main() -> int:
    # pythonw.exe is Python without the console window, as in run.bat.
    pythonw = APP_DIR / ".venv" / "Scripts" / "pythonw.exe"
    script = APP_DIR / "yoloe_app.py"
    for needed in (pythonw, script, ICON_FILE):
        if not needed.exists():
            print(f"Cannot make the shortcut: {needed} is missing.")
            return 1

    link = windows_shell.desktop_folder() / f"{APP_TITLE}.lnk"
    try:
        windows_shell.create_shortcut(
            link,
            target=pythonw,
            arguments=f'"{script}"',
            folder=APP_DIR,
            icon=ICON_FILE,
            description=DESCRIPTION,
            app_id=APP_ID,
        )
    except OSError as exc:
        print(f"Windows could not create the shortcut: {exc}")
        return 1
    print(f"Created {link}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
