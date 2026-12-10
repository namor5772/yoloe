@echo off
rem Start YOLOE Camera Analyser without a console window.
rem pythonw.exe is Python minus the black console; anything the app would have
rem printed goes to yoloe_app.log next to this file instead.

if not exist "%~dp0.venv\Scripts\pythonw.exe" (
    echo The virtual environment is missing. See "Setting up" in README.md.
    pause
    exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0yoloe_app.py"
