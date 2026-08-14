@echo off
rem ============================================================
rem  PLECTA Annotator Demo - first-time setup + launch
rem  For a machine that has Python 3.10+ installed but not the
rem  dependencies: creates a private .venv inside this folder
rem  (one-time, ~400 MB) and starts the app. After the first
rem  run you can use "PLECTA Annotator.bat" instead.
rem ============================================================
setlocal
set "HERE=%~dp0"
if not exist "%HERE%.venv\Scripts\python.exe" (
    echo Creating the Python environment - first run only, takes a few minutes...
    python -m venv "%HERE%.venv"
    if errorlevel 1 (
        echo.
        echo Python 3.10+ was not found. Install it from https://python.org
        echo ^(tick "Add python.exe to PATH" in the installer^) and re-run this file.
        pause
        exit /b 1
    )
    "%HERE%.venv\Scripts\python.exe" -m pip install --upgrade pip
    "%HERE%.venv\Scripts\python.exe" -m pip install -r "%HERE%requirements.txt"
    if errorlevel 1 (
        echo Dependency installation failed - check your internet connection.
        pause
        exit /b 1
    )
)
start "PLECTA Annotator" "%HERE%.venv\Scripts\pythonw.exe" "%HERE%run_annotator.py" %*
