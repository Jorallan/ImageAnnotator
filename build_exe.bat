@echo off
rem ============================================================
rem  Build a fully standalone PLECTA Annotator Demo
rem  (no Python needed on the target machine).
rem  Result: dist\PLECTA_Annotator\  - zip that folder and send it;
rem  the recipient runs PLECTA_Annotator.exe inside it.
rem ============================================================
setlocal
set "HERE=%~dp0"
set "PY=%HERE%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Run setup_and_run.bat first to create the build environment.
    pause
    exit /b 1
)
"%PY%" -m pip install pyinstaller
"%PY%" -m PyInstaller --noconfirm --windowed --name PLECTA_Annotator ^
    --exclude-module PyQt6 ^
    --exclude-module pytest ^
    --collect-submodules skimage --collect-data skimage ^
    "%HERE%run_annotator.py"
if errorlevel 1 (
    echo Build failed.
    pause
    exit /b 1
)
echo.
echo Done: %HERE%dist\PLECTA_Annotator\PLECTA_Annotator.exe
pause
