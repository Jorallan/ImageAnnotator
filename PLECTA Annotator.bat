@echo off
rem  PLECTA Annotator - launcher.
rem    double-click                  start the app
rem    drag an image onto this file  start with that image open
rem    "PLECTA Annotator.bat" build  build the standalone dist\ app
rem
rem  Python search order: a shared environment (if present), a local .venv, then
rem  pythonw on PATH. If none has the dependencies, a local .venv is created.
setlocal
set "HERE=%~dp0"
if /i "%~1"=="build" goto :build

set "PY="
if exist "C:\Repos\_envs\py312\Scripts\pythonw.exe" set "PY=C:\Repos\_envs\py312\Scripts\pythonw.exe"
if not defined PY if exist "%HERE%.venv\Scripts\pythonw.exe" set "PY=%HERE%.venv\Scripts\pythonw.exe"
if not defined PY (
    where pythonw >nul 2>nul
    if not errorlevel 1 set "PY=pythonw"
)
if not defined PY (
    call :setup || exit /b 1
    set "PY=%HERE%.venv\Scripts\pythonw.exe"
)
start "PLECTA Annotator" "%PY%" "%HERE%run_annotator.py" %*
exit /b 0

:setup
if exist "%HERE%.venv\Scripts\python.exe" exit /b 0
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
exit /b 0

:build
rem Standalone build: dist\PLECTA_Annotator\ runs with no Python installed.
call :setup || exit /b 1
set "PY=%HERE%.venv\Scripts\python.exe"
"%PY%" -m pip install pyinstaller
"%PY%" -m PyInstaller --noconfirm --windowed --name PLECTA_Annotator ^
    --exclude-module PyQt6 --exclude-module pytest ^
    --collect-submodules skimage --collect-data skimage ^
    "%HERE%run_annotator.py"
if errorlevel 1 (
    echo Build failed.
    pause
    exit /b 1
)
rem the exe under build\ is NOT runnable and only invites confusion
rd /s /q "%HERE%build" 2>nul
> "%HERE%dist\PLECTA_Annotator\README.txt" (
    echo PLECTA Annotator Demo
    echo =====================
    echo Run PLECTA_Annotator.exe to start. No installation needed.
    echo Keep this whole folder together - the exe needs the _internal folder.
    echo Annotations are saved next to your images in ^<image^>_manual folders.
)
echo.
echo Done: %HERE%dist\PLECTA_Annotator\PLECTA_Annotator.exe
echo Zip the whole PLECTA_Annotator folder to share it.
pause
exit /b 0
