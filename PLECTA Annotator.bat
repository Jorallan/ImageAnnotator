@echo off
rem ============================================================
rem  PLECTA Annotator Demo - launcher
rem  Double-click to start, or DRAG AN IMAGE ONTO THIS FILE
rem  to open it directly.
rem
rem  Python search order:
rem    1. the shared venv_cnt environment
rem    2. a local .venv inside this folder (created by setup_and_run.bat)
rem    3. any pythonw on PATH (needs the dependencies installed)
rem ============================================================
setlocal
set "HERE=%~dp0"
set "PY="
if exist "C:\Repos\venv_cnt\Scripts\pythonw.exe" set "PY=C:\Repos\venv_cnt\Scripts\pythonw.exe"
if not defined PY if exist "%HERE%.venv\Scripts\pythonw.exe" set "PY=%HERE%.venv\Scripts\pythonw.exe"
if not defined PY (
    where pythonw >nul 2>nul
    if not errorlevel 1 set "PY=pythonw"
)
if not defined PY (
    echo No Python environment found.
    echo Run setup_and_run.bat once to create one, or install Python 3.10+.
    pause
    exit /b 1
)
start "PLECTA Annotator" "%PY%" "%HERE%run_annotator.py" %*
