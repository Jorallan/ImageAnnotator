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
rem remove PyInstaller's intermediate files - the exe in build\ is NOT
rem runnable and only invites confusion; dist\ is the finished app
rd /s /q "%HERE%build" 2>nul
> "%HERE%dist\PLECTA_Annotator\README.txt" (
    echo PLECTA Annotator Demo
    echo =====================
    echo Run PLECTA_Annotator.exe to start. No installation needed.
    echo Keep this whole folder together - the exe needs the _internal folder.
    echo Annotations are saved next to your images in ^<image^>_manual folders.
)
echo.
echo ============================================================
echo  Done. The runnable app is:
echo    %HERE%dist\PLECTA_Annotator\PLECTA_Annotator.exe
echo  Zip the whole PLECTA_Annotator folder to share it.
echo ============================================================
pause
