#!/usr/bin/env python
"""Launch the Filament Annotator.

Usage:
    python run_annotator.py                     # open empty, use Ctrl+O
    python run_annotator.py path\\to\\image.tif  # open an SEM image
    python run_annotator.py path\\to\\folder     # correction mode (auto-discover)
"""
#C:/Repos/venv_cnt/Scripts/python.exe C:/Repos/ImageAnnotator/run_annotator.py
from filament_annotator.app import main

if __name__ == "__main__":
    raise SystemExit(main())
