@echo off
cd /d "%~dp0"

if not exist "venv312" (
    echo Creating environment and installing packages...
    py -3.12 -m venv venv312
    venv312\Scripts\python.exe -m pip install --upgrade pip
    venv312\Scripts\python.exe -m pip install -r requirements.txt
)

venv312\Scripts\python.exe air_canvas.py
pause
