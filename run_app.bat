@echo off
title Smart Electricity Power Distribution and Blackout Prevention System
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    echo [1/2] Installing required Python packages into .venv ...
    uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies. Please ensure internet access and uv are available.
        pause
        exit /b 1
    )
)

echo [2/2] Launching Streamlit dashboard...
".venv\Scripts\python.exe" -m streamlit run app.py
