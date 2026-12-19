@echo off
cd /d "%~dp0console"
echo Starting console on http://127.0.0.1:6100 ...
start "Console" /min cmd /c "..\astrbot\.venv\Scripts\python.exe server.py"
ping -n 4 127.0.0.1 >nul
start "" "http://127.0.0.1:6100/"
