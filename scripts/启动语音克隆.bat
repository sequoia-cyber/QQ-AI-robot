@echo off
cd /d "%~dp0voice_clone"
echo Starting voice clone TTS on 8002 ...
start "VoiceClone" /min cmd /c "set HF_HUB_OFFLINE=1&& ..\astrbot\.venv\Scripts\python.exe tts_server.py"
ping -n 12 127.0.0.1 >nul
start "" "http://127.0.0.1:8002/"
