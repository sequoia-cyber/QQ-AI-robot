@echo off
setlocal
cd /d "%~dp0"

echo [0/5] Starting Ollama (models on D:\models, cuda_v12 libs) ...
start "Ollama" /min cmd /c "set OLLAMA_MODELS=D:\models&& set OLLAMA_LLM_LIBRARY=cuda_v12&& ollama serve"
ping -n 8 127.0.0.1 >nul

cd /d "%~dp0stt"
echo [1/5] Starting local STT on 8001 ...
start "STT" /min cmd /c "set STT_DEVICE=cuda&& ..\astrbot\.venv\Scripts\python.exe server.py"
ping -n 4 127.0.0.1 >nul

cd /d "%~dp0voice_clone"
echo [2/5] Starting voice clone TTS on 8002 ...
start "VoiceClone" /min cmd /c "set HF_HUB_OFFLINE=1&& ..\astrbot\.venv\Scripts\python.exe tts_server.py"
ping -n 4 127.0.0.1 >nul

cd /d "%~dp0astrbot"
echo [3/5] Starting AstrBot on 6185 ...
start "AstrBot" ".venv\Scripts\astrbot.exe" run
ping -n 14 127.0.0.1 >nul

cd /d "%~dp0napcat\shell"
echo [4/5] Starting NapCat ...
start "NapCat" napcat.bat -q 3485312275

echo.
echo [5/5] All started.
echo   6185 dashboard / 6199 ws / 6888 voice call / 8001 stt / 8002 tts
echo   Voice call page: http://127.0.0.1:6888/  password: voicecall
echo If NapCat asks for a QR code, scan it with the bot QQ account.
ping -n 6 127.0.0.1 >nul
endlocal
