@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
echo ========================================================
echo   紫苑寺有子（アリス）TTS 全版本快速试听擂台
echo   访问地址: http://127.0.0.1:8778
echo ========================================================
".venv\Scripts\python.exe" -u scripts\serve_tts_arena.py --open-browser
pause
