@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title YukoShionji Studio
set "PYTHONUTF8=1"
if "%YUKO_PORT%"=="" set "YUKO_PORT=8770"

if not exist ".venv\Scripts\python.exe" goto :missing_venv

if /i "%~1"=="stop" goto :cmd_stop
if /i "%~1"=="diag" goto :cmd_diag
if /i "%~1"=="build" goto :cmd_build
if /i "%~1"=="launcher" goto :cmd_launcher

echo ==================================================
echo   YukoShionji - 本地日语角色声学数据集工作站
echo   地址: http://127.0.0.1:%YUKO_PORT%
echo   正在启动服务，就绪后将自动打开浏览器...
echo ==================================================

if not "%YUKO_NO_BROWSER%"=="1" start "" /b powershell -NoProfile -ExecutionPolicy Bypass -Command "$url='http://127.0.0.1:%YUKO_PORT%'; $wc=New-Object System.Net.WebClient; $wc.Proxy=$null; for($i=0;$i -lt 75;$i++){try{$r=$wc.DownloadString($url+'/api/v1/health')|ConvertFrom-Json; if($r.app -eq 'yukoshionji'){Start-Process $url; break}}catch{}; Start-Sleep -Milliseconds 400}"

".venv\Scripts\python.exe" -u -m app %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo.
  echo [提示] 服务已退出，退出码: %EXIT_CODE%
  pause
)
endlocal & exit /b %EXIT_CODE%

:cmd_stop
".venv\Scripts\python.exe" -u -m app --stop
set "EXIT_CODE=%ERRORLEVEL%"
endlocal & exit /b %EXIT_CODE%

:cmd_diag
".venv\Scripts\python.exe" -u scripts\diagnose.py
set "EXIT_CODE=%ERRORLEVEL%"
pause
endlocal & exit /b %EXIT_CODE%

:cmd_build
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\build_frontend.ps1"
set "EXIT_CODE=%ERRORLEVEL%"
endlocal & exit /b %EXIT_CODE%

:cmd_launcher
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\build_launcher.ps1"
set "EXIT_CODE=%ERRORLEVEL%"
endlocal & exit /b %EXIT_CODE%

:missing_venv
echo [错误] 未检测到 .venv 虚拟环境，请先参阅 README.md 完成初始化。
pause
endlocal & exit /b 1
