@echo off
:: Start Kohya's GUI. Runs setup.bat first when .venv is missing or uv.lock changed.
::   launch.bat                       open the GUI on http://127.0.0.1:7860
::   launch.bat --listen 0.0.0.0 --username me --password secret
::   launch.bat --help                every GUI option
setlocal enabledelayedexpansion
cd /d "%~dp0"
set PYTHONUTF8=1

set NEED_SETUP=0
if not exist .venv\Scripts\python.exe set NEED_SETUP=1
if not exist .venv\.kohya-setup set NEED_SETUP=1
if "!NEED_SETUP!"=="0" (
    set LOCKHASH=
    for /f "skip=1 tokens=1" %%H in ('certutil -hashfile uv.lock SHA256 ^| findstr /v ":"') do if not defined LOCKHASH set LOCKHASH=%%H
    findstr /x /c:"lock=!LOCKHASH!" .venv\.kohya-setup >nul || (
        echo Dependencies changed since the last setup: updating
        set NEED_SETUP=1
    )
)
if "!NEED_SETUP!"=="1" (
    set SETUP_ARGS=--yes
    findstr /x /c:"dev=1" .venv\.kohya-setup >nul 2>nul && set SETUP_ARGS=--yes --dev
    call setup.bat !SETUP_ARGS! || exit /b 1
)

:: Keep the window open when started by double-click, so errors stay readable.
echo %cmdcmdline% | findstr /i /c:"%~nx0" >nul && set DOUBLE_CLICK=1
.venv\Scripts\python.exe kohya_gui.py %*
if defined DOUBLE_CLICK pause
endlocal
