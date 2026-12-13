@echo off
:: Install Kohya's GUI into .venv: PyTorch (CUDA) and every dependency.
::   setup.bat          install or update
::   setup.bat --dev    also the test tools (pytest, black, playwright)
::   setup.bat --yes    never ask (install uv without asking)
:: Run it again after "git pull"; launch.bat does that for you when uv.lock changed.
setlocal enabledelayedexpansion
cd /d "%~dp0"
set PYTHONUTF8=1

set DEV=0
set YES=0
for %%A in (%*) do (
    if /i "%%~A"=="--dev" set DEV=1
    if /i "%%~A"=="--yes" set YES=1
    if /i "%%~A"=="-y" set YES=1
)

where uv >nul 2>nul
if errorlevel 1 if exist "%USERPROFILE%\.local\bin\uv.exe" set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    if "!YES!"=="0" (
        set /p ANSWER="uv (https://astral.sh/uv) is needed and not installed. Install it now? [Y/n] "
        if /i "!ANSWER!"=="n" (
            echo Install uv yourself ^(https://astral.sh/uv^), then run setup.bat again.
            exit /b 1
        )
    )
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    where uv >nul 2>nul
    if errorlevel 1 (
        echo uv was installed but is not on PATH: open a new terminal and run setup.bat again.
        exit /b 1
    )
)

if exist .git (
    echo ==^> Fetching sd-scripts
    git submodule update --init --recursive || exit /b 1
)
if not exist sd-scripts\train_network.py (
    echo sd-scripts\ is empty. Get the repository with its submodule: git clone --recursive https://github.com/TheElevatedOne/kohya-ss
    exit /b 1
)

echo ==^> Installing Python 3.11, PyTorch ^(CUDA^) and the dependencies into .venv ^(the first time takes a while^)
set GROUPS=--no-default-groups --group cuda
if "!DEV!"=="1" set GROUPS=!GROUPS! --group dev
uv sync --link-mode=copy !GROUPS! || exit /b 1

echo ==^> Checking PyTorch
.venv\Scripts\python.exe -c "import torch; ok = torch.cuda.is_available(); print('  torch', torch.__version__ + ',', ('CUDA: ' + torch.cuda.get_device_name(0)) if ok else 'no NVIDIA GPU found, training will run on the CPU')" || exit /b 1

set LOCKHASH=
for /f "skip=1 tokens=1" %%H in ('certutil -hashfile uv.lock SHA256 ^| findstr /v ":"') do if not defined LOCKHASH set LOCKHASH=%%H
(
    echo backend=cuda
    echo dev=!DEV!
    echo lock=!LOCKHASH!
) > .venv\.kohya-setup

echo ==^> Done. Start the GUI with launch.bat ^(launch.bat --help lists its options^).
endlocal
