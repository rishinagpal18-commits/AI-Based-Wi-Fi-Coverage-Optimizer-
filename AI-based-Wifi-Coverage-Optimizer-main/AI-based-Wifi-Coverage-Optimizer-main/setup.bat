@echo off
setlocal
cd /d "%~dp0"

echo Checking Python version (3.10 or newer required)...
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo ERROR: Python 3.10+ was not found through the Windows py launcher.
    echo Install Python 3.10 or newer and enable the Python Launcher, then retry.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :failed
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :failed

echo Installing project dependencies...
python -m pip install --upgrade pip
if errorlevel 1 goto :failed
python -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo Running unit tests...
python -m unittest discover -v
if errorlevel 1 goto :failed

echo Validating bundled sample layouts...
python tools\validate_layouts.py
if errorlevel 1 goto :failed

echo.
echo Setup and checks completed successfully.
if not exist "models\wifi_twin_unet.onnx" (
    echo NOTE: No trained ONNX model is bundled in this source snapshot.
    echo The app runs offline with the physics engine and automatically falls back to physics for AI requests.
)
exit /b 0

:failed
echo ERROR: Setup failed. Read the first error above, correct it, and rerun setup.bat.
exit /b 1
