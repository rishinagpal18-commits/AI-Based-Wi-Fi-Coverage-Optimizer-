@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup.bat first.
    exit /b 1
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 exit /b 1
python -c "import fastapi, uvicorn" >nul 2>nul
if errorlevel 1 (
    echo FastAPI dependencies are missing. Run setup_api.bat first, or use run.bat for the stdlib server.
    exit /b 1
)
python -m api.fastapi_app
