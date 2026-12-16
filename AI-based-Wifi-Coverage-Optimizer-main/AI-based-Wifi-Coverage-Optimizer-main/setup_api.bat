@echo off
setlocal
cd /d "%~dp0"
call setup.bat
if errorlevel 1 exit /b 1
call ".venv\Scripts\activate.bat"
python -m pip install -r requirements-api.txt
if errorlevel 1 exit /b 1
python -c "import fastapi, uvicorn; print('FastAPI', fastapi.__version__, '| Uvicorn', uvicorn.__version__)"
