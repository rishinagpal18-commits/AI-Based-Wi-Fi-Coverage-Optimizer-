@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First launch: running setup.bat to create the environment and install dependencies.
    call setup.bat
    if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -c "import numpy, scipy, reportlab, PIL" >nul 2>nul
if errorlevel 1 (
    echo Dependencies are incomplete. Repairing project setup...
    call setup.bat
    if errorlevel 1 exit /b 1
)
start "wifi_twin API" /D "%~dp0" "%~dp0.venv\Scripts\python.exe" -m api.server
start "wifi_twin editor" /D "%~dp0" "%~dp0.venv\Scripts\python.exe" -m http.server 8080
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8080/web/"
echo wifi_twin started. API health: http://127.0.0.1:8000/api/health
