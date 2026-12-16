@echo off
setlocal
cd /d "%~dp0"
echo Starting wifi_twin Floor Plan Studio...
echo Open http://127.0.0.1:8080/web/ in your browser.
echo This editor uses Python's standard-library static server; no pip or npm install is needed.
python -m http.server 8080
endlocal
