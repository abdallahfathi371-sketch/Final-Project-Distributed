@echo off
cd /d "%~dp0"
echo Checking project dependencies in the active Windows Python installation...
py -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency installation failed. Check the error above.
  pause
  exit /b 1
)
echo Starting Distributed Processing Lab...
py app.py
pause
