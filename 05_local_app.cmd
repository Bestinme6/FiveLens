@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
echo Run 01_setup.cmd first.
pause
exit /b
)
.venv\Scripts\python.exe gui.py
if errorlevel 1 pause
