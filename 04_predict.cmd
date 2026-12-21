@echo off
cd /d "%~dp0"
if "%~1"=="" (
echo Drop an image onto this file after completing setup.
) else (
.venv\Scripts\python.exe predict.py "%~1"
)
pause
