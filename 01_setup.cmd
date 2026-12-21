@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.10 -m venv .venv
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m unittest discover -s tests -v
pause
exit /b
:failed
echo Please install Python 3.10 x64 with the Python launcher and check your network.
pause
