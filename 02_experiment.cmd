@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto env
"%PY%" run.py fetch
if errorlevel 1 goto failed
"%PY%" run.py all --out runs/replay --resume
if errorlevel 1 goto failed
"%PY%" sweep.py --out runs/replay
if errorlevel 1 goto failed
"%PY%" shift.py --out runs/replay
if errorlevel 1 goto failed
"%PY%" run.py report --out runs/replay
if errorlevel 1 goto failed
start "" "runs\replay\index.html"
pause
exit /b
:env
echo Run 01_setup.cmd first.
pause
exit /b
:failed
echo Check the error above. Restart to resume the experiment.
pause
