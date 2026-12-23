@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
python main.py %*
set CODE=%errorlevel%
pause
exit /b %CODE%
