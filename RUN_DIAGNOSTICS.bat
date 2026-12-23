@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
python main.py diagnostics %*
set CODE=%errorlevel%
pause
exit /b %CODE%
