@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
python -m vantyx.mcp list %*
set CODE=%errorlevel%
pause
exit /b %CODE%
