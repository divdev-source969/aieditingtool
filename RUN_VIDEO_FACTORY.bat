@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
python -m vantyx.video render video/sample_ad.json %*
set CODE=%errorlevel%
pause
exit /b %CODE%
