@echo off
rem One-click install for Windows. Double-click, or run .\install.bat in PowerShell.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %*
set RC=%ERRORLEVEL%
pause
exit /b %RC%
