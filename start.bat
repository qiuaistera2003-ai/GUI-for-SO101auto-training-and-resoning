@echo off
rem One-click start for Windows. Double-click, or run .\start.bat [--no-open] [--host IP] [--stop].
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start.ps1" %*
if errorlevel 1 pause
