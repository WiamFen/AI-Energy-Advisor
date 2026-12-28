@echo off
rem Lance le serveur complet (API energie + avatar + chat) sur http://127.0.0.1:8000/avatar
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1"
pause
