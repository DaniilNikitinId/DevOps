@echo off
chcp 65001 >nul
cd /d "%~dp0"
docker compose up --build
docker compose down
if exist results start "" results
pause
