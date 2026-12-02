@echo off
rem Double-click to start the MoodMate web app, then it opens in your browser.
rem Keep this window open while using MoodMate; close it to stop the app.
title MoodMate
cd /d "%~dp0"
echo Starting MoodMate (loading the models takes about 20 seconds)...
start "" /b cmd /c "timeout /t 25 /nobreak >nul & start http://127.0.0.1:5000"
".venv\Scripts\python.exe" -m moodmate.webapp --port 5000
pause
