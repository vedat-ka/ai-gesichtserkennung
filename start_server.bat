@echo off
echo ================================================
echo  Gesichtserkennung AI - Backend + Frontend
echo  GPU: Intel Arc (DmlExecutionProvider)
echo ================================================
echo.

set PYTHON=C:\Users\mail\AppData\Local\Python\pythoncore-3.14-64\python.exe
set FRONTEND_DIR=%~dp0frontend

:: Alten Prozess auf Port 8000 beenden falls vorhanden
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo Beende alten Prozess auf Port 8000 (PID: %%a)
    taskkill /PID %%a /F >nul 2>&1
)

:: Frontend in separatem Fenster starten
echo Starte Frontend (npm start) in neuem Fenster...
start "Frontend - React" cmd /k "cd /d "%FRONTEND_DIR%" && npm start"

echo Starte Backend mit: %PYTHON%
echo.
cd /d "%~dp0backend"
"%PYTHON%" main.py
pause
