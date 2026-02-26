@echo off
echo ================================================
echo  Gesichtserkennung AI - Backend Server
echo  GPU: Intel Arc (DmlExecutionProvider)
echo ================================================
echo.

set PYTHON=C:\Users\mail\AppData\Local\Python\pythoncore-3.14-64\python.exe

:: Alten Prozess auf Port 8000 beenden falls vorhanden
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do (
    echo Beende alten Prozess auf Port 8000 (PID: %%a)
    taskkill /PID %%a /F >nul 2>&1
)

echo Starte Server mit: %PYTHON%
echo.
cd /d "%~dp0backend"
"%PYTHON%" main.py
pause
