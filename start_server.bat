@echo off
echo ================================================
echo  Gesichtserkennung AI
echo  Backend + Frontend (statisch ueber Port 8000)
echo ================================================
echo.

set PYTHON=C:\Users\mail\AppData\Local\Python\pythoncore-3.14-64\python.exe
set FRONTEND_DIR=%~dp0frontend
set BACKEND_DIR=%~dp0backend

:: Alten Prozess auf Port 8000 beenden falls vorhanden
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING" 2^>nul') do (
    echo Beende alten Prozess auf Port 8000 ^(PID: %%a^)
    taskkill /PID %%a /F >nul 2>&1
)

:: ── React Frontend bauen ─────────────────────────────────────────────────
echo [1/2] Baue React-Frontend ^(npm run build^)...
cd /d "%FRONTEND_DIR%"
call npm run build
if errorlevel 1 (
    echo.
    echo FEHLER: npm run build ist fehlgeschlagen!
    pause
    exit /b 1
)
echo Frontend-Build erfolgreich!
echo.

:: ── Backend starten (liefert auch das Frontend aus) ───────────────────────
echo [2/2] Starte Backend auf http://localhost:8000 ...
echo       Oeffne im Browser: http://localhost:8000
echo.
cd /d "%BACKEND_DIR%"
"%PYTHON%" main.py
pause
