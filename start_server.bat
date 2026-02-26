@echo off
setlocal enabledelayedexpansion
echo ================================================
echo  Gesichtserkennung AI - Start
echo ================================================
echo.

set PROJECT_DIR=%~dp0
set BACKEND_DIR=%PROJECT_DIR%backend
set FRONTEND_DIR=%PROJECT_DIR%frontend
set VENV_DIR=%PROJECT_DIR%.venv
set VENV_PYTHON=%VENV_DIR%\Scripts\python.exe
set VENV_ACTIVATE=%VENV_DIR%\Scripts\activate.bat

:: ── Python suchen ────────────────────────────────────────────────────────────
set PYTHON_EXE=
for %%P in (python3.exe python.exe) do (
    if not defined PYTHON_EXE (
        where %%P >nul 2>&1 && set PYTHON_EXE=%%P
    )
)
if not defined PYTHON_EXE (
    if exist "C:\Users\mail\AppData\Local\Python\pythoncore-3.14-64\python.exe" (
        set PYTHON_EXE=C:\Users\mail\AppData\Local\Python\pythoncore-3.14-64\python.exe
    )
)
if not defined PYTHON_EXE (
    echo FEHLER: Python wurde nicht gefunden!
    pause
    exit /b 1
)
echo [Python] Verwende: %PYTHON_EXE%

:: ── .venv erstellen (einmalig) ───────────────────────────────────────────────
if not exist "%VENV_ACTIVATE%" (
    echo [venv] Erstelle virtuelle Umgebung in .venv ...
    "%PYTHON_EXE%" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo FEHLER: Konnte .venv nicht erstellen!
        pause
        exit /b 1
    )
    echo [venv] Virtuelle Umgebung erstellt!
) else (
    echo [venv] Vorhandene .venv gefunden.
)

:: ── .venv aktivieren ─────────────────────────────────────────────────────────
call "%VENV_ACTIVATE%"
echo [venv] Aktiviert.

:: ── requirements.txt installieren ────────────────────────────────────────────
echo.
echo [pip] Installiere / aktualisiere Pakete aus requirements.txt ...
"%VENV_PYTHON%" -m pip install -r "%BACKEND_DIR%\requirements.txt" --quiet --no-warn-script-location
if errorlevel 1 (
    echo.
    echo FEHLER: pip install fehlgeschlagen! Ausgabe:
    "%VENV_PYTHON%" -m pip install -r "%BACKEND_DIR%\requirements.txt"
    pause
    exit /b 1
)
echo [pip] Pakete aktuell!

:: ── Alten Prozess auf Port 8000 beenden ──────────────────────────────────────
echo.
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING" 2^>nul') do (
    echo [Port] Beende alten Prozess auf Port 8000 ^(PID: %%a^)
    taskkill /PID %%a /F >nul 2>&1
)

:: ── React Frontend bauen (nur wenn noetig) ───────────────────────────────────
set NEEDS_INSTALL=0
set NEEDS_BUILD=0

if not exist "%FRONTEND_DIR%\node_modules" set NEEDS_INSTALL=1
if not exist "%FRONTEND_DIR%\build\index.html" set NEEDS_BUILD=1

:: App.js Zeitstempel mit build\index.html vergleichen
if "!NEEDS_BUILD!"=="0" (
    for %%A in ("%FRONTEND_DIR%\src\App.js") do set SRC_TIME=%%~tA
    for %%B in ("%FRONTEND_DIR%\build\index.html") do set BUILD_TIME=%%~tB
    if "!SRC_TIME!" GTR "!BUILD_TIME!" set NEEDS_BUILD=1
)

if "!NEEDS_INSTALL!"=="1" (
    echo [1/2] Installiere npm-Pakete ^(einmalig^)...
    cd /d "%FRONTEND_DIR%"
    set CI=false
    set BROWSER=none
    npm install --silent
    if errorlevel 1 (
        echo FEHLER: npm install fehlgeschlagen!
        pause
        exit /b 1
    )
    set NEEDS_BUILD=1
)

if "!NEEDS_BUILD!"=="1" (
    echo [1/2] Baue React-Frontend...
    cd /d "%FRONTEND_DIR%"
    set CI=false
    set BROWSER=none
    npm run build
    if errorlevel 1 (
        echo FEHLER: npm run build fehlgeschlagen!
        pause
        exit /b 1
    )
    echo [1/2] Frontend-Build erfolgreich!
) else (
    echo [1/2] Frontend bereits aktuell ^(kein Rebuild noetig^).
)

:: ── Backend starten ───────────────────────────────────────────────────────────
echo.
echo [2/2] Starte Backend auf http://localhost:8000 ...
echo       Browser aufrufen: http://localhost:8000
echo       Stoppen: STRG+C
echo.

start "" cmd /c "timeout /t 5 /nobreak >nul && start http://localhost:8000"

cd /d "%BACKEND_DIR%"
"%VENV_PYTHON%" main.py

echo.
echo Server beendet.
pause
