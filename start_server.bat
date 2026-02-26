@echo off
echo ================================================
echo  Gesichtserkennung AI - Start
echo ================================================
echo.

set PROJECT_DIR=%~dp0
set BACKEND_DIR=%PROJECT_DIR%backend
set FRONTEND_DIR=%PROJECT_DIR%frontend
set VENV_DIR=%PROJECT_DIR%.venv
set VENV_PYTHON=%VENV_DIR%\Scripts\python.exe
set VENV_PIP=%VENV_DIR%\Scripts\pip.exe
set VENV_ACTIVATE=%VENV_DIR%\Scripts\activate.bat

:: ── Python suchen ────────────────────────────────────────────────────────────
:: Zuerst system python3, dann python prüfen
set PYTHON_EXE=
for %%P in (python3.exe python.exe) do (
    if not defined PYTHON_EXE (
        where %%P >nul 2>&1 && set PYTHON_EXE=%%P
    )
)
:: Fallback: bekannte Installationspfade
if not defined PYTHON_EXE (
    if exist "C:\Users\mail\AppData\Local\Python\pythoncore-3.14-64\python.exe" (
        set PYTHON_EXE=C:\Users\mail\AppData\Local\Python\pythoncore-3.14-64\python.exe
    )
)
if not defined PYTHON_EXE (
    echo FEHLER: Python wurde nicht gefunden!
    echo Bitte Python installieren: https://www.python.org/downloads/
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

:: ── .venv aktivieren ────────────────────────────────────────────────────────
call "%VENV_ACTIVATE%"
echo [venv] Aktiviert.

:: ── requirements.txt installieren / aktualisieren ──────────────────────────
echo.
echo [pip] Installiere / aktualisiere Pakete aus requirements.txt ...
"%VENV_PIP%" install --upgrade pip --quiet
"%VENV_PIP%" install -r "%BACKEND_DIR%\requirements.txt" --quiet
if errorlevel 1 (
    echo.
    echo FEHLER: pip install fehlgeschlagen!
    echo Versuche es erneut mit Ausgabe:
    "%VENV_PIP%" install -r "%BACKEND_DIR%\requirements.txt"
    pause
    exit /b 1
)
echo [pip] Pakete aktuell!

:: ── Alten Prozess auf Port 8000 beenden ─────────────────────────────────────
echo.
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING" 2^>nul') do (
    echo [Port] Beende alten Prozess auf Port 8000 ^(PID: %%a^)
    taskkill /PID %%a /F >nul 2>&1
)

:: ── React Frontend bauen ─────────────────────────────────────────────────────
echo [1/2] Baue React-Frontend ...
cd /d "%FRONTEND_DIR%"
call npm install --silent 2>nul
call npm run build
if errorlevel 1 (
    echo.
    echo FEHLER: npm run build ist fehlgeschlagen!
    pause
    exit /b 1
)
echo [1/2] Frontend-Build erfolgreich!

:: ── Backend starten ──────────────────────────────────────────────────────────
echo.
echo [2/2] Starte Backend auf http://localhost:8000 ...
echo       Seite im Browser aufrufen: http://localhost:8000
echo       Server stoppen: STRG+C druecken
echo.

:: Browser nach kurzer Verzögerung öffnen
start "" cmd /c "timeout /t 5 /nobreak >nul && start http://localhost:8000"

cd /d "%BACKEND_DIR%"
"%VENV_PYTHON%" main.py

echo.
echo Server beendet.
pause
