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
set "PYTHON_EXE="
set "PYTHON_VER="

for /f "delims=" %%P in ('where python.exe 2^>nul') do (
    if not defined PYTHON_EXE call :check_python "%%P"
)

if not defined PYTHON_EXE (
    for %%V in (311 310 312 313) do (
        if not defined PYTHON_EXE if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" (
            call :check_python "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
        )
        if not defined PYTHON_EXE if exist "C:\Python%%V\python.exe" (
            call :check_python "C:\Python%%V\python.exe"
        )
    )
)

if not defined PYTHON_EXE (
    for /f "delims=" %%P in ('where python3.exe 2^>nul') do (
        if not defined PYTHON_EXE call :check_python "%%P"
    )
)

if not defined PYTHON_EXE (
    echo FEHLER: Kein funktionsfaehiges Python gefunden.
    echo Bitte Python 3.10 - 3.13 von https://www.python.org/downloads/ installieren.
    pause
    exit /b 1
)
echo [Python] Verwende: %PYTHON_EXE% ^(%PYTHON_VER%^)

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

:: ── Alten Prozess auf Port 8000 beenden (sprachunabhaengig, vor pip) ───────────
echo.
set "PORT_KILLED=0"
for /f "delims=" %%a in ('powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique" 2^>nul') do (
    if not "%%a"=="0" (
        echo [Port] Beende alten Prozess auf Port 8000 ^(PID: %%a^)
        taskkill /PID %%a /F /T >nul 2>&1
        set "PORT_KILLED=1"
    )
)
if "!PORT_KILLED!"=="0" (
    for /f "tokens=5" %%a in ('netstat -ano ^| findstr /L /C:":8000 " ^| findstr /L /C:"0.0.0.0:0" /C:"[::]:0" 2^>nul') do (
        if not "%%a"=="0" (
            echo [Port] Beende alten Prozess auf Port 8000 ^(PID: %%a^)
            taskkill /PID %%a /F /T >nul 2>&1
            set "PORT_KILLED=1"
        )
    )
)
if "!PORT_KILLED!"=="1" timeout /t 1 /nobreak >nul

:: ── requirements.txt installieren ────────────────────────────────────────────
echo.
"%VENV_PYTHON%" -c "import fastapi, uvicorn, multipart, cv2, numpy, insightface, onnxruntime as ort; assert 'DmlExecutionProvider' in ort.get_available_providers()" >nul 2>&1
if errorlevel 1 (
    echo [pip] Installiere / aktualisiere Pakete aus requirements.txt ...
    "%VENV_PYTHON%" -m pip install -r "%BACKEND_DIR%\requirements.txt" --quiet --no-warn-script-location
    if errorlevel 1 (
        echo.
        echo FEHLER: pip install fehlgeschlagen! Ausgabe:
        "%VENV_PYTHON%" -m pip install -r "%BACKEND_DIR%\requirements.txt"
        pause
        exit /b 1
    )
    "%VENV_PYTHON%" -c "import onnxruntime as ort; assert 'DmlExecutionProvider' in ort.get_available_providers()" >nul 2>&1
    if errorlevel 1 (
        echo [pip] Aktiviere DirectML GPU-Support ^(onnxruntime-directml^)...
        "%VENV_PYTHON%" -m pip uninstall -y onnxruntime >nul 2>&1
        "%VENV_PYTHON%" -m pip install --force-reinstall --no-deps onnxruntime-directml --quiet --no-warn-script-location
    )
    echo [pip] Pakete aktuell!
) else (
    echo [pip] Pakete ^& GPU-Support ^(DirectML^) bereits bereit!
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
    call npm install --silent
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
    call npm run build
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

start "" /b powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', 8000); $c.Close(); Start-Process 'http://localhost:8000'; break } catch { Start-Sleep -Milliseconds 500 } }"

cd /d "%BACKEND_DIR%"
"%VENV_PYTHON%" main.py
set "SERVER_EXIT=%ERRORLEVEL%"

if not "%SERVER_EXIT%"=="0" (
    echo.
    echo Server wurde mit Fehlercode %SERVER_EXIT% beendet.
    pause
    exit /b %SERVER_EXIT%
)
exit

:check_python
set "CANDIDATE=%~1"
"%CANDIDATE%" -c "import sys, venv" >nul 2>&1 || exit /b 1
set "PYTHON_EXE=%CANDIDATE%"
for /f "delims=" %%V in ('"%CANDIDATE%" --version 2^>^&1') do set "PYTHON_VER=%%V"
exit /b 0
