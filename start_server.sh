#!/usr/bin/env bash

set -euo pipefail

echo "================================================"
echo " Gesichtserkennung AI - Start (Linux)"
echo "================================================"
echo

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/backend"
FRONTEND_DIR="$PROJECT_DIR/frontend"
VENV_DIR="$PROJECT_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"
VENV_ACTIVATE="$VENV_DIR/bin/activate"
APP_URL="http://localhost:8000"

find_python() {
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return 0
    fi
    if command -v python >/dev/null 2>&1; then
        command -v python
        return 0
    fi
    return 1
}

kill_port_8000() {
    local pids=""

    if command -v lsof >/dev/null 2>&1; then
        pids="$(lsof -tiTCP:8000 -sTCP:LISTEN 2>/dev/null || true)"
    elif command -v fuser >/dev/null 2>&1; then
        pids="$(fuser 8000/tcp 2>/dev/null || true)"
    fi

    if [[ -z "${pids// /}" ]]; then
        return 0
    fi

    for pid in $pids; do
        echo "[Port] Beende alten Prozess auf Port 8000 (PID: $pid)"
        kill -9 "$pid" >/dev/null 2>&1 || true
    done
}

open_browser_when_ready() {
    if ! command -v xdg-open >/dev/null 2>&1; then
        return 0
    fi

    (
        for _ in $(seq 1 20); do
            if command -v curl >/dev/null 2>&1; then
                if ! curl -fsS "$APP_URL" >/dev/null 2>&1; then
                    sleep 1
                    continue
                fi
            fi
            xdg-open "$APP_URL" >/dev/null 2>&1 || true
            exit 0
        done
    ) >/dev/null 2>&1 &
}

PYTHON_EXE="$(find_python || true)"
if [[ -z "$PYTHON_EXE" ]]; then
    echo "FEHLER: Python wurde nicht gefunden!"
    exit 1
fi
echo "[Python] Verwende: $PYTHON_EXE"

if [[ ! -f "$VENV_ACTIVATE" ]]; then
    echo "[venv] Erstelle virtuelle Umgebung in .venv ..."
    "$PYTHON_EXE" -m venv "$VENV_DIR"
    echo "[venv] Virtuelle Umgebung erstellt!"
else
    echo "[venv] Vorhandene .venv gefunden."
fi

# shellcheck disable=SC1090
source "$VENV_ACTIVATE"
echo "[venv] Aktiviert."

echo
echo "[pip] Installiere / aktualisiere Pakete aus requirements.txt ..."
if ! "$VENV_PYTHON" -m pip install -r "$BACKEND_DIR/requirements.txt" --quiet --disable-pip-version-check; then
    echo
    echo "FEHLER: pip install fehlgeschlagen! Ausgabe:"
    "$VENV_PYTHON" -m pip install -r "$BACKEND_DIR/requirements.txt" --disable-pip-version-check
    exit 1
fi
echo "[pip] Pakete aktuell!"

if ! command -v npm >/dev/null 2>&1; then
    echo "FEHLER: npm wurde nicht gefunden! Bitte Node.js 18+ installieren."
    exit 1
fi

echo
kill_port_8000

needs_install=0
needs_build=0

if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
    needs_install=1
fi
if [[ ! -f "$FRONTEND_DIR/build/index.html" ]]; then
    needs_build=1
fi
if [[ "$needs_build" -eq 0 ]] && find "$FRONTEND_DIR/src" "$FRONTEND_DIR/public" -type f -newer "$FRONTEND_DIR/build/index.html" -print -quit | grep -q .; then
    needs_build=1
fi

if [[ "$needs_install" -eq 1 ]]; then
    echo "[1/2] Installiere npm-Pakete (einmalig)..."
    pushd "$FRONTEND_DIR" >/dev/null
    if [[ -f package-lock.json ]]; then
        CI=false BROWSER=none npm ci --silent
    else
        CI=false BROWSER=none npm install --silent
    fi
    popd >/dev/null
    needs_build=1
fi

if [[ "$needs_build" -eq 1 ]]; then
    echo "[1/2] Baue React-Frontend..."
    pushd "$FRONTEND_DIR" >/dev/null
    CI=false BROWSER=none npm run build
    popd >/dev/null
    echo "[1/2] Frontend-Build erfolgreich!"
else
    echo "[1/2] Frontend bereits aktuell (kein Rebuild noetig)."
fi

echo
echo "[2/2] Starte Backend auf $APP_URL ..."
echo "      Browser aufrufen: $APP_URL"
echo "      Stoppen: STRG+C"
echo

open_browser_when_ready

cd "$BACKEND_DIR"
exec "$VENV_PYTHON" main.py