# 🎭 AI Gesichtserkennung

Eine lokale Web-App zur KI-gestützten Gesichtserkennung – läuft vollständig auf dem eigenen PC, keine Cloud, keine Daten verlassen das System.

Unterstützt **Windows** mit **Intel Arc**, **AMD** und **NVIDIA GPUs** über DirectML sowie **Linux** im CPU-Modus als Fallback. CUDA kann unter Linux optional manuell nachgerüstet werden.

---

## ✨ Features

| # | Funktion | Beschreibung |
|---|---|---|
| 1 | **Gesichter vergleichen** | Zwei Bilder hochladen → Ähnlichkeitswert in % |
| 2 | **Person im Gruppenbild finden** | Zielperson in einem Gruppenfoto lokalisieren (Bounding Boxes) |
| 3 | **Person im Video finden** | Zielperson frame-by-frame im Video markieren, mit Fortschrittsanzeige |
| 4 | **Live-Kamera Überwachung** | Echtzeit-Erkennung per Direkt-Webcam (`getUserMedia` + Canvas-Overlay) oder RTSP-Stream |
| 5 | **Alle Gesichter im Video erkennen** | Jedes Gesicht im Video mit rotem Rahmen markieren |
| 6 | **Alle Gesichter im Bild erkennen** | Alle Gesichter in einem Foto mit Bounding Boxes anzeigen |

### Weitere Eigenschaften
- ⚡ **GPU-Beschleunigung** via `onnxruntime-directml` (Intel Arc / AMD / NVIDIA über DirectX 12) + Hardware-Video-Encoding (`h264_qsv` mit `libx264`-Fallback)
- 🚀 **Modell-Caching & Warmup** – KI-Modell wird einmal beim Serverstart im Hintergrund geladen und für alle Anfragen wiederverwendet
- 🎥 **Latenzarme Live-Kamera** – lokale Webcams laufen direkt im Browser mit nativen 30–60 FPS; nur Erkennungs-Koordinaten (JSON) werden über ein `<canvas>`-Overlay gezeichnet (RTSP-Streams laufen über entkoppeltes MJPEG)
- 🖥️ **CPU-Fallback** automatisch wenn keine kompatible GPU vorhanden
- 📂 **Ergebnis-Galerie** – alle verarbeiteten Bilder & Videos dauerhaft gespeichert, per Dropdown abrufbar
- 🔄 **Browser-Reload-sicher** – laufende Video-Jobs überleben einen Seiten-Reload
- 📤 **Echter Upload-Fortschritt** – Ladebalken auch während des Hochladens
- 🔇 **Kein zweiter Terminal** – Frontend wird statisch vom Backend ausgeliefert (`http://localhost:8000`)

---

## 🖥️ Systemvoraussetzungen

| Anforderung | Details |
|---|---|
| **Betriebssystem** | Windows 10 / 11 (64-Bit) oder Linux x86_64 |
| **Python** | 3.10 – 3.13 empfohlen (3.14 experimentell) |
| **Node.js** | 18 oder neuer (für den Frontend-Build) |
| **RAM** | Mindestens 8 GB (16 GB empfohlen bei Videoverarbeitung) |
| **GPU** | Optional – unter Windows via DirectML (Intel Arc / AMD / NVIDIA, DirectX 12), unter Linux standardmäßig CPU |
| **FFmpeg** | Für H.264-Videokonvertierung (automatisch über `PATH`, `FFMPEG_PATH` oder unter Windows via WinGet erkannt) |

---

## 🚀 Installation & Start

### 1. Repository klonen
```bash
git clone <repo-url>
cd ai-gesichtserkennung
```

### 2. Node.js installieren
Falls noch nicht vorhanden: https://nodejs.org/

### 3. Starten – alles automatisch
Unter **Windows** per Doppelklick auf:
```
start_server.bat
```

Unter **Linux** im Terminal:
```bash
chmod +x start_server.sh
./start_server.sh
```

Das Skript erledigt beim **ersten Start** automatisch:
1. Funktionsfähiges Python suchen (`python.exe` / `python3`, bekannte Pfade – unter Windows werden Microsoft-Store-Platzhalter automatisch übersprungen)
2. `.venv` virtuelle Umgebung erstellen & aktivieren
3. Alle Pakete aus `backend/requirements.txt` installieren (plattformabhängig; unter Windows wird `onnxruntime-directml` automatisch sichergestellt)
4. React-Frontend bauen (`npm install` + `npm run build`)
5. Backend starten → wartet bis Port `8000` erreichbar ist und öffnet automatisch `http://localhost:8000`

**Ab dem zweiten Start** werden Pakete & DirectML-GPU-Support blitzschnell geprüft und unnötige Installationen/Rebuilds übersprungen.

### 4. App öffnen
```
http://localhost:8000
```

---

## 📁 Projektstruktur

```
ai-gesichtserkennung/
├── start_server.bat          ← Alles-in-einem Startskript
├── start_server.sh           ← Linux-Startskript
├── .venv/                    ← Virtuelle Python-Umgebung (wird automatisch erstellt)
│
├── backend/
│   ├── main.py               ← FastAPI Server (API + statisches Frontend)
│   ├── requirements.txt      ← Python-Abhängigkeiten
│   └── results/              ← Gespeicherte Ergebnis-Bilder & Videos
│       └── results_meta.json ← Index aller gespeicherten Ergebnisse
│
└── frontend/
    ├── src/
    │   └── App.js            ← React Single-Page-App
    ├── public/
    └── build/                ← Produktions-Build (wird von Backend ausgeliefert)
```

---

## ⚙️ Konfiguration

### FFmpeg & Hardware-Encoding
FFmpeg wird beim Start automatisch erkannt (zuerst über `FFMPEG_PATH`, dann im System-`PATH`, unter Windows zusätzlich im WinGet-Paketordner `%LOCALAPPDATA%\Microsoft\WinGet\Packages`).

- **Windows:** `winget install Gyan.FFmpeg` oder Download über https://ffmpeg.org/download.html
- **Linux:**
  ```bash
  sudo apt install ffmpeg
  ```
- **Sonderpfad (optional):**
  ```bash
  FFMPEG_PATH=/pfad/zu/ffmpeg ./start_server.sh
  ```
- Beim H.264-Re-Encoding wird zuerst **Intel Quick Sync (`h264_qsv`)** genutzt; falls nicht verfügbar, erfolgt ein automatischer Fallback auf Software-Encoding (`libx264`).
- Ohne FFmpeg kann kein browserkompatibles H.264-Video erzeugt werden.

### GPU-Provider
Der aktive Provider wird beim Start automatisch angezeigt:
- `⚡ GPU aktiv – DmlExecutionProvider` → Intel Arc / AMD / NVIDIA über DirectX 12
- `⚡ GPU aktiv – CUDAExecutionProvider` → optional unter Linux/Windows mit separatem CUDA-Setup
- `🖥️ CPU Modus – CPUExecutionProvider` → kein kompatibler GPU erkannt

Reihenfolge der Auswahl: `DmlExecutionProvider` → `CUDAExecutionProvider` → `CPUExecutionProvider`

---

## 📦 Python-Abhängigkeiten (`backend/requirements.txt`)

```
fastapi
uvicorn
python-multipart
opencv-python
numpy
insightface
onnxruntime-directml; platform_system == "Windows"
onnxruntime; platform_system != "Windows"
```

> **Hinweis:** Unter Windows wird `onnxruntime-directml` installiert (da `insightface` CPU-`onnxruntime` als Abhängigkeit mitzieht, prüft `start_server.bat` automatisch auf `DmlExecutionProvider` und stellt bei Bedarf `onnxruntime-directml` sauber wieder her). Unter Linux wird standardmäßig `onnxruntime` (CPU) installiert; für CUDA kann später manuell auf `onnxruntime-gpu` gewechselt werden.

---

## 🔌 API-Übersicht

| Methode | Endpunkt | Beschreibung |
|---|---|---|
| `GET` | `/gpu_info` | Aktiver Provider & verfügbare Anbieter |
| `POST` | `/shutdown` | Alle Kamera-/Video-Prozesse und Server sauber beenden (schließt Konsole automatisch) |
| `POST` | `/match_faces` | Zwei Bilder vergleichen |
| `POST` | `/find_face_in_group` | Person in Gruppenbilder suchen |
| `POST` | `/find_face_in_video` | Person in Video suchen (async Job) |
| `POST` | `/detect_faces_in_video` | Alle Gesichter in Video erkennen (async Job) |
| `POST` | `/detect_faces_in_image` | Alle Gesichter in Bild erkennen (async Job) |
| `GET` | `/job_status/{job_id}` | Fortschritt eines laufenden Jobs |
| `GET` | `/job_result/{job_id}` | Ergebnis eines fertigen Jobs |
| `POST` | `/set_live_target` | Zielperson für Live-Kamera setzen |
| `POST` | `/analyze_live_frame` | Einzelnes Browser-Webcam-Frame analysieren (JSON-Koordinaten + Laufzeit) |
| `GET` | `/video_feed` | Entkoppelter MJPEG Live-Stream (RTSP / Fallback) |
| `POST` | `/stop_live_stream` | Aktiven Server-Kamera-Stream beenden & Kamera freigeben |
| `GET` | `/results` | Liste aller gespeicherten Ergebnisse |
| `GET` | `/results/{filename}` | Gespeicherte Datei abrufen |
| `DELETE` | `/results/{filename}` | Gespeicherte Datei löschen |

---

## 🧠 KI-Modell

Verwendet wird **InsightFace buffalo_l**:
- Automatisch heruntergeladen beim ersten Start nach `~/.insightface/models/buffalo_l/`
- Es werden nur die jeweils benötigten Teilmodelle geladen/ausgeführt (`detection` + `recognition` für Vergleich, Gruppensuche, Video-Suche und Live-Kamera; nur `detection` für *Alle Gesichter erkennen*)
- Ein gemeinsam gecachtes Modell mit DirectML-stabilen `SessionOptions` (`enable_mem_pattern=False`, `ORT_SEQUENTIAL`) und globalem Lock verhindert wiederholtes Laden und GPU-Abstürze
- Ähnlichkeitsschwelle: **0.45** (Video-Suche) / **0.5** (Bild-Vergleich & Live-Kamera)

---

## 🐛 Häufige Probleme

**PC friert beim Video ein**
→ Behoben: Video-Jobs laufen in separaten Prozessen (`multiprocessing.Process`), kein GIL-Blockade mehr.

**„Python was not found“ / Microsoft-Store-Meldung beim Start**
→ Behoben: `start_server.bat` testet gefundene Python-Binaries direkt mit `import sys, venv` und überspringt Windows-Store-App-Aliase (`WindowsApps`) automatisch.

**"Kein Video im unterstützten Format"**
→ Prüfen, ob `ffmpeg` installiert und im `PATH` liegt (z. B. `winget install Gyan.FFmpeg` / `sudo apt install ffmpeg`) oder `FFMPEG_PATH` gesetzt ist. Ohne FFmpeg kann kein H.264-Video erzeugt werden.

**GPU wird nicht erkannt**
→ Unter Windows prüft `start_server.bat` automatisch auf `DmlExecutionProvider` und entfernt ggf. das kollidierende CPU-`onnxruntime`-Paket (DirectX 12 erforderlich). Unter Linux läuft die App standardmäßig im CPU-Modus; für CUDA ist ein separates `onnxruntime-gpu`-Setup nötig.

**Seite nach Reload nicht erreichbar**
→ Nur `start_server.bat` oder `start_server.sh` verwenden. Die App läuft ausschließlich auf `http://localhost:8000` – kein separater Dev-Server nötig.

**Erster Start sehr langsam**
→ Beim ersten Start werden alle Python-Pakete (~500 MB) und die InsightFace-Modelle (~300 MB) heruntergeladen.
