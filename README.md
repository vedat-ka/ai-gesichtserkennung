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
| 4 | **Live-Kamera Überwachung** | Echtzeit-Erkennung per Webcam oder RTSP-Stream |
| 5 | **Alle Gesichter im Video erkennen** | Jedes Gesicht im Video mit rotem Rahmen markieren |
| 6 | **Alle Gesichter im Bild erkennen** | Alle Gesichter in einem Foto mit Bounding Boxes anzeigen |

### Weitere Eigenschaften
- ⚡ **GPU-Beschleunigung** via `onnxruntime-directml` (Intel Arc / AMD / NVIDIA über DirectX 12)
- 🖥️ **CPU-Fallback** automatisch wenn kein kompatibler GPU vorhanden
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
| **GPU** | Optional – unter Windows via DirectML, unter Linux standardmäßig CPU |
| **FFmpeg** | Für H.264-Videokonvertierung, am besten im System-`PATH` |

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
1. Python suchen (PATH, bekannte Pfade)
2. `.venv` virtuelle Umgebung erstellen
3. `.venv` aktivieren
4. Alle Pakete aus `backend/requirements.txt` installieren (plattformabhaengig)
5. React-Frontend bauen (`npm install` + `npm run build`)
6. Backend starten → Browser öffnet automatisch `http://localhost:8000`

**Ab dem zweiten Start** wird nur noch geprüft ob neue Pakete installiert werden müssen – startet deutlich schneller.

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

### FFmpeg-Pfad anpassen
FFmpeg wird automatisch ueber den System-`PATH` erkannt.

Linux Beispiel:
```bash
sudo apt install ffmpeg
```

Falls FFmpeg an einem Sonderpfad liegt, kann vor dem Start ein Override gesetzt werden:
```bash
FFMPEG_PATH=/pfad/zu/ffmpeg ./start_server.sh
```

FFmpeg herunterladen: https://ffmpeg.org/download.html
Ohne FFmpeg funktioniert die Videokonvertierung nicht (Browser kann das rohe mp4v-Format nicht abspielen).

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

> **Hinweis:** Unter Windows wird `onnxruntime-directml` installiert. Unter Linux wird standardmaessig `onnxruntime` (CPU) installiert. Fuer CUDA kann spaeter manuell auf `onnxruntime-gpu` gewechselt werden.

---

## 🔌 API-Übersicht

| Methode | Endpunkt | Beschreibung |
|---|---|---|
| `GET` | `/gpu_info` | Aktiver Provider & verfügbare Anbieter |
| `POST` | `/match_faces` | Zwei Bilder vergleichen |
| `POST` | `/find_face_in_group` | Person in Gruppenbilder suchen |
| `POST` | `/find_face_in_video` | Person in Video suchen (async Job) |
| `POST` | `/detect_faces_in_video` | Alle Gesichter in Video erkennen (async Job) |
| `POST` | `/detect_faces_in_image` | Alle Gesichter in Bild erkennen (async Job) |
| `GET` | `/job_status/{job_id}` | Fortschritt eines laufenden Jobs |
| `GET` | `/job_result/{job_id}` | Ergebnis eines fertigen Jobs |
| `POST` | `/set_live_target` | Zielperson für Live-Kamera setzen |
| `GET` | `/video_feed` | MJPEG Live-Stream |
| `GET` | `/results` | Liste aller gespeicherten Ergebnisse |
| `GET` | `/results/{filename}` | Gespeicherte Datei abrufen |
| `DELETE` | `/results/{filename}` | Gespeicherte Datei löschen |

---

## 🧠 KI-Modell

Verwendet wird **InsightFace buffalo_l**:
- Automatisch heruntergeladen beim ersten Start nach `~/.insightface/models/buffalo_l/`
- 5 ONNX-Modelle: Detektion, 2D/3D Landmarks, Alter/Geschlecht, Gesichts-Embedding (512-dim)
- Ähnlichkeitsschwelle: **0.45** (Video-Suche) / **0.5** (Bild-Vergleich)

---

## 🐛 Häufige Probleme

**PC friert beim Video ein**
→ Behoben: Video-Jobs laufen in separaten Prozessen (`multiprocessing.Process`), kein GIL-Blockade mehr.

**"Kein Video im unterstützten Format"**
→ Prüfen, ob `ffmpeg` im PATH liegt oder `FFMPEG_PATH` gesetzt ist. Ohne FFmpeg kann kein H.264-Video erzeugt werden.

**GPU wird nicht erkannt**
→ Unter Windows muss `onnxruntime-directml` installiert sein und die GPU DirectX 12 unterstützen. Unter Linux laeuft die App standardmaessig im CPU-Modus; fuer CUDA ist ein separates `onnxruntime-gpu`-Setup noetig.

**Seite nach Reload nicht erreichbar**
→ Nur `start_server.bat` oder `start_server.sh` verwenden. Die App läuft ausschließlich auf `http://localhost:8000` – kein separater Dev-Server nötig.

**Erster Start sehr langsam**
→ Beim ersten Start werden alle Python-Pakete (~500 MB) und die InsightFace-Modelle (~300 MB) heruntergeladen.
