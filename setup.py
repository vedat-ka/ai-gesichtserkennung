import os
import sys
import subprocess

# --- KONFIGURATION ---
BACKEND_DIR = "backend"
FRONTEND_DIR = "frontend"

# --- DATEI INHALTE ---

REQUIREMENTS_TXT = """fastapi
uvicorn
python-multipart
opencv-python
numpy
insightface
onnxruntime
"""

MAIN_PY = """import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis

app = FastAPI()

# CORS aktivieren
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Lade CNN Modelle...")
# Initialisiere InsightFace (CPU-Fallback für maximale Kompatibilität)
face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=(640, 640))
print("Modelle erfolgreich geladen!")

def process_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Bild konnte nicht gelesen werden.")
        
    faces = face_app.get(img)
    
    if len(faces) == 0:
        raise ValueError("Kein Gesicht auf dem Bild gefunden!")
    if len(faces) > 1:
        faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)
        
    return faces[0].embedding

@app.post("/match_faces")
async def match_faces(image1: UploadFile = File(...), image2: UploadFile = File(...)):
    try:
        bytes1 = await image1.read()
        bytes2 = await image2.read()
        
        vec1 = process_image(bytes1)
        vec2 = process_image(bytes2)
        
        cos_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        threshold = 0.5
        is_match = bool(cos_sim > threshold)
        
        return {
            "match": is_match,
            "similarity_score": round(float(cos_sim), 4),
            "status": "success"
        }
        
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
"""

APP_JS = """import React, { useState } from 'react';

function App() {
  const [image1, setImage1] = useState(null);
  const [image2, setImage2] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const handleMatch = async () => {
    if (!image1 || !image2) {
      setErrorMsg("Bitte lade zuerst beide Bilder hoch!");
      return;
    }

    setLoading(true);
    setErrorMsg("");
    setResult(null);
    
    const formData = new FormData();
    formData.append("image1", image1);
    formData.append("image2", image2);

    try {
      const response = await fetch("http://localhost:8000/match_faces", {
        method: "POST",
        body: formData,
      });
      
      const data = await response.json();
      
      if (data.status === "error") {
        setErrorMsg(data.message);
      } else {
        setResult(data);
      }
    } catch (error) {
      setErrorMsg("Fehler bei der Serververbindung. Läuft das FastAPI Backend?");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: "800px", margin: "0 auto", padding: "40px", fontFamily: "sans-serif", textAlign: "center" }}>
      <h1>Gesichtserkennung AI</h1>
      
      <div style={{ display: "flex", justifyContent: "center", gap: "20px", margin: "30px 0" }}>
        <div style={{ border: "2px dashed #ccc", padding: "20px", borderRadius: "8px", width: "45%" }}>
          <h3>Person A</h3>
          <input type="file" accept="image/*" onChange={(e) => setImage1(e.target.files[0])} />
        </div>
        
        <div style={{ border: "2px dashed #ccc", padding: "20px", borderRadius: "8px", width: "45%" }}>
          <h3>Person B</h3>
          <input type="file" accept="image/*" onChange={(e) => setImage2(e.target.files[0])} />
        </div>
      </div>

      <button 
        onClick={handleMatch} 
        disabled={loading}
        style={{ padding: "12px 24px", fontSize: "16px", cursor: "pointer", backgroundColor: loading ? "#ccc" : "#000", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold" }}
      >
        {loading ? "Modell berechnet..." : "Gesichter vergleichen"}
      </button>

      {errorMsg && (
        <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>
          ⚠️ {errorMsg}
        </div>
      )}

      {result && (
        <div style={{ marginTop: "30px", padding: "25px", backgroundColor: result.match ? "#e6fffa" : "#fff5f5", border: result.match ? "2px solid #38b2ac" : "2px solid #fc8181", borderRadius: "8px" }}>
          <h2>{result.match ? "✅ Match! Es ist dieselbe Person." : "❌ Kein Match. Unterschiedliche Personen."}</h2>
          <p style={{ fontSize: "18px" }}>
            CNN Ähnlichkeits-Score: <strong>{(result.similarity_score * 100).toFixed(2)}%</strong>
          </p>
        </div>
      )}
    </div>
  );
}

export default App;
"""

PACKAGE_JSON = """{
  "name": "frontend",
  "version": "0.1.0",
  "private": true,
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0",
    "react-scripts": "5.0.1"
  },
  "scripts": {
    "start": "react-scripts start",
    "build": "react-scripts build",
    "test": "react-scripts test",
    "eject": "react-scripts eject"
  },
  "eslintConfig": {
    "extends": [
      "react-app",
      "react-app/jest"
    ]
  },
  "browserslist": {
    "production": [
      ">0.2%",
      "not dead",
      "not op_mini all"
    ],
    "development": [
      "last 1 chrome version",
      "last 1 firefox version",
      "last 1 safari version"
    ]
  }
}
"""

INDEX_HTML = """<!DOCTYPE html>
<html lang="de">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Face Match AI</title>
  </head>
  <body>
    <noscript>You need to enable JavaScript to run this app.</noscript>
    <div id="root"></div>
  </body>
</html>
"""

INDEX_JS = """import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
"""

def create_file(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"✅ Datei erstellt: {path}")

def main():
    # Check Python Version Warnung
    if sys.version_info >= (3, 12):
        print("\n⚠️  ACHTUNG: Du nutzt Python 3.12 oder neuer!")
        print("    Viele AI-Bibliotheken (onnxruntime, insightface) benötigen Python 3.10 oder 3.11.")
        print("    Falls die Installation fehlschlägt, installiere bitte Python 3.11.\n")

    # 1. Ordner erstellen
    os.makedirs(BACKEND_DIR, exist_ok=True)
    print(f"✅ Ordner sichergestellt: {BACKEND_DIR}")

    # 2. Backend Dateien schreiben
    create_file(os.path.join(BACKEND_DIR, "requirements.txt"), REQUIREMENTS_TXT)
    create_file(os.path.join(BACKEND_DIR, "main.py"), MAIN_PY)

    # 3. Virtual Environment (.venv) erstellen
    venv_path = os.path.join(BACKEND_DIR, ".venv")
    if not os.path.exists(venv_path):
        print("⏳ Erstelle virtuelle Umgebung (.venv)... das dauert kurz...")
        subprocess.check_call([sys.executable, "-m", "venv", venv_path])
        print(f"✅ Venv erstellt in: {venv_path}")
    else:
        print("ℹ️  Venv existiert bereits.")

    # 4. Frontend Ordner und Struktur erstellen
    FRONTEND_SRC_DIR = os.path.join(FRONTEND_DIR, "src")
    FRONTEND_PUBLIC_DIR = os.path.join(FRONTEND_DIR, "public")
    os.makedirs(FRONTEND_SRC_DIR, exist_ok=True)
    os.makedirs(FRONTEND_PUBLIC_DIR, exist_ok=True)
    print(f"✅ Ordner sichergestellt: {FRONTEND_DIR}, {FRONTEND_SRC_DIR}, {FRONTEND_PUBLIC_DIR}")

    # 5. Frontend Dateien schreiben
    create_file(os.path.join(FRONTEND_DIR, "package.json"), PACKAGE_JSON)
    create_file(os.path.join(FRONTEND_PUBLIC_DIR, "index.html"), INDEX_HTML)
    create_file(os.path.join(FRONTEND_SRC_DIR, "index.js"), INDEX_JS)
    create_file(os.path.join(FRONTEND_SRC_DIR, "App.js"), APP_JS)

    print("\n" + "="*50)
    print("🎉 SETUP ABGESCHLOSSEN! Nächste Schritte:")
    print("="*50)
    
    print("\n1️⃣  Backend installieren:")
    pip_executable = ".venv/bin/pip" if sys.platform != "win32" else ".venv\\Scripts\\pip.exe"
    print(f"    Führe diesen Befehl im Ordner '{BACKEND_DIR}' aus:")
    print(f"    {pip_executable} install -r requirements.txt")

    print("\n2️⃣  Frontend installieren:")
    print(f"    Führe diesen Befehl im Ordner '{FRONTEND_DIR}' aus:")
    print("    npm install")
    
    print("\n3️⃣  Anwendung starten (in 2 separaten Terminals):")
    print(f"    Backend:  cd {BACKEND_DIR} && uvicorn main:app --reload")
    print(f"    Frontend: cd {FRONTEND_DIR} && npm start")

if __name__ == "__main__":
    main()
