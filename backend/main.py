import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, StreamingResponse
from insightface.app import FaceAnalysis
import tempfile
import os

app = FastAPI()

# CORS aktivieren
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Globale Variable für die Modelle
face_apps = {}
# Globale Variable für das Live-Target (einfache Lösung für Single-User)
current_live_target_embedding = None

def get_face_app(model_name: str):
    """Lädt das Modell bei Bedarf oder gibt das bereits geladene zurück."""
    if model_name not in face_apps:
        print(f"Lade Modell '{model_name}'...")
        app_instance = FaceAnalysis(name=model_name, providers=['CPUExecutionProvider'])
        app_instance.prepare(ctx_id=0, det_size=(640, 640))
        face_apps[model_name] = app_instance
        print(f"Modell '{model_name}' erfolgreich geladen!")
    return face_apps[model_name]

# Lade Standardmodell beim Start
get_face_app('buffalo_l')

def get_faces_from_frame(frame: np.ndarray, model_name='buffalo_l'):
    """Analysiert einen einzelnen Frame (numpy array) und gibt Gesichter zurück."""
    app_instance = get_face_app(model_name)
    faces = app_instance.get(frame)
    return faces

def get_faces_from_bytes(image_bytes, model_name='buffalo_l'):
    """Analysiert ein Bild aus Bytes und gibt Gesichter zurück."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild konnte nicht gelesen werden.")
    return get_faces_from_frame(img, model_name)

def process_image(image_bytes, model_name='buffalo_l'):
    """Extrahiert das größte Gesicht aus einem Bild (bytes)."""
    faces = get_faces_from_bytes(image_bytes, model_name)
    if len(faces) == 0:
        raise ValueError("Kein Gesicht auf dem Bild gefunden!")
    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)
    return faces[0].embedding

@app.post("/match_faces")
async def match_faces(
    image1: UploadFile = File(...), 
    image2: UploadFile = File(...),
    model_name: str = Form("buffalo_l")
):
    try:
        bytes1 = await image1.read()
        bytes2 = await image2.read()
        vec1 = process_image(bytes1, model_name)
        vec2 = process_image(bytes2, model_name)
        cos_sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        threshold = 0.5
        is_match = bool(cos_sim > threshold)
        return {
            "match": is_match,
            "similarity_score": round(float(cos_sim), 4),
            "status": "success",
            "model_used": model_name
        }
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/find_face_in_group")
async def find_face_in_group(
    target_image: UploadFile = File(...), 
    group_image: UploadFile = File(...),
    model_name: str = Form("buffalo_l")
):
    try:
        target_bytes = await target_image.read()
        group_bytes = await group_image.read()
        target_embedding = process_image(target_bytes, model_name)
        group_faces = get_faces_from_bytes(group_bytes, model_name)
        
        if len(group_faces) == 0:
             return {"status": "error", "message": "Keine Gesichter im Gruppenbild gefunden!"}

        matches = []
        threshold = 0.5 
        for face in group_faces:
            cos_sim = np.dot(target_embedding, face.embedding) / (np.linalg.norm(target_embedding) * np.linalg.norm(face.embedding))
            if cos_sim > threshold:
                matches.append({
                    "bbox": [int(b) for b in face.bbox.tolist()],
                    "similarity_score": round(float(cos_sim), 4)
                })
        
        matches = sorted(matches, key=lambda x: x["similarity_score"], reverse=True)
        return {
            "status": "success",
            "matches_found": len(matches),
            "matches": matches,
            "model_used": model_name
        }
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/find_face_in_video")
async def find_face_in_video(
    target_image: UploadFile = File(...),
    video_file: UploadFile = File(...),
    model_name: str = Form("buffalo_l")
):
    try:
        target_bytes = await target_image.read()
        target_embedding = process_image(target_bytes, model_name)

        filename = video_file.filename
        file_ext = os.path.splitext(filename)[1]
        if not file_ext: file_ext = ".mp4"

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_video:
            content = await video_file.read()
            tmp_video.write(content)
            tmp_video_path = tmp_video.name
        
        cap = cv2.VideoCapture(tmp_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=500, detail=f"Videodatei ({file_ext}) konnte nicht geöffnet werden.")

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

        threshold = 0.5
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            if frame_count % 3 == 0:
                faces = get_faces_from_frame(frame, model_name)
                for face in faces:
                    cos_sim = np.dot(target_embedding, face.embedding) / (np.linalg.norm(target_embedding) * np.linalg.norm(face.embedding))
                    if cos_sim > threshold:
                        bbox = [int(b) for b in face.bbox.tolist()]
                        x1, y1, x2, y2 = bbox
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        score_text = f"{(cos_sim * 100):.1f}%"
                        cv2.putText(frame, score_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            out.write(frame)
            frame_count += 1

        cap.release()
        out.release()
        os.unlink(tmp_video_path)

        return FileResponse(output_path, media_type="video/mp4", filename="result.mp4")

    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- LIVE STREAMING FUNKTIONEN ---

@app.post("/set_live_target")
async def set_live_target(
    target_image: UploadFile = File(...),
    model_name: str = Form("buffalo_l")
):
    global current_live_target_embedding
    try:
        target_bytes = await target_image.read()
        current_live_target_embedding = process_image(target_bytes, model_name)
        return {"status": "success", "message": "Zielperson für Live-Stream gesetzt."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def generate_frames(rtsp_url: str, model_name: str):
    # Versuche, die URL als Integer zu parsen (für Webcam Index 0, 1 etc.)
    if rtsp_url.isdigit():
        rtsp_url = int(rtsp_url)
        
    cap = cv2.VideoCapture(rtsp_url)
    
    if not cap.isOpened():
        print(f"Fehler: Konnte Kamera {rtsp_url} nicht öffnen.")
        return

    threshold = 0.5
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        # Wenn ein Ziel gesetzt ist, suche danach
        if current_live_target_embedding is not None:
            # Performance: Bild verkleinern für schnellere Erkennung?
            # frame_small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            
            try:
                faces = get_faces_from_frame(frame, model_name)
                for face in faces:
                    cos_sim = np.dot(current_live_target_embedding, face.embedding) / (np.linalg.norm(current_live_target_embedding) * np.linalg.norm(face.embedding))
                    
                    if cos_sim > threshold:
                        bbox = [int(b) for b in face.bbox.tolist()]
                        x1, y1, x2, y2 = bbox
                        # Zeichne Box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        # Zeichne Text
                        cv2.putText(frame, f"MATCH: {(cos_sim*100):.1f}%", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            except Exception as e:
                print(f"Fehler bei Erkennung: {e}")

        # Frame zu JPEG kodieren
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        # MJPEG Stream Format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
async def video_feed(url: str, model_name: str = "buffalo_l"):
    return StreamingResponse(generate_frames(url, model_name), media_type="multipart/x-mixed-replace; boundary=frame")
