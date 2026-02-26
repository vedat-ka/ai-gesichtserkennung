import cv2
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
