import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis
import tempfile
import os
import shutil

app = FastAPI()

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Lade CNN Modelle...")
# Initialize InsightFace
# Using CPUExecutionProvider for compatibility.
app_insight = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app_insight.prepare(ctx_id=0, det_size=(640, 640))
print("Modelle erfolgreich geladen!")

# Global variable for live stream target
live_target_embedding = None

def get_embedding(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild konnte nicht gelesen werden.")
    
    faces = app_insight.get(img)
    if not faces:
        raise ValueError("Kein Gesicht auf dem Bild gefunden!")
    
    # Return the largest face
    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)
    return faces[0].embedding

def get_faces(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild konnte nicht gelesen werden.")
    
    faces = app_insight.get(img)
    return faces, img

@app.post("/match_faces")
async def match_faces(image1: UploadFile = File(...), image2: UploadFile = File(...), model_name: str = Form("buffalo_l")):
    try:
        emb1 = get_embedding(await image1.read())
        emb2 = get_embedding(await image2.read())
        
        sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        threshold = 0.5
        
        return {
            "match": bool(sim > threshold),
            "similarity_score": float(sim),
            "model_used": "buffalo_l",
            "status": "success"
        }
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/find_face_in_group")
async def find_face_in_group(target_image: UploadFile = File(...), group_image: UploadFile = File(...), model_name: str = Form("buffalo_l")):
    try:
        target_emb = get_embedding(await target_image.read())
        faces, _ = get_faces(await group_image.read())
        
        matches = []
        threshold = 0.5
        
        for face in faces:
            sim = np.dot(target_emb, face.embedding) / (np.linalg.norm(target_emb) * np.linalg.norm(face.embedding))
            if sim > threshold:
                matches.append({
                    "bbox": face.bbox.astype(int).tolist(),
                    "similarity_score": float(sim)
                })
        
        return {
            "matches_found": len(matches),
            "matches": matches,
            "model_used": "buffalo_l",
            "status": "success"
        }
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/find_face_in_video")
async def find_face_in_video(target_image: UploadFile = File(...), video_file: UploadFile = File(...), model_name: str = Form("buffalo_l")):
    try:
        target_emb = get_embedding(await target_image.read())
        
        # Save video to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video:
            shutil.copyfileobj(video_file.file, tmp_video)
            tmp_video_path = tmp_video.name
            
        cap = cv2.VideoCapture(tmp_video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Output file
        out_path = os.path.join(tempfile.gettempdir(), "processed_video.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            faces = app_insight.get(frame)
            for face in faces:
                sim = np.dot(target_emb, face.embedding) / (np.linalg.norm(target_emb) * np.linalg.norm(face.embedding))
                if sim > 0.5:
                    box = face.bbox.astype(int)
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                    cv2.putText(frame, f"{sim:.2f}", (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            out.write(frame)
            
        cap.release()
        out.release()
        os.remove(tmp_video_path)
        
        return StreamingResponse(open(out_path, "rb"), media_type="video/mp4")
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/set_live_target")
async def set_live_target(target_image: UploadFile = File(...), model_name: str = Form("buffalo_l")):
    global live_target_embedding
    try:
        live_target_embedding = get_embedding(await target_image.read())
        return {"status": "success", "message": "Target set"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def generate_frames(camera_url):
    global live_target_embedding
    
    # If camera_url is a digit, treat as webcam index
    if camera_url.isdigit():
        camera_url = int(camera_url)
        
    cap = cv2.VideoCapture(camera_url)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        if live_target_embedding is not None:
            faces = app_insight.get(frame)
            for face in faces:
                sim = np.dot(live_target_embedding, face.embedding) / (np.linalg.norm(live_target_embedding) * np.linalg.norm(face.embedding))
                if sim > 0.5:
                    box = face.bbox.astype(int)
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                    cv2.putText(frame, f"MATCH {sim:.2f}", (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.get("/video_feed")
async def video_feed(url: str = "0", model_name: str = "buffalo_l"):
    return StreamingResponse(generate_frames(url), media_type="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
