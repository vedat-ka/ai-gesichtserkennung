import cv2
import numpy as np
import json
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, Response, JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from contextlib import asynccontextmanager
import tempfile
import os
import shutil
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import multiprocessing
import uuid
import time
import subprocess
import onnxruntime as ort

FFMPEG_PATH = r"C:\Users\mail\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin\ffmpeg.exe"

# --- Ergebnisse dauerhaft speichern ---
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
RESULTS_META = os.path.join(RESULTS_DIR, "results_meta.json")
os.makedirs(RESULTS_DIR, exist_ok=True)

_results_lock = threading.Lock()

def load_results_meta() -> list:
    if not os.path.exists(RESULTS_META):
        return []
    try:
        with open(RESULTS_META, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def save_results_meta(entries: list):
    with open(RESULTS_META, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

def register_result(filename: str, label: str, media_type: str):
    """Fügt einen neuen Eintrag in die Ergebnisliste ein (Thread-safe)."""
    with _results_lock:
        entries = load_results_meta()
        entries.insert(0, {
            "filename": filename,
            "label": label,
            "media_type": media_type,  # "video/mp4" oder "image/jpeg"
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        # Maximal 100 Einträge behalten
        entries = entries[:100]
        save_results_meta(entries)

def reencode_to_h264(input_path: str) -> str:
    """
    Konvertiert ein OpenCV-mp4v Video in H.264 (browser-kompatibel).
    Gibt den Pfad zur neuen Datei zurück und löscht die Originaldatei.
    """
    out_path = input_path.replace(".mp4", "_h264.mp4")
    cmd = [
        FFMPEG_PATH,
        "-y",                    # überschreiben ohne Nachfrage
        "-i", input_path,
        "-c:v", "libx264",       # H.264 Codec
        "-preset", "fast",       # schnelle Enkodierung
        "-crf", "23",            # Qualität (0=beste, 51=schlechteste)
        "-pix_fmt", "yuv420p",   # Browser-Kompatibilität
        "-movflags", "+faststart", # sofortiges Abspielen im Browser
        "-an",                   # kein Audio (Gesichtserkennung braucht keins)
        out_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        os.remove(input_path)
    except Exception:
        pass
    return out_path

# --- GPU Provider Auswahl ---
# Priorität: DmlExecutionProvider (Intel Arc / AMD / NVIDIA via DirectX12)
#            → Fallback: CPUExecutionProvider
_AVAILABLE_PROVIDERS = ort.get_available_providers()

def _select_provider() -> str:
    priority = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    for p in priority:
        if p in _AVAILABLE_PROVIDERS:
            return p
    return "CPUExecutionProvider"

ACTIVE_PROVIDER = _select_provider()
print(f"[GPU] Verfügbare Provider: {_AVAILABLE_PROVIDERS}")
print(f"[GPU] Aktiver Provider: {ACTIVE_PROVIDER}")

# --- Thread-lokaler Modell-Cache ---
_thread_local = threading.local()

def get_face_app(provider: str = None) -> FaceAnalysis:
    """Gibt eine thread-lokale FaceAnalysis-Instanz zurück (lazy init)."""
    p = provider or ACTIVE_PROVIDER
    key = f"app_{p}"
    if not hasattr(_thread_local, key):
        print(f"[Thread {threading.current_thread().name}] Lade Modell mit {p}...")
        instance = FaceAnalysis(name='buffalo_l', providers=[p, 'CPUExecutionProvider'])
        instance.prepare(ctx_id=0, det_size=(640, 640))
        setattr(_thread_local, key, instance)
        print(f"[Thread {threading.current_thread().name}] Modell geladen ({p}).")
    return getattr(_thread_local, key)

# --- Worker Functions (laufen in Worker-Threads) ---

def get_embedding_task(image_bytes):
    app = get_face_app()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild fehlerhaft")
    faces = app.get(img)
    if not faces:
        raise ValueError("Kein Gesicht gefunden")
    return sorted(
        faces,
        key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]),
        reverse=True
    )[0].embedding

def get_faces_task(image_bytes):
    app = get_face_app()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild fehlerhaft")
    faces = app.get(img)
    result = []
    for face in faces:
        result.append({
            "bbox": face.bbox,
            "embedding": face.embedding
        })
    return result

def process_video_task(target_emb, video_path, out_path):
    app = get_face_app()
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    max_width = 640
    if width > max_width:
        ratio = max_width / width
        new_width = max_width
        new_height = int(height * ratio)
    else:
        new_width, new_height = width, height

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (new_width, new_height))

    frame_count = 0
    detect_interval = 5
    last_faces = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if width > max_width:
            frame = cv2.resize(frame, (new_width, new_height))
        if frame_count % detect_interval == 0:
            last_faces = app.get(frame)
        for face in last_faces:
            sim = np.dot(target_emb, face.embedding) / (
                np.linalg.norm(target_emb) * np.linalg.norm(face.embedding)
            )
            if sim > 0.5:
                box = face.bbox.astype(int)
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                cv2.putText(frame, f"{sim:.2f}", (box[0], box[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    return out_path

def detect_video_task(video_path, out_path, progress_callback=None):
    app = get_face_app()
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    max_width = 640
    if width > max_width:
        ratio = max_width / width
        new_width = max_width
        new_height = int(height * ratio)
    else:
        new_width, new_height = width, height

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (new_width, new_height))

    frame_count = 0
    detect_interval = 5
    last_faces = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if width > max_width:
            frame = cv2.resize(frame, (new_width, new_height))
        if frame_count % detect_interval == 0:
            last_faces = app.get(frame)
        for face in last_faces:
            box = face.bbox.astype(int)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
        out.write(frame)
        frame_count += 1
        if progress_callback and frame_count % 10 == 0:
            progress_callback(min(int(frame_count / total_frames * 100), 99))

    cap.release()
    out.release()
    return out_path

def detect_image_task(image_bytes):
    app = get_face_app()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild fehlerhaft")
    faces = app.get(img)
    for face in faces:
        box = face.bbox.astype(int)
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
    _, encoded_img = cv2.imencode(".jpg", img)
    return encoded_img.tobytes()

def find_face_in_video_task(target_bytes, video_path, out_path, progress_callback=None):
    """Kombinierter Task: Embedding + Video in einem einzigen Thread-Aufruf."""
    app = get_face_app()

    # Schritt 1: Target-Embedding ermitteln
    nparr = np.frombuffer(target_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Target-Bild fehlerhaft")
    faces = app.get(img)
    if not faces:
        raise ValueError("Kein Gesicht im Target-Bild gefunden")
    target_emb = sorted(
        faces,
        key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]),
        reverse=True
    )[0].embedding

    # Schritt 2: Video verarbeiten
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    max_width = 640
    if width > max_width:
        ratio = max_width / width
        new_width = max_width
        new_height = int(height * ratio)
    else:
        new_width, new_height = width, height

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (new_width, new_height))

    frame_count = 0
    detect_interval = 5
    last_faces = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if width > max_width:
            frame = cv2.resize(frame, (new_width, new_height))
        if frame_count % detect_interval == 0:
            last_faces = app.get(frame)
        for face in last_faces:
            sim = np.dot(target_emb, face.embedding) / (
                np.linalg.norm(target_emb) * np.linalg.norm(face.embedding)
            )
            if sim > 0.5:
                box = face.bbox.astype(int)
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                cv2.putText(frame, f"{sim:.2f}", (box[0], box[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        out.write(frame)
        frame_count += 1
        if progress_callback and frame_count % 10 == 0:
            progress_callback(min(int(frame_count / total_frames * 100), 99))

    cap.release()
    out.release()
    return out_path

# --- FastAPI App ---

live_target_embedding = None

# ThreadPoolExecutor: 4 Worker-Threads, jeder cached sein Modell
thread_executor = ThreadPoolExecutor(max_workers=4)

@asynccontextmanager
async def lifespan(application: FastAPI):
    # Kein blockierendes Modell-Laden beim Start → Server startet sofort
    # Modell wird lazy beim ersten Request geladen (get_face_app())
    print(f"[GPU] Server startet mit Provider: {ACTIVE_PROVIDER}")
    print(f"[GPU] Verfügbare Provider: {_AVAILABLE_PROVIDERS}")
    print("Server bereit! Modelle werden beim ersten Request geladen.")
    yield
    thread_executor.shutdown(wait=False)

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/gpu_info")
async def gpu_info():
    """Gibt Infos über den aktiven Execution Provider zurück."""
    return JSONResponse({
        "active_provider": ACTIVE_PROVIDER,
        "available_providers": _AVAILABLE_PROVIDERS,
        "gpu_acceleration": ACTIVE_PROVIDER != "CPUExecutionProvider",
    })

@app.get("/results")
async def list_results():
    """Gibt alle gespeicherten Ergebnisse als Liste zurück."""
    with _results_lock:
        entries = load_results_meta()
    # Nur Einträge zurückgeben, deren Datei noch existiert
    valid = [e for e in entries if os.path.exists(os.path.join(RESULTS_DIR, e["filename"]))]
    return JSONResponse(valid)

@app.get("/results/{filename}")
async def get_result_file(filename: str):
    """Liefert eine gespeicherte Ergebnis-Datei aus."""
    safe_name = os.path.basename(filename)
    file_path = os.path.join(RESULTS_DIR, safe_name)
    if not os.path.exists(file_path):
        return JSONResponse({"error": "Datei nicht gefunden"}, status_code=404)
    media_type = "video/mp4" if safe_name.endswith(".mp4") else "image/jpeg"
    return FileResponse(file_path, media_type=media_type, filename=safe_name)

@app.delete("/results/{filename}")
async def delete_result_file(filename: str):
    """Löscht eine gespeicherte Ergebnis-Datei."""
    safe_name = os.path.basename(filename)
    file_path = os.path.join(RESULTS_DIR, safe_name)
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception:
        pass
    with _results_lock:
        entries = load_results_meta()
        entries = [e for e in entries if e["filename"] != safe_name]
        save_results_meta(entries)
    return JSONResponse({"status": "deleted"})
# jobs[job_id] = {"status": "pending"|"processing"|"done"|"error",
#                 "progress": 0-100, "result_path": str|None, "error": str|None}
jobs: dict = {}
jobs_lock = threading.Lock()

def _run_video_job(job_id: str, target_bytes: bytes, video_path: str, out_path: str):
    """Läuft in einem Worker-Thread; aktualisiert jobs[job_id]."""
    def _progress(pct):
        with jobs_lock:
            jobs[job_id]["progress"] = int(pct * 0.9)  # 0-90% für Verarbeitung

    with jobs_lock:
        jobs[job_id]["status"] = "processing"
    try:
        find_face_in_video_task(target_bytes, video_path, out_path, progress_callback=_progress)
        # H.264 Re-Encoding für Browser-Kompatibilität (90→100%)
        with jobs_lock:
            jobs[job_id]["progress"] = 90
        final_path = reencode_to_h264(out_path)
        # Dauerhaft in results/ speichern
        stored_filename = f"find_face_{job_id}.mp4"
        stored_path = os.path.join(RESULTS_DIR, stored_filename)
        shutil.copy2(final_path, stored_path)
        register_result(stored_filename, "Person im Video finden", "video/mp4")
        with jobs_lock:
            jobs[job_id]["status"] = "done"
            jobs[job_id]["progress"] = 100
            jobs[job_id]["result_path"] = final_path
    except Exception as exc:
        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(exc)
    finally:
        try:
            os.remove(video_path)
        except Exception:
            pass

def _run_detect_video_job(job_id: str, video_path: str, out_path: str):
    def _progress(pct):
        with jobs_lock:
            jobs[job_id]["progress"] = int(pct * 0.9)  # 0-90%
    with jobs_lock:
        jobs[job_id]["status"] = "processing"
    try:
        detect_video_task(video_path, out_path, progress_callback=_progress)
        with jobs_lock:
            jobs[job_id]["progress"] = 90
        final_path = reencode_to_h264(out_path)
        # Dauerhaft in results/ speichern
        stored_filename = f"detect_video_{job_id}.mp4"
        stored_path = os.path.join(RESULTS_DIR, stored_filename)
        shutil.copy2(final_path, stored_path)
        register_result(stored_filename, "Gesichter im Video erkennen", "video/mp4")
        with jobs_lock:
            jobs[job_id]["status"] = "done"
            jobs[job_id]["progress"] = 100
            jobs[job_id]["result_path"] = final_path
    except Exception as exc:
        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(exc)
    finally:
        try:
            os.remove(video_path)
        except Exception:
            pass

def _run_detect_image_job(job_id: str, image_bytes: bytes):
    with jobs_lock:
        jobs[job_id]["status"] = "processing"
    try:
        result_bytes = detect_image_task(image_bytes)
        # Dauerhaft in results/ speichern
        stored_filename = f"detect_image_{job_id}.jpg"
        stored_path = os.path.join(RESULTS_DIR, stored_filename)
        with open(stored_path, "wb") as f:
            f.write(result_bytes)
        register_result(stored_filename, "Gesichter im Bild erkennen", "image/jpeg")
        with jobs_lock:
            jobs[job_id]["status"] = "done"
            jobs[job_id]["progress"] = 100
            jobs[job_id]["result_bytes"] = result_bytes
    except Exception as exc:
        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"] = str(exc)

def save_upload_file(upload_file, destination):
    with open(destination, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

@app.post("/match_faces")
async def match_faces(image1: UploadFile = File(...), image2: UploadFile = File(...)):
    try:
        bytes1 = await image1.read()
        bytes2 = await image2.read()
        loop = asyncio.get_event_loop()
        emb1 = await loop.run_in_executor(thread_executor, get_embedding_task, bytes1)
        emb2 = await loop.run_in_executor(thread_executor, get_embedding_task, bytes2)
        sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return {"match": bool(sim > 0.5), "similarity_score": float(sim), "status": "success"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/find_face_in_group")
async def find_face_in_group(target_image: UploadFile = File(...), group_image: UploadFile = File(...)):
    try:
        target_bytes = await target_image.read()
        group_bytes = await group_image.read()
        loop = asyncio.get_event_loop()
        target_emb = await loop.run_in_executor(thread_executor, get_embedding_task, target_bytes)
        faces_data = await loop.run_in_executor(thread_executor, get_faces_task, group_bytes)
        matches = []
        for face in faces_data:
            face_emb = face["embedding"]
            sim = np.dot(target_emb, face_emb) / (np.linalg.norm(target_emb) * np.linalg.norm(face_emb))
            if sim > 0.5:
                matches.append({"bbox": face["bbox"].astype(int).tolist(), "similarity_score": float(sim)})
        return {"matches_found": len(matches), "matches": matches, "status": "success"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/find_face_in_video")
async def find_face_in_video(target_image: UploadFile = File(...), video_file: UploadFile = File(...)):
    """
    Startet die Verarbeitung asynchron.
    Gibt sofort 200 mit job_id zurück.
    Fortschritt: GET /job_status/{job_id}
    Ergebnis:    GET /job_result/{job_id}
    """
    try:
        target_bytes = await target_image.read()

        # Video in Temp-Datei speichern (non-blocking via executor)
        tmp_suffix = uuid.uuid4().hex
        tmp_video_path = os.path.join(tempfile.gettempdir(), f"upload_{tmp_suffix}.mp4")
        out_path = os.path.join(tempfile.gettempdir(), f"result_{tmp_suffix}.mp4")

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, save_upload_file, video_file, tmp_video_path)

        # Job anlegen
        job_id = str(uuid.uuid4())
        with jobs_lock:
            jobs[job_id] = {
                "status": "pending",
                "progress": 0,
                "result_path": None,
                "error": None,
                "created_at": time.time(),
            }

        # Job im Hintergrund starten
        thread_executor.submit(_run_video_job, job_id, target_bytes, tmp_video_path, out_path)

        return JSONResponse({"job_id": job_id, "status": "pending"})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


@app.get("/job_status/{job_id}")
async def job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        return JSONResponse({"status": "error", "message": "Job nicht gefunden"}, status_code=404)
    return JSONResponse({
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "error": job["error"],
    })


@app.get("/job_result/{job_id}")
async def job_result(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        return JSONResponse({"status": "error", "message": "Job nicht gefunden"}, status_code=404)
    if job["status"] != "done":
        return JSONResponse({"status": job["status"], "message": "Job noch nicht fertig"}, status_code=202)

    # Bild-Job
    if job.get("result_bytes") is not None:
        data = job["result_bytes"]
        with jobs_lock:
            jobs.pop(job_id, None)
        return Response(content=data, media_type="image/jpeg")

    # Video-Job
    result_path = job["result_path"]
    def iterfile():
        with open(result_path, "rb") as f:
            yield from f
        try:
            os.remove(result_path)
        except Exception:
            pass
        with jobs_lock:
            jobs.pop(job_id, None)

    return StreamingResponse(iterfile(), media_type="video/mp4")

@app.post("/detect_faces_in_video")
async def detect_faces_in_video(video_file: UploadFile = File(...)):
    try:
        tmp_suffix = uuid.uuid4().hex
        tmp_video_path = os.path.join(tempfile.gettempdir(), f"upload_dv_{tmp_suffix}.mp4")
        out_path = os.path.join(tempfile.gettempdir(), f"result_dv_{tmp_suffix}.mp4")

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, save_upload_file, video_file, tmp_video_path)

        job_id = str(uuid.uuid4())
        with jobs_lock:
            jobs[job_id] = {"status": "pending", "progress": 0, "result_path": None,
                            "result_bytes": None, "error": None, "created_at": time.time()}

        thread_executor.submit(_run_detect_video_job, job_id, tmp_video_path, out_path)
        return JSONResponse({"job_id": job_id, "status": "pending"})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


@app.post("/detect_faces_in_image")
async def detect_faces_in_image(image: UploadFile = File(...)):
    try:
        image_bytes = await image.read()
        job_id = str(uuid.uuid4())
        with jobs_lock:
            jobs[job_id] = {"status": "pending", "progress": 0, "result_path": None,
                            "result_bytes": None, "error": None, "created_at": time.time()}

        thread_executor.submit(_run_detect_image_job, job_id, image_bytes)
        return JSONResponse({"job_id": job_id, "status": "pending"})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/set_live_target")
async def set_live_target(target_image: UploadFile = File(...)):
    global live_target_embedding
    try:
        image_bytes = await target_image.read()
        loop = asyncio.get_event_loop()
        live_target_embedding = await loop.run_in_executor(thread_executor, get_embedding_task, image_bytes)
        return {"status": "success", "message": "Target set"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def generate_frames(camera_url):
    global live_target_embedding
    if str(camera_url).isdigit():
        camera_url = int(camera_url)
    cap = cv2.VideoCapture(camera_url)
    face_app = get_face_app()   # lazy init mit DML im Live-Thread
    while True:
        success, frame = cap.read()
        if not success:
            break
        if live_target_embedding is not None:
            faces = face_app.get(frame)
            for face in faces:
                sim = np.dot(live_target_embedding, face.embedding) / (
                    np.linalg.norm(live_target_embedding) * np.linalg.norm(face.embedding)
                )
                if sim > 0.5:
                    box = face.bbox.astype(int)
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                    cv2.putText(frame, f"MATCH {sim:.2f}", (box[0], box[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.get("/video_feed")
async def video_feed(url: str = "0"):
    return StreamingResponse(generate_frames(url), media_type="multipart/x-mixed-replace; boundary=frame")

# ── React Frontend statisch ausliefern ──────────────────────────────────────
FRONTEND_BUILD = os.path.join(os.path.dirname(__file__), "..", "frontend", "build")

if os.path.isdir(FRONTEND_BUILD):
    # Statische Assets (JS, CSS, Bilder …)
    app.mount("/static", StaticFiles(directory=os.path.join(FRONTEND_BUILD, "static")), name="static")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        """Liefert index.html für alle nicht-API-Routen (SPA Catch-All)."""
        # Datei direkt im Build-Root (z.B. favicon.ico, manifest.json …)
        file_path = os.path.join(FRONTEND_BUILD, full_path)
        if full_path and os.path.isfile(file_path):
            return FileResponse(file_path)
        index = os.path.join(FRONTEND_BUILD, "index.html")
        return HTMLResponse(open(index, encoding="utf-8").read())

if __name__ == "__main__":
    import uvicorn
    multiprocessing.freeze_support()
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
