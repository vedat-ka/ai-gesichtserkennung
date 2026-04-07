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

# FFmpeg-Pfad: zuerst Env-Override, dann PATH, unter Windows zusaetzlich WinGet-Pfade
def _find_ffmpeg() -> str:
    configured = os.environ.get("FFMPEG_PATH")
    if configured:
        return configured

    # 1. Im System-PATH
    found = shutil.which("ffmpeg")
    if found:
        return found

    # 2. Nur unter Windows gaengige WinGet-Installationsorte pruefen
    if os.name == "nt":
        winget_base = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages")
        if os.path.isdir(winget_base):
            for entry in os.listdir(winget_base):
                if "FFmpeg" in entry or "ffmpeg" in entry:
                    for root, dirs, files in os.walk(os.path.join(winget_base, entry)):
                        if "ffmpeg.exe" in files:
                            return os.path.join(root, "ffmpeg.exe")

    # 3. Fallback: "ffmpeg" aufrufen (muss im PATH sein)
    return "ffmpeg"

FFMPEG_PATH = _find_ffmpeg()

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
    with _results_lock:
        entries = load_results_meta()
        entries.insert(0, {
            "filename": filename,
            "label": label,
            "media_type": media_type,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        entries = entries[:100]
        save_results_meta(entries)

def reencode_to_h264(input_path: str) -> str:
    out_path = input_path.replace(".mp4", "_h264.mp4")
    cmd = [
        FFMPEG_PATH, "-y",
        "-i", input_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        out_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode != 0:
        # ffmpeg nicht gefunden oder Fehler → Original behalten
        return input_path
    try:
        os.remove(input_path)
    except Exception:
        pass
    return out_path

# --- GPU Provider Auswahl ---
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

# --- Thread-lokaler Modell-Cache (für Live-Feed Thread) ---
_thread_local = threading.local()

def get_face_app(provider: str = None) -> FaceAnalysis:
    p = provider or ACTIVE_PROVIDER
    key = f"app_{p}"
    if not hasattr(_thread_local, key):
        print(f"[Thread {threading.current_thread().name}] Lade Modell mit {p}...")
        providers = [p]
        if p != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        instance = FaceAnalysis(name='buffalo_l', providers=providers)
        instance.prepare(ctx_id=0, det_size=(640, 640))
        setattr(_thread_local, key, instance)
        print(f"[Thread {threading.current_thread().name}] Modell geladen ({p}).")
    return getattr(_thread_local, key)

# ============================================================
# WORKER FUNCTIONS – laufen in separaten Prozessen (ProcessPool)
# ============================================================

def _worker_get_embedding(image_bytes: bytes, provider: str):
    """In separatem Prozess: Gesichts-Embedding berechnen."""
    import cv2, numpy as np
    from insightface.app import FaceAnalysis
    providers = [provider]
    if provider != "CPUExecutionProvider":
        providers.append("CPUExecutionProvider")
    app = FaceAnalysis(name='buffalo_l', providers=providers)
    app.prepare(ctx_id=0, det_size=(640, 640))
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild fehlerhaft")
    faces = app.get(img)
    if not faces:
        raise ValueError("Kein Gesicht gefunden")
    return sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0].embedding

def _worker_get_faces(image_bytes: bytes, provider: str):
    import cv2, numpy as np
    from insightface.app import FaceAnalysis
    providers = [provider]
    if provider != "CPUExecutionProvider":
        providers.append("CPUExecutionProvider")
    app = FaceAnalysis(name='buffalo_l', providers=providers)
    app.prepare(ctx_id=0, det_size=(640, 640))
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild fehlerhaft")
    faces = app.get(img)
    return [{"bbox": f.bbox, "embedding": f.embedding} for f in faces]

def _worker_detect_image(image_bytes: bytes, provider: str):
    import cv2, numpy as np
    from insightface.app import FaceAnalysis
    providers = [provider]
    if provider != "CPUExecutionProvider":
        providers.append("CPUExecutionProvider")
    app = FaceAnalysis(name='buffalo_l', providers=providers)
    app.prepare(ctx_id=0, det_size=(640, 640))
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild fehlerhaft")
    faces = app.get(img)
    for face in faces:
        box = face.bbox.astype(int)
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes()

def _worker_find_face_in_video(
    job_id: str,
    target_bytes: bytes,
    video_path: str,
    out_path: str,
    results_dir: str,
    results_meta_path: str,
    provider: str,
    ffmpeg_path: str,
    progress_path: str,
):
    """
    Läuft komplett in einem eigenen Prozess.
    Schreibt Fortschritt in eine kleine JSON-Datei.
    Kein GIL-Problem, kein PC-Freeze.
    """
    import cv2, numpy as np, json, os, shutil, subprocess, time
    from insightface.app import FaceAnalysis

    def write_progress(pct: int, status: str = "processing"):
        try:
            with open(progress_path, "w") as f:
                json.dump({"progress": pct, "status": status}, f)
        except Exception:
            pass

    write_progress(0)
    try:
        providers = [provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        app = FaceAnalysis(name='buffalo_l', providers=providers)
        app.prepare(ctx_id=0, det_size=(640, 640))
        write_progress(2)

        # Target-Embedding
        nparr = np.frombuffer(target_bytes, np.uint8)
        img_t = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_t is None:
            raise ValueError("Target-Bild fehlerhaft")
        faces_t = app.get(img_t)
        if not faces_t:
            raise ValueError("Kein Gesicht im Target-Bild gefunden")
        target_emb = sorted(faces_t, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0].embedding
        write_progress(5)

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        max_width = 854
        if width > max_width:
            ratio = max_width / width
            new_width = max_width
            new_height = int(height * ratio)
        else:
            new_width, new_height = width, height

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (new_width, new_height))

        frame_count = 0
        detect_interval = 8  # Jedes 8. Frame analysieren → weniger CPU-Last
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
                emb = face.embedding
                norm_t = np.linalg.norm(target_emb)
                norm_f = np.linalg.norm(emb)
                if norm_t > 0 and norm_f > 0:
                    sim = float(np.dot(target_emb, emb) / (norm_t * norm_f))
                    if sim > 0.45:
                        box = face.bbox.astype(int)
                        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                        cv2.putText(frame, f"{sim:.2f}", (box[0], max(box[1]-10, 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            out.write(frame)
            frame_count += 1
            if frame_count % 15 == 0:
                pct = min(int((frame_count / total_frames) * 85) + 5, 89)
                write_progress(pct)

        cap.release()
        out.release()
        write_progress(90)

        # H.264 Re-Encoding
        final_path = out_path
        cmd = [
            ffmpeg_path, "-y",
            "-i", out_path,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            out_path.replace(".mp4", "_h264.mp4")
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if res.returncode == 0:
            try:
                os.remove(out_path)
            except Exception:
                pass
            final_path = out_path.replace(".mp4", "_h264.mp4")

        write_progress(95)

        # Ergebnis in results/ speichern
        stored_filename = f"find_face_{job_id}.mp4"
        stored_path = os.path.join(results_dir, stored_filename)
        shutil.copy2(final_path, stored_path)

        # Meta speichern
        meta_path = results_meta_path
        try:
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    entries = json.load(f)
            else:
                entries = []
        except Exception:
            entries = []
        entries.insert(0, {
            "filename": stored_filename,
            "label": "Person im Video finden",
            "media_type": "video/mp4",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        entries = entries[:100]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)

        # Temp-Dateien aufräumen
        for p in [video_path, final_path]:
            try:
                if p != stored_path:
                    os.remove(p)
            except Exception:
                pass

        write_progress(100, "done")
        # Ergebnis-Pfad in Progress-Datei speichern
        with open(progress_path, "w") as f:
            json.dump({"progress": 100, "status": "done", "result_filename": stored_filename}, f)

    except Exception as exc:
        with open(progress_path, "w") as f:
            json.dump({"progress": 0, "status": "error", "error": str(exc)}, f)
        for p in [video_path]:
            try:
                os.remove(p)
            except Exception:
                pass
        raise

def _worker_detect_video(
    job_id: str,
    video_path: str,
    out_path: str,
    results_dir: str,
    results_meta_path: str,
    provider: str,
    ffmpeg_path: str,
    progress_path: str,
):
    import cv2, numpy as np, json, os, shutil, subprocess, time
    from insightface.app import FaceAnalysis

    def write_progress(pct: int, status: str = "processing"):
        try:
            with open(progress_path, "w") as f:
                json.dump({"progress": pct, "status": status}, f)
        except Exception:
            pass

    write_progress(0)
    try:
        providers = [provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        app = FaceAnalysis(name='buffalo_l', providers=providers)
        app.prepare(ctx_id=0, det_size=(640, 640))
        write_progress(2)

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        max_width = 854
        if width > max_width:
            ratio = max_width / width
            new_width = max_width
            new_height = int(height * ratio)
        else:
            new_width, new_height = width, height

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (new_width, new_height))

        frame_count = 0
        detect_interval = 8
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
            if frame_count % 15 == 0:
                pct = min(int((frame_count / total_frames) * 85) + 5, 89)
                write_progress(pct)

        cap.release()
        out.release()
        write_progress(90)

        final_path = out_path
        cmd = [
            ffmpeg_path, "-y",
            "-i", out_path,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            out_path.replace(".mp4", "_h264.mp4")
        ]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if res.returncode == 0:
            try:
                os.remove(out_path)
            except Exception:
                pass
            final_path = out_path.replace(".mp4", "_h264.mp4")

        write_progress(95)

        stored_filename = f"detect_video_{job_id}.mp4"
        stored_path = os.path.join(results_dir, stored_filename)
        shutil.copy2(final_path, stored_path)

        try:
            if os.path.exists(results_meta_path):
                with open(results_meta_path, "r", encoding="utf-8") as f:
                    entries = json.load(f)
            else:
                entries = []
        except Exception:
            entries = []
        entries.insert(0, {
            "filename": stored_filename,
            "label": "Gesichter im Video erkennen",
            "media_type": "video/mp4",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        entries = entries[:100]
        with open(results_meta_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)

        for p in [video_path, final_path]:
            try:
                if p != stored_path:
                    os.remove(p)
            except Exception:
                pass

        with open(progress_path, "w") as f:
            json.dump({"progress": 100, "status": "done", "result_filename": stored_filename}, f)

    except Exception as exc:
        with open(progress_path, "w") as f:
            json.dump({"progress": 0, "status": "error", "error": str(exc)}, f)
        try:
            os.remove(video_path)
        except Exception:
            pass
        raise

# ============================================================
# FastAPI App
# ============================================================

live_target_embedding = None

# Leichter ThreadPoolExecutor nur für Live-Feed, Embeddings (schnell)
thread_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="light")

# Fortschritt-Dateien für laufende Jobs
PROGRESS_DIR = os.path.join(tempfile.gettempdir(), "face_jobs")
os.makedirs(PROGRESS_DIR, exist_ok=True)

# In-Memory Job-Status (ergänzt durch progress-Dateien für Prozess-Jobs)
jobs: dict = {}
jobs_lock = threading.Lock()

@asynccontextmanager
async def lifespan(application: FastAPI):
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

# ── Hilfsfunktion: Job-Fortschritt aus Prozess-Datei lesen ──
def _read_progress(job_id: str) -> dict:
    path = os.path.join(PROGRESS_DIR, f"{job_id}.json")
    if not os.path.exists(path):
        return {"progress": 0, "status": "pending"}
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {"progress": 0, "status": "pending"}

# ── Async Upload-Hilfsfunktion (non-blocking) ───────────────
async def save_upload_async(upload_file: UploadFile, destination: str):
    """Liest Upload-Datei async und schreibt in Chunks."""
    with open(destination, "wb") as out_f:
        while True:
            chunk = await upload_file.read(1024 * 1024)  # 1 MB Chunks
            if not chunk:
                break
            out_f.write(chunk)

# ── API Endpoints ────────────────────────────────────────────

@app.get("/gpu_info")
async def gpu_info():
    return JSONResponse({
        "active_provider": ACTIVE_PROVIDER,
        "available_providers": _AVAILABLE_PROVIDERS,
        "gpu_acceleration": ACTIVE_PROVIDER != "CPUExecutionProvider",
    })

@app.get("/results")
async def list_results():
    with _results_lock:
        entries = load_results_meta()
    valid = [e for e in entries if os.path.exists(os.path.join(RESULTS_DIR, e["filename"]))]
    return JSONResponse(valid)

@app.get("/results/{filename}")
async def get_result_file(filename: str):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(RESULTS_DIR, safe_name)
    if not os.path.exists(file_path):
        return JSONResponse({"error": "Datei nicht gefunden"}, status_code=404)
    media_type = "video/mp4" if safe_name.endswith(".mp4") else "image/jpeg"
    return FileResponse(file_path, media_type=media_type, filename=safe_name)

@app.delete("/results/{filename}")
async def delete_result_file(filename: str):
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

@app.get("/job_status/{job_id}")
async def job_status(job_id: str):
    # Erst In-Memory prüfen (für Bild-Jobs)
    with jobs_lock:
        job = jobs.get(job_id)
    if job is not None:
        return JSONResponse({
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "error": job.get("error"),
        })
    # Dann Prozess-Datei prüfen (für Video-Jobs)
    prog = _read_progress(job_id)
    return JSONResponse({
        "job_id": job_id,
        "status": prog.get("status", "pending"),
        "progress": prog.get("progress", 0),
        "error": prog.get("error"),
    })

@app.get("/job_result/{job_id}")
async def job_result(job_id: str):
    # Bild-Jobs (In-Memory)
    with jobs_lock:
        job = jobs.get(job_id)
    if job is not None:
        if job["status"] != "done":
            return JSONResponse({"status": job["status"], "message": "Job noch nicht fertig"}, status_code=202)
        data = job.get("result_bytes")
        if data is not None:
            with jobs_lock:
                jobs.pop(job_id, None)
            return Response(content=data, media_type="image/jpeg")

    # Video-Jobs (Prozess-Datei)
    prog = _read_progress(job_id)
    if prog.get("status") != "done":
        return JSONResponse({"status": prog.get("status", "pending"), "message": "Job noch nicht fertig"}, status_code=202)

    result_filename = prog.get("result_filename")
    if not result_filename:
        return JSONResponse({"status": "error", "message": "Kein Ergebnis gefunden"}, status_code=500)

    result_path = os.path.join(RESULTS_DIR, result_filename)
    if not os.path.exists(result_path):
        return JSONResponse({"status": "error", "message": "Ergebnis-Datei nicht gefunden"}, status_code=404)

    # Progress-Datei löschen
    try:
        os.remove(os.path.join(PROGRESS_DIR, f"{job_id}.json"))
    except Exception:
        pass

    return FileResponse(result_path, media_type="video/mp4", filename=result_filename)

@app.post("/find_face_in_video")
async def find_face_in_video(target_image: UploadFile = File(...), video_file: UploadFile = File(...)):
    try:
        target_bytes = await target_image.read()

        tmp_suffix = uuid.uuid4().hex
        tmp_video_path = os.path.join(tempfile.gettempdir(), f"upload_ffv_{tmp_suffix}.mp4")
        out_path = os.path.join(tempfile.gettempdir(), f"result_ffv_{tmp_suffix}.mp4")

        # Async Upload speichern
        await save_upload_async(video_file, tmp_video_path)

        job_id = str(uuid.uuid4())
        progress_path = os.path.join(PROGRESS_DIR, f"{job_id}.json")

        # Job in separatem Prozess starten (kein PC-Freeze!)
        proc = multiprocessing.Process(
            target=_worker_find_face_in_video,
            args=(
                job_id, target_bytes, tmp_video_path, out_path,
                RESULTS_DIR, RESULTS_META, ACTIVE_PROVIDER, FFMPEG_PATH, progress_path
            ),
            daemon=True,
        )
        proc.start()

        return JSONResponse({"job_id": job_id, "status": "pending"})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/detect_faces_in_video")
async def detect_faces_in_video(video_file: UploadFile = File(...)):
    try:
        tmp_suffix = uuid.uuid4().hex
        tmp_video_path = os.path.join(tempfile.gettempdir(), f"upload_dv_{tmp_suffix}.mp4")
        out_path = os.path.join(tempfile.gettempdir(), f"result_dv_{tmp_suffix}.mp4")

        await save_upload_async(video_file, tmp_video_path)

        job_id = str(uuid.uuid4())
        progress_path = os.path.join(PROGRESS_DIR, f"{job_id}.json")

        proc = multiprocessing.Process(
            target=_worker_detect_video,
            args=(
                job_id, tmp_video_path, out_path,
                RESULTS_DIR, RESULTS_META, ACTIVE_PROVIDER, FFMPEG_PATH, progress_path
            ),
            daemon=True,
        )
        proc.start()

        return JSONResponse({"job_id": job_id, "status": "pending"})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/detect_faces_in_image")
async def detect_faces_in_image(image: UploadFile = File(...)):
    try:
        image_bytes = await image.read()
        job_id = str(uuid.uuid4())
        with jobs_lock:
            jobs[job_id] = {"status": "pending", "progress": 0, "result_bytes": None, "error": None}

        loop = asyncio.get_event_loop()
        async def _run():
            with jobs_lock:
                jobs[job_id]["status"] = "processing"
            try:
                result = await loop.run_in_executor(
                    thread_executor,
                    lambda: _worker_detect_image(image_bytes, ACTIVE_PROVIDER)
                )
                stored_filename = f"detect_image_{job_id}.jpg"
                stored_path = os.path.join(RESULTS_DIR, stored_filename)
                with open(stored_path, "wb") as f:
                    f.write(result)
                register_result(stored_filename, "Gesichter im Bild erkennen", "image/jpeg")
                with jobs_lock:
                    jobs[job_id]["status"] = "done"
                    jobs[job_id]["progress"] = 100
                    jobs[job_id]["result_bytes"] = result
            except Exception as exc:
                with jobs_lock:
                    jobs[job_id]["status"] = "error"
                    jobs[job_id]["error"] = str(exc)
        asyncio.create_task(_run())
        return JSONResponse({"job_id": job_id, "status": "pending"})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/match_faces")
async def match_faces(image1: UploadFile = File(...), image2: UploadFile = File(...)):
    try:
        bytes1 = await image1.read()
        bytes2 = await image2.read()
        loop = asyncio.get_event_loop()
        emb1 = await loop.run_in_executor(thread_executor, lambda: _worker_get_embedding(bytes1, ACTIVE_PROVIDER))
        emb2 = await loop.run_in_executor(thread_executor, lambda: _worker_get_embedding(bytes2, ACTIVE_PROVIDER))
        sim = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))
        return {"match": sim > 0.5, "similarity_score": sim, "status": "success"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/find_face_in_group")
async def find_face_in_group(target_image: UploadFile = File(...), group_image: UploadFile = File(...)):
    try:
        target_bytes = await target_image.read()
        group_bytes = await group_image.read()
        loop = asyncio.get_event_loop()
        target_emb = await loop.run_in_executor(thread_executor, lambda: _worker_get_embedding(target_bytes, ACTIVE_PROVIDER))
        faces_data = await loop.run_in_executor(thread_executor, lambda: _worker_get_faces(group_bytes, ACTIVE_PROVIDER))
        matches = []
        for face in faces_data:
            fe = face["embedding"]
            norm_t = np.linalg.norm(target_emb)
            norm_f = np.linalg.norm(fe)
            if norm_t > 0 and norm_f > 0:
                sim = float(np.dot(target_emb, fe) / (norm_t * norm_f))
                if sim > 0.5:
                    matches.append({"bbox": face["bbox"].astype(int).tolist(), "similarity_score": sim})
        return {"matches_found": len(matches), "matches": matches, "status": "success"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/set_live_target")
async def set_live_target(target_image: UploadFile = File(...)):
    global live_target_embedding
    try:
        image_bytes = await target_image.read()
        loop = asyncio.get_event_loop()
        live_target_embedding = await loop.run_in_executor(
            thread_executor,
            lambda: _worker_get_embedding(image_bytes, ACTIVE_PROVIDER)
        )
        return {"status": "success", "message": "Target set"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def generate_frames(camera_url):
    global live_target_embedding
    if str(camera_url).isdigit():
        camera_url = int(camera_url)
    cap = cv2.VideoCapture(camera_url)
    face_app = get_face_app()
    while True:
        success, frame = cap.read()
        if not success:
            break
        if live_target_embedding is not None:
            faces = face_app.get(frame)
            for face in faces:
                norm_t = np.linalg.norm(live_target_embedding)
                norm_f = np.linalg.norm(face.embedding)
                if norm_t > 0 and norm_f > 0:
                    sim = float(np.dot(live_target_embedding, face.embedding) / (norm_t * norm_f))
                    if sim > 0.5:
                        box = face.bbox.astype(int)
                        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                        cv2.putText(frame, f"MATCH {sim:.2f}", (box[0], box[1]-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.get("/video_feed")
async def video_feed(url: str = "0"):
    return StreamingResponse(generate_frames(url), media_type="multipart/x-mixed-replace; boundary=frame")

# ── React Frontend statisch ausliefern ──────────────────────────────────────
FRONTEND_BUILD = os.path.join(os.path.dirname(__file__), "..", "frontend", "build")

if os.path.isdir(FRONTEND_BUILD):
    app.mount("/static", StaticFiles(directory=os.path.join(FRONTEND_BUILD, "static")), name="static")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        file_path = os.path.join(FRONTEND_BUILD, full_path)
        if full_path and os.path.isfile(file_path):
            return FileResponse(file_path)
        index = os.path.join(FRONTEND_BUILD, "index.html")
        return HTMLResponse(open(index, encoding="utf-8").read())

if __name__ == "__main__":
    import uvicorn
    multiprocessing.freeze_support()
    # reload=False ist WICHTIG für multiprocessing (kein StatReload-Konflikt)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False, workers=1)
