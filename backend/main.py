import cv2
import numpy as np
import json
from fastapi import FastAPI, UploadFile, File, Request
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

def _reencode_video_h264(ffmpeg_path: str, input_path: str) -> str:
    """H.264 Re-Encoding: zuerst Intel Quick Sync (h264_qsv GPU), Fallback auf libx264."""
    out_path = input_path.replace(".mp4", "_h264.mp4")
    encoder_cmds = [
        # 1. Hardware-Encoder (Intel Arc / Quick Sync)
        [
            ffmpeg_path, "-y",
            "-i", input_path,
            "-c:v", "h264_qsv",
            "-profile:v", "high",
            "-global_quality", "23",
            "-pix_fmt", "nv12",
            "-movflags", "+faststart",
            "-an",
            out_path,
        ],
        # 2. Software-Fallback (libx264)
        [
            ffmpeg_path, "-y",
            "-i", input_path,
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            out_path,
        ],
    ]
    for cmd in encoder_cmds:
        try:
            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if result.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                try:
                    os.remove(input_path)
                except Exception:
                    pass
                return out_path
        except Exception:
            continue
    return input_path

def reencode_to_h264(input_path: str) -> str:
    return _reencode_video_h264(FFMPEG_PATH, input_path)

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

# --- Ein einziges gemeinsames Modell + globaler Lock (DirectML-stabil, kein 0xC0000005) ---
_shared_face_app = None
_dml_lock = threading.Lock()

def _build_providers(provider: str = None) -> list:
    p = provider or ACTIVE_PROVIDER
    providers = [p]
    if p != "CPUExecutionProvider":
        providers.append("CPUExecutionProvider")
    return providers

def _build_session_options() -> ort.SessionOptions:
    so = ort.SessionOptions()
    # Pflicht für onnxruntime-directml: verhindert Memory-Pattern-Abstürze (0xC0000005)
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return so

def get_face_app(provider: str = None) -> FaceAnalysis:
    """Einmal geladenes Modell (detection + recognition) für alle Bild- & Live-Endpunkte.
    Muss unter _dml_lock aufgerufen werden."""
    global _shared_face_app
    if _shared_face_app is None:
        p = provider or ACTIVE_PROVIDER
        print(f"[Modell] Lade buffalo_l (detection+recognition, 640x640) mit {p}...")
        instance = FaceAnalysis(
            name='buffalo_l',
            allowed_modules=['detection', 'recognition'],
            providers=_build_providers(p),
            sess_options=_build_session_options(),
        )
        instance.prepare(ctx_id=0, det_size=(640, 640))
        _shared_face_app = instance
        print(f"[Modell] Bereit ({p}).")
    return _shared_face_app

def _decode_and_cap(image_bytes: bytes, max_dim: int = 1600):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild fehlerhaft")
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_dim:
        scale = float(max_dim) / max(h, w)
        img_proc = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        img_proc = img
    return img, img_proc, scale

# ============================================================
# WORKER FUNCTIONS – gecachtes Modell für Bilder, Prozesse für Videos
# ============================================================

def _worker_get_embedding(image_bytes: bytes, provider: str):
    """Gesichts-Embedding mit gecachtem Modell berechnen (kein Modell-Reload!)."""
    _, img_proc, _ = _decode_and_cap(image_bytes, max_dim=1280)
    with _dml_lock:
        app = get_face_app(provider)
        faces = app.get(img_proc)
    if not faces:
        raise ValueError("Kein Gesicht gefunden")
    largest = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    return largest.embedding

def _worker_get_faces(image_bytes: bytes, provider: str):
    """Alle Gesichter & Embeddings mit gecachtem Modell berechnen."""
    _, img_proc, scale = _decode_and_cap(image_bytes, max_dim=1600)
    with _dml_lock:
        app = get_face_app(provider)
        faces = app.get(img_proc)
    inv_scale = 1.0 / scale
    return [{"bbox": f.bbox * inv_scale, "embedding": f.embedding} for f in faces]

def _worker_detect_image(image_bytes: bytes, provider: str):
    """Nur Gesichts-Detektion auf dem gemeinsamen Modell (kein zweites DirectML-Modell)."""
    img, img_proc, scale = _decode_and_cap(image_bytes, max_dim=1600)
    with _dml_lock:
        app = get_face_app(provider)
        bboxes, _ = app.det_model.detect(img_proc, max_num=0, metric="default")
    inv_scale = 1.0 / scale
    thickness = max(2, int(max(img.shape[:2]) / 400))
    if bboxes is not None and len(bboxes) > 0:
        for row in bboxes:
            box = (row[:4] * inv_scale).astype(int)
            cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), thickness)
    _, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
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
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        app = FaceAnalysis(
            name='buffalo_l',
            allowed_modules=['detection', 'recognition'],
            providers=providers,
            sess_options=so,
        )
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
        norm_t = float(np.linalg.norm(target_emb))
        last_matches = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if width > max_width:
                frame = cv2.resize(frame, (new_width, new_height))
            if frame_count % detect_interval == 0:
                faces = app.get(frame)
                last_matches = []
                if norm_t > 0:
                    for face in faces:
                        emb = face.embedding
                        norm_f = float(np.linalg.norm(emb))
                        if norm_f > 0:
                            sim = float(np.dot(target_emb, emb) / (norm_t * norm_f))
                            if sim > 0.45:
                                box = face.bbox.astype(int)
                                last_matches.append((int(box[0]), int(box[1]), int(box[2]), int(box[3]), sim))
            for x1, y1, x2, y2, sim in last_matches:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{sim:.2f}", (x1, max(y1 - 10, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            out.write(frame)
            frame_count += 1
            if frame_count % 15 == 0:
                pct = min(int((frame_count / total_frames) * 85) + 5, 89)
                write_progress(pct)

        cap.release()
        out.release()
        write_progress(90)

        # H.264 Re-Encoding (Hardware QSV -> Software Fallback)
        final_path = _reencode_video_h264(ffmpeg_path, out_path)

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
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        app = FaceAnalysis(
            name='buffalo_l',
            allowed_modules=['detection'],
            providers=providers,
            sess_options=so,
        )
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

        final_path = _reencode_video_h264(ffmpeg_path, out_path)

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
_active_video_procs: list = []
_video_procs_lock = threading.Lock()

def _register_video_proc(proc: multiprocessing.Process):
    with _video_procs_lock:
        _active_video_procs[:] = [p for p in _active_video_procs if p.is_alive()]
        _active_video_procs.append(proc)

def _terminate_all_video_procs():
    with _video_procs_lock:
        procs = list(_active_video_procs)
        _active_video_procs.clear()
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            p.join(timeout=1.5)
            if p.is_alive():
                p.kill()
        except Exception:
            pass

@asynccontextmanager
async def lifespan(application: FastAPI):
    print(f"[GPU] Server startet mit Provider: {ACTIVE_PROVIDER}")
    print(f"[GPU] Verfügbare Provider: {_AVAILABLE_PROVIDERS}")
    def _warmup():
        try:
            with _dml_lock:
                get_face_app(ACTIVE_PROVIDER)
        except Exception as exc:
            print(f"[Warmup] Hinweis: {exc}")
    threading.Thread(target=_warmup, name="model-warmup", daemon=True).start()
    print("Server bereit! Modell wird im Hintergrund vorgewärmt.")
    yield
    _stop_active_live_session()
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

@app.post("/shutdown")
async def shutdown_server():
    """Beendet alle laufenden Kamera-/Video-Prozesse und fährt den Server sauber herunter."""
    print("[Server] Shutdown über Browser angefordert – beende alle Prozesse...")
    _stop_active_live_session()
    _terminate_all_video_procs()

    def _exit_now():
        try:
            thread_executor.shutdown(wait=False)
        except Exception:
            pass
        os._exit(0)

    threading.Timer(0.3, _exit_now).start()
    return JSONResponse({"status": "shutting_down"})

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
        _register_video_proc(proc)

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
        _register_video_proc(proc)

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

def _extract_live_target_embedding(image_bytes: bytes):
    return _worker_get_embedding(image_bytes, ACTIVE_PROVIDER)

@app.post("/set_live_target")
async def set_live_target(target_image: UploadFile = File(...)):
    global live_target_embedding
    try:
        image_bytes = await target_image.read()
        loop = asyncio.get_event_loop()
        live_target_embedding = await loop.run_in_executor(
            thread_executor,
            lambda: _extract_live_target_embedding(image_bytes)
        )
        return {"status": "success", "message": "Target set"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def _worker_analyze_live_frame(frame_bytes: bytes, target_emb: np.ndarray):
    """Analysiert ein einzelnes Webcam-Frame und liefert nur JSON-Koordinaten zurück."""
    t0 = time.perf_counter()
    nparr = np.frombuffer(frame_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Frame fehlerhaft")
    h, w = img.shape[:2]
    with _dml_lock:
        app = get_face_app(ACTIVE_PROVIDER)
        faces = app.get(img)
    norm_t = float(np.linalg.norm(target_emb))
    matches = []
    if norm_t > 0:
        for face in faces:
            norm_f = float(np.linalg.norm(face.embedding))
            if norm_f > 0:
                sim = float(np.dot(target_emb, face.embedding) / (norm_t * norm_f))
                if sim > 0.5:
                    box = face.bbox.astype(int)
                    matches.append({
                        "bbox": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
                        "similarity_score": round(sim, 4),
                    })
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {"status": "success", "width": w, "height": h, "matches": matches, "inference_ms": elapsed_ms}

@app.post("/analyze_live_frame")
async def analyze_live_frame(frame: UploadFile = File(...)):
    target_emb = live_target_embedding
    if target_emb is None:
        return {"status": "error", "message": "Kein Zielbild gesetzt", "matches": []}
    try:
        frame_bytes = await frame.read()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            thread_executor,
            lambda: _worker_analyze_live_frame(frame_bytes, target_emb)
        )
        return result
    except Exception as e:
        return {"status": "error", "message": str(e), "matches": []}

def _open_camera(camera_url: str):
    is_local = str(camera_url).isdigit()
    if is_local:
        idx = int(camera_url)
        if os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap = cv2.VideoCapture(str(camera_url))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

class _LiveCameraSession:
    """Entkoppelt Kamera-Stream (~30 FPS) von der KI-Gesichtserkennung im Hintergrund."""

    def __init__(self, camera_url: str):
        self.camera_url = camera_url
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._new_frame_event = threading.Event()
        self._latest_frame = None
        self._frame_seq = 0
        self._latest_matches = []
        self._matches_ts = 0.0
        self._capture_thread = threading.Thread(target=self._capture_loop, name="live-cap", daemon=True)
        self._ai_thread = threading.Thread(target=self._ai_loop, name="live-ai", daemon=True)

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def start(self):
        self._capture_thread.start()
        self._ai_thread.start()

    def stop(self):
        if not self._stop_event.is_set():
            self._stop_event.set()
            self._new_frame_event.set()
        if self._capture_thread.is_alive() and threading.current_thread() is not self._capture_thread:
            self._capture_thread.join(timeout=2.0)

    def get_latest(self):
        with self._lock:
            frame = self._latest_frame
            seq = self._frame_seq
            if time.monotonic() - self._matches_ts <= 1.5:
                matches = list(self._latest_matches)
            else:
                matches = []
        return frame, seq, matches

    def _capture_loop(self):
        cap = _open_camera(self.camera_url)
        if not cap.isOpened():
            print(f"[Live] Konnte Kamera '{self.camera_url}' nicht öffnen.")
            self._stop_event.set()
            return
        failures = 0
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 30:
                        break
                    time.sleep(0.02)
                    continue
                failures = 0
                h, w = frame.shape[:2]
                if w > 800:
                    scale = 640.0 / w
                    frame = cv2.resize(frame, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                self._new_frame_event.set()
        finally:
            cap.release()
            self._stop_event.set()
            self._new_frame_event.set()

    def _ai_loop(self):
        last_seq = 0
        while not self._stop_event.is_set():
            self._new_frame_event.wait(timeout=0.2)
            self._new_frame_event.clear()
            if self._stop_event.is_set():
                break
            target_emb = live_target_embedding
            if target_emb is None:
                time.sleep(0.1)
                continue
            with self._lock:
                if self._latest_frame is None or self._frame_seq == last_seq:
                    continue
                frame_copy = self._latest_frame.copy()
                last_seq = self._frame_seq
            try:
                with _dml_lock:
                    face_app = get_face_app()
                    faces = face_app.get(frame_copy)
                norm_t = float(np.linalg.norm(target_emb))
                matches = []
                if norm_t > 0:
                    for face in faces:
                        norm_f = float(np.linalg.norm(face.embedding))
                        if norm_f > 0:
                            sim = float(np.dot(target_emb, face.embedding) / (norm_t * norm_f))
                            if sim > 0.5:
                                box = face.bbox.astype(int)
                                matches.append((int(box[0]), int(box[1]), int(box[2]), int(box[3]), sim))
                with self._lock:
                    self._latest_matches = matches
                    self._matches_ts = time.monotonic()
            except Exception as exc:
                print(f"[Live AI] Fehler: {exc}")
            time.sleep(0.03)

_active_live_lock = threading.Lock()
_active_live_session: _LiveCameraSession = None

def _stop_active_live_session():
    global _active_live_session
    with _active_live_lock:
        old = _active_live_session
        _active_live_session = None
    if old is not None:
        old.stop()

@app.post("/stop_live_stream")
async def stop_live_stream():
    _stop_active_live_session()
    return {"status": "stopped"}

@app.get("/video_feed")
async def video_feed(request: Request, url: str = "0"):
    global _active_live_session
    _stop_active_live_session()
    session = _LiveCameraSession(url)
    with _active_live_lock:
        _active_live_session = session
    session.start()

    async def frame_stream():
        last_sent_seq = 0
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 72]
        try:
            while not session.stopped:
                if await request.is_disconnected():
                    break
                frame, seq, matches = session.get_latest()
                if frame is None or seq == last_sent_seq:
                    await asyncio.sleep(0.01)
                    continue
                last_sent_seq = seq
                display = frame.copy() if matches else frame
                for x1, y1, x2, y2, sim in matches:
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        display,
                        f"MATCH {sim:.2f}",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                ok, buffer = cv2.imencode('.jpg', display, encode_params)
                if ok:
                    yield (
                        b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n\r\n'
                        + buffer.tobytes()
                        + b'\r\n'
                    )
                await asyncio.sleep(0.005)
        finally:
            session.stop()
            with _active_live_lock:
                if _active_live_session is session:
                    _active_live_session = None

    return StreamingResponse(
        frame_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )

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
