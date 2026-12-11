import React, { useState, useEffect, useRef } from 'react';

const LS_KEY = "videoJob";

function saveJob(data) {
  if (data) localStorage.setItem(LS_KEY, JSON.stringify(data));
  else localStorage.removeItem(LS_KEY);
}
function loadJob() {
  try { return JSON.parse(localStorage.getItem(LS_KEY)); } catch { return null; }
}

const API = "http://localhost:8000";

function App() {
  // Global Settings
  const [selectedModel, setSelectedModel] = useState("buffalo_l");
  const [gpuInfo, setGpuInfo] = useState(null);
  const [serverStatus, setServerStatus] = useState("running"); // "running" | "stopping" | "stopped"

  // --- Ergebnis-Galerie ---
  const [savedResults, setSavedResults] = useState([]);
  const [selectedResult, setSelectedResult] = useState(null);   // { filename, label, media_type, created_at }
  const [galleryOpen, setGalleryOpen] = useState(false);

  const fetchSavedResults = () => {
    fetch(`${API}/results`)
      .then(r => r.json())
      .then(data => setSavedResults(Array.isArray(data) ? data : []))
      .catch(() => {});
  };

  useEffect(() => {
    fetchSavedResults();
    const interval = setInterval(fetchSavedResults, 10000);
    return () => clearInterval(interval);
  }, []);

  const handleDeleteResult = async (filename) => {
    await fetch(`${API}/results/${encodeURIComponent(filename)}`, { method: "DELETE" });
    if (selectedResult?.filename === filename) setSelectedResult(null);
    fetchSavedResults();
  };

  useEffect(() => {
    let attempts = 0;
    const tryFetch = () => {
      fetch(`${API}/gpu_info`)
        .then(r => r.json())
        .then(data => setGpuInfo(data))
        .catch(() => {
          attempts++;
          if (attempts < 30) setTimeout(tryFetch, 3000);
        });
    };
    tryFetch();
  }, []);

  // States for Face Matching
  const [image1, setImage1] = useState(null);
  const [image2, setImage2] = useState(null);
  const [image1Preview, setImage1Preview] = useState(null);
  const [image2Preview, setImage2Preview] = useState(null);
  const [matchResult, setMatchResult] = useState(null);
  const [matchLoading, setMatchLoading] = useState(false);
  const [matchErrorMsg, setMatchErrorMsg] = useState("");

  // States for Finding Face in Group
  const [targetImage, setTargetImage] = useState(null);
  const [groupImage, setGroupImage] = useState(null);
  const [targetImagePreview, setTargetImagePreview] = useState(null);
  const [groupImagePreview, setGroupImagePreview] = useState(null);
  const [findResult, setFindResult] = useState(null);
  const [findLoading, setFindLoading] = useState(false);
  const [findErrorMsg, setFindErrorMsg] = useState("");
  const [imageWithBoxes, setImageWithBoxes] = useState(null);

  // States for Finding Face in Video
  const [videoTargetImage, setVideoTargetImage] = useState(null);
  const [videoTargetImagePreview, setVideoTargetImagePreview] = useState(null);
  const [videoFile, setVideoFile] = useState(null);
  const [videoFilePreview, setVideoFilePreview] = useState(null);
  const [videoResultUrl, setVideoResultUrl] = useState(null);
  const [videoLoading, setVideoLoading] = useState(false);
  const [videoErrorMsg, setVideoErrorMsg] = useState("");
  const [videoProgress, setVideoProgress] = useState(0);
  const [videoStatus, setVideoStatus] = useState("");
  const pollingRef = useRef(null);

  // --- Auto-Resume: beim Reload laufenden Job wiederherstellen ---
  useEffect(() => {
    const saved = loadJob();
    if (!saved) return;
    const { job_id } = saved;

    // Sofort Status vom Server holen
    fetch(`${API}/job_status/${job_id}`)
      .then(r => r.json())
      .then(statusData => {
        if (statusData.status === "done") {
          setVideoStatus("✅ Fertig! Lade Ergebnis...");
          setVideoProgress(100);
          fetch(`${API}/job_result/${job_id}`)
            .then(r => r.blob())
            .then(blob => {
              setVideoResultUrl(URL.createObjectURL(blob));
              setVideoStatus("✅ Fertig!");
              setVideoLoading(false);
              saveJob(null);
              fetchSavedResults();
            });
        } else if (statusData.status === "error") {
          setVideoErrorMsg(statusData.error || "Fehler bei der Verarbeitung");
          setVideoLoading(false);
          saveJob(null);
        } else {
          // Noch in Verarbeitung → Polling fortsetzen
          setVideoLoading(true);
          setVideoProgress(statusData.progress || 0);
          setVideoStatus("⏳ Verarbeitung läuft (wiederhergestellt)...");
          startPolling(job_id);
        }
      })
      .catch(() => {
        // Server nicht erreichbar, gespeicherten Job löschen
        saveJob(null);
      });
  // eslint-disable-next-line
  }, []);

  const startPolling = (job_id) => {
    if (pollingRef.current) clearInterval(pollingRef.current);
    pollingRef.current = setInterval(async () => {
      try {
        const statusRes = await fetch(`${API}/job_status/${job_id}`);
        const statusData = await statusRes.json();

        // Server-Fortschritt 0-100 → skaliert auf 30-99% in der UI
        const scaled = Math.round(30 + (statusData.progress || 0) * 0.69);
        setVideoProgress(Math.min(scaled, 99));

        if (statusData.status === "processing") {
          setVideoStatus(`⚙️ KI analysiert Video... ${statusData.progress || 0}%`);
        } else if (statusData.status === "pending") {
          setVideoStatus("⏳ Warte auf freien Prozessor...");
        }

        if (statusData.status === "done") {
          clearInterval(pollingRef.current);
          pollingRef.current = null;
          setVideoStatus("✅ Fertig! Video wird geladen...");
          setVideoProgress(100);
          const resultRes = await fetch(`${API}/job_result/${job_id}`);
          const blob = await resultRes.blob();
          setVideoResultUrl(URL.createObjectURL(blob));
          setVideoStatus("✅ Fertig!");
          setVideoLoading(false);
          saveJob(null);
          fetchSavedResults();
        } else if (statusData.status === "error") {
          clearInterval(pollingRef.current);
          pollingRef.current = null;
          setVideoErrorMsg(`❌ Fehler: ${statusData.error || "Verarbeitungsfehler"}`);
          setVideoLoading(false);
          saveJob(null);
        }
      } catch (err) {
        clearInterval(pollingRef.current);
        pollingRef.current = null;
        setVideoErrorMsg("Verbindung zum Server verloren.");
        setVideoLoading(false);
      }
    }, 1500);
  };

  // States for Live Camera
  const [liveTargetImage, setLiveTargetImage] = useState(null);
  const [cameraUrl, setCameraUrl] = useState("0"); // Default: Webcam 0
  const [isStreaming, setIsStreaming] = useState(false);
  const [liveMode, setLiveMode] = useState("browser"); // "browser" (getUserMedia + Canvas) | "mjpeg" (RTSP/Fallback)
  const [liveInferenceMs, setLiveInferenceMs] = useState(null);
  const [streamKey, setStreamKey] = useState(0);
  const [liveErrorMsg, setLiveErrorMsg] = useState("");
  const liveVideoRef = useRef(null);
  const liveOverlayRef = useRef(null);
  const liveStreamRef = useRef(null);

  // States for Detect Faces in Video (Area 5)
  const [detectVideoFile, setDetectVideoFile] = useState(null);
  const [detectVideoPreview, setDetectVideoPreview] = useState(null);
  const [detectVideoResultUrl, setDetectVideoResultUrl] = useState(null);
  const [detectVideoLoading, setDetectVideoLoading] = useState(false);
  const [detectVideoErrorMsg, setDetectVideoErrorMsg] = useState("");
  const [detectVideoProgress, setDetectVideoProgress] = useState(0);
  const [detectVideoStatus, setDetectVideoStatus] = useState("");
  const detectVideoPollingRef = useRef(null);

  // States for Detect Faces in Image (Area 6)
  const [detectImageFile, setDetectImageFile] = useState(null);
  const [detectImagePreview, setDetectImagePreview] = useState(null);
  const [detectImageResultUrl, setDetectImageResultUrl] = useState(null);
  const [detectImageLoading, setDetectImageLoading] = useState(false);
  const [detectImageErrorMsg, setDetectImageErrorMsg] = useState("");
  const detectImagePollingRef = useRef(null);

  const handleImage1Change = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImage1(file);
      setImage1Preview(URL.createObjectURL(file));
    }
  };

  const handleImage2Change = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImage2(file);
      setImage2Preview(URL.createObjectURL(file));
    }
  };

  const handleTargetImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setTargetImage(file);
      setTargetImagePreview(URL.createObjectURL(file));
    }
  };

  const handleGroupImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setGroupImage(file);
      setGroupImagePreview(URL.createObjectURL(file));
    }
  };

  const handleVideoTargetImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setVideoTargetImage(file);
      setVideoTargetImagePreview(URL.createObjectURL(file));
    }
  };

  const handleVideoFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setVideoFile(file);
      setVideoFilePreview(URL.createObjectURL(file));
    }
  };

  const handleDetectVideoFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setDetectVideoFile(file);
      setDetectVideoPreview(URL.createObjectURL(file));
    }
  };

  const handleDetectImageFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setDetectImageFile(file);
      setDetectImagePreview(URL.createObjectURL(file));
    }
  };

  const handleMatch = async () => {
    if (!image1 || !image2) {
      setMatchErrorMsg("Bitte lade zuerst beide Bilder hoch!");
      return;
    }
    setMatchLoading(true);
    setMatchErrorMsg("");
    setMatchResult(null);
    const formData = new FormData();
    formData.append("image1", image1);
    formData.append("image2", image2);
    formData.append("model_name", selectedModel);
    try {
      const response = await fetch(`${API}/match_faces`, { method: "POST", body: formData });
      const data = await response.json();
      if (data.status === "error") setMatchErrorMsg(data.message);
      else setMatchResult(data);
    } catch (error) {
      setMatchErrorMsg("Fehler bei der Serververbindung.");
    } finally {
      setMatchLoading(false);
    }
  };

  const handleFind = async () => {
    if (!targetImage || !groupImage) {
      setFindErrorMsg("Bitte lade das Zielbild und das Gruppenbild hoch!");
      return;
    }
    setFindLoading(true);
    setFindErrorMsg("");
    setFindResult(null);
    setImageWithBoxes(null);
    const formData = new FormData();
    formData.append("target_image", targetImage);
    formData.append("group_image", groupImage);
    formData.append("model_name", selectedModel);
    try {
      const response = await fetch(`${API}/find_face_in_group`, { method: "POST", body: formData });
      const data = await response.json();
      if (data.status === "error") {
        setFindErrorMsg(data.message);
      } else {
        setFindResult(data);
        if (data.matches_found > 0) drawBoxesOnImage(data.matches);
      }
    } catch (error) {
      setFindErrorMsg("Fehler bei der Serververbindung.");
    } finally {
      setFindLoading(false);
    }
  };

  const handleVideoFind = async () => {
    if (!videoTargetImage || !videoFile) {
      setVideoErrorMsg("Bitte lade das Zielbild und die Videodatei hoch!");
      return;
    }
    setVideoLoading(true);
    setVideoErrorMsg("");
    setVideoResultUrl(null);
    setVideoProgress(0);
    setVideoStatus("📤 Wird hochgeladen...");

    const formData = new FormData();
    formData.append("target_image", videoTargetImage);
    formData.append("video_file", videoFile);

    try {
      // XHR für Upload-Fortschritt
      const job_id = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", `${API}/find_face_in_video`);
        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) {
            const pct = Math.round((e.loaded / e.total) * 30); // Upload = 0-30%
            setVideoProgress(pct);
            setVideoStatus(`📤 Hochladen... ${pct}%`);
          }
        };
        xhr.onload = () => {
          if (xhr.status >= 200 && xhr.status < 300) {
            const data = JSON.parse(xhr.responseText);
            if (data.job_id) resolve(data.job_id);
            else reject(new Error(data.message || "Unbekannter Fehler"));
          } else {
            reject(new Error(`HTTP ${xhr.status}`));
          }
        };
        xhr.onerror = () => reject(new Error("Netzwerkfehler beim Upload"));
        xhr.send(formData);
      });

      // Job-ID in localStorage speichern → überlebt Browser-Reload
      saveJob({ job_id });

      setVideoProgress(30);
      setVideoStatus("⚙️ Verarbeitung läuft...");
      startPolling(job_id);
    } catch (error) {
      setVideoErrorMsg(error.message);
      setVideoLoading(false);
      saveJob(null);
    }
  };

  const handleDetectVideo = async () => {
    if (!detectVideoFile) {
      setDetectVideoErrorMsg("Bitte lade eine Videodatei hoch!");
      return;
    }
    setDetectVideoLoading(true);
    setDetectVideoErrorMsg("");
    setDetectVideoResultUrl(null);
    setDetectVideoProgress(0);
    setDetectVideoStatus("📤 Wird hochgeladen...");

    const formData = new FormData();
    formData.append("video_file", detectVideoFile);
    try {
      const job_id = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", `${API}/detect_faces_in_video`);
        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) {
            const pct = Math.round((e.loaded / e.total) * 30);
            setDetectVideoProgress(pct);
            setDetectVideoStatus(`📤 Hochladen... ${pct}%`);
          }
        };
        xhr.onload = () => {
          if (xhr.status >= 200 && xhr.status < 300) {
            const data = JSON.parse(xhr.responseText);
            if (data.job_id) resolve(data.job_id);
            else reject(new Error(data.message || "Fehler"));
          } else {
            reject(new Error(`HTTP ${xhr.status}`));
          }
        };
        xhr.onerror = () => reject(new Error("Netzwerkfehler"));
        xhr.send(formData);
      });

      setDetectVideoProgress(30);
      setDetectVideoStatus("⚙️ Verarbeitung läuft...");

      if (detectVideoPollingRef.current) clearInterval(detectVideoPollingRef.current);
      detectVideoPollingRef.current = setInterval(async () => {
        try {
          const s = await fetch(`${API}/job_status/${job_id}`).then(r => r.json());
          const scaled = Math.round(30 + (s.progress || 0) * 0.69);
          setDetectVideoProgress(Math.min(scaled, 99));
          if (s.status === "processing") {
            setDetectVideoStatus(`⚙️ KI analysiert Video... ${s.progress || 0}%`);
          }
          if (s.status === "done") {
            clearInterval(detectVideoPollingRef.current);
            setDetectVideoStatus("✅ Fertig! Video wird geladen...");
            setDetectVideoProgress(100);
            const blob = await fetch(`${API}/job_result/${job_id}`).then(r => r.blob());
            setDetectVideoResultUrl(URL.createObjectURL(blob));
            setDetectVideoStatus("✅ Fertig!");
            setDetectVideoLoading(false);
            fetchSavedResults();
          } else if (s.status === "error") {
            clearInterval(detectVideoPollingRef.current);
            setDetectVideoErrorMsg(`❌ ${s.error || "Verarbeitungsfehler"}`);
            setDetectVideoLoading(false);
          }
        } catch {
          clearInterval(detectVideoPollingRef.current);
          setDetectVideoErrorMsg("Verbindung verloren.");
          setDetectVideoLoading(false);
        }
      }, 1500);
    } catch (error) {
      setDetectVideoErrorMsg(error.message);
      setDetectVideoLoading(false);
    }
  };

  const handleDetectImage = async () => {
    if (!detectImageFile) {
      setDetectImageErrorMsg("Bitte lade ein Bild hoch!");
      return;
    }
    setDetectImageLoading(true);
    setDetectImageErrorMsg("");
    setDetectImageResultUrl(null);

    const formData = new FormData();
    formData.append("image", detectImageFile);
    try {
      const uploadRes = await fetch(`${API}/detect_faces_in_image`, { method: "POST", body: formData });
      if (!uploadRes.ok) throw new Error("Upload fehlgeschlagen");
      const { job_id } = await uploadRes.json();

      if (detectImagePollingRef.current) clearInterval(detectImagePollingRef.current);
      detectImagePollingRef.current = setInterval(async () => {
        try {
          const s = await fetch(`${API}/job_status/${job_id}`).then(r => r.json());
          if (s.status === "done") {
            clearInterval(detectImagePollingRef.current);
            const blob = await fetch(`${API}/job_result/${job_id}`).then(r => r.blob());
            setDetectImageResultUrl(URL.createObjectURL(blob));
            setDetectImageLoading(false);
            fetchSavedResults();
          } else if (s.status === "error") {
            clearInterval(detectImagePollingRef.current);
            setDetectImageErrorMsg(s.error || "Verarbeitungsfehler");
            setDetectImageLoading(false);
          }
        } catch {
          clearInterval(detectImagePollingRef.current);
          setDetectImageErrorMsg("Verbindung verloren.");
          setDetectImageLoading(false);
        }
      }, 500);
    } catch (error) {
      setDetectImageErrorMsg(error.message);
      setDetectImageLoading(false);
    }
  };

  const stopBrowserCamera = () => {
    if (liveStreamRef.current) {
      liveStreamRef.current.getTracks().forEach((t) => t.stop());
      liveStreamRef.current = null;
    }
    if (liveVideoRef.current) {
      liveVideoRef.current.srcObject = null;
    }
    if (liveOverlayRef.current) {
      const ctx = liveOverlayRef.current.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, liveOverlayRef.current.width, liveOverlayRef.current.height);
    }
    setLiveInferenceMs(null);
  };

  useEffect(() => {
    if (!isStreaming || liveMode !== "browser") return;
    let cancelled = false;
    const videoEl = liveVideoRef.current;
    const stream = liveStreamRef.current;
    if (!videoEl || !stream) return;

    videoEl.srcObject = stream;
    videoEl.play().catch(() => {});

    const captureCanvas = document.createElement("canvas");
    const captureCtx = captureCanvas.getContext("2d");

    const drawOverlay = (matches, srcW, srcH) => {
      const overlay = liveOverlayRef.current;
      if (!overlay) return;
      if (overlay.width !== srcW || overlay.height !== srcH) {
        overlay.width = srcW;
        overlay.height = srcH;
      }
      const ctx = overlay.getContext("2d");
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      if (!matches || matches.length === 0) return;
      ctx.strokeStyle = "#00FF00";
      ctx.fillStyle = "#00FF00";
      ctx.lineWidth = Math.max(2, Math.round(srcW / 240));
      ctx.font = `bold ${Math.max(14, Math.round(srcW / 32))}px Arial`;
      matches.forEach((m) => {
        const [x1, y1, x2, y2] = m.bbox;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const label = `MATCH ${(m.similarity_score * 100).toFixed(0)}%`;
        const textY = y1 > 22 ? y1 - 6 : y2 + 20;
        ctx.fillText(label, x1, textY);
      });
    };

    const runLoop = async () => {
      while (!cancelled) {
        if (videoEl.readyState >= 2 && videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
          const maxW = 640;
          const scale = videoEl.videoWidth > maxW ? maxW / videoEl.videoWidth : 1;
          const cw = Math.round(videoEl.videoWidth * scale);
          const ch = Math.round(videoEl.videoHeight * scale);
          if (captureCanvas.width !== cw || captureCanvas.height !== ch) {
            captureCanvas.width = cw;
            captureCanvas.height = ch;
          }
          captureCtx.drawImage(videoEl, 0, 0, cw, ch);

          const blob = await new Promise((resolve) =>
            captureCanvas.toBlob(resolve, "image/jpeg", 0.72)
          );
          if (cancelled) break;
          if (blob) {
            try {
              const fd = new FormData();
              fd.append("frame", blob, "frame.jpg");
              const res = await fetch(`${API}/analyze_live_frame`, { method: "POST", body: fd });
              if (!cancelled && res.ok) {
                const data = await res.json();
                if (data.status === "success") {
                  drawOverlay(data.matches, data.width || cw, data.height || ch);
                  if (typeof data.inference_ms === "number") {
                    setLiveInferenceMs(data.inference_ms);
                  }
                }
              }
            } catch {
              // Kurzzeitig ignorieren und weiterversuchen
            }
          }
        }
        await new Promise((r) => setTimeout(r, 40));
      }
    };

    runLoop();

    return () => {
      cancelled = true;
    };
  }, [isStreaming, liveMode]);

  useEffect(() => {
    return () => stopBrowserCamera();
  }, []);

  const startLiveStream = async () => {
    if (!liveTargetImage) {
      setLiveErrorMsg("Bitte lade zuerst ein Zielbild hoch!");
      return;
    }
    setLiveErrorMsg("");
    stopBrowserCamera();

    const formData = new FormData();
    formData.append("target_image", liveTargetImage);
    formData.append("model_name", selectedModel);

    try {
      const response = await fetch(`${API}/set_live_target`, { method: "POST", body: formData });
      const data = await response.json();
      if (data.status === "error") {
        setLiveErrorMsg(data.message);
        return;
      }

      const trimmedUrl = cameraUrl.trim();
      const isLocalIndex = trimmedUrl === "" || /^\d+$/.test(trimmedUrl);

      if (isLocalIndex && navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        try {
          let videoConstraints = {
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { ideal: 30 },
          };
          const camIdx = trimmedUrl === "" ? 0 : parseInt(trimmedUrl, 10);
          if (camIdx > 0 && navigator.mediaDevices.enumerateDevices) {
            const devices = (await navigator.mediaDevices.enumerateDevices()).filter(
              (d) => d.kind === "videoinput"
            );
            if (devices[camIdx] && devices[camIdx].deviceId) {
              videoConstraints.deviceId = { exact: devices[camIdx].deviceId };
            }
          }
          const mediaStream = await navigator.mediaDevices.getUserMedia({
            video: videoConstraints,
            audio: false,
          });
          liveStreamRef.current = mediaStream;
          setLiveMode("browser");
          setIsStreaming(true);
          return;
        } catch {
          // Fallback auf Server-MJPEG-Stream falls Browser-Webcam nicht erlaubt/verfügbar
        }
      }

      setLiveMode("mjpeg");
      setStreamKey(Date.now());
      setIsStreaming(true);
    } catch (error) {
      setLiveErrorMsg("Fehler beim Setzen des Zielbildes.");
    }
  };

  const stopLiveStream = () => {
    stopBrowserCamera();
    setIsStreaming(false);
    fetch(`${API}/stop_live_stream`, { method: "POST" }).catch(() => {});
  };

  const handleShutdownServer = async () => {
    if (serverStatus !== "running") return;
    setServerStatus("stopping");

    // Lokale Webcam & laufende Polling-Intervalle sofort stoppen
    stopBrowserCamera();
    setIsStreaming(false);
    if (pollingRef.current) {
      clearInterval(pollingRef.current);
      pollingRef.current = null;
    }
    if (detectVideoPollingRef.current) {
      clearInterval(detectVideoPollingRef.current);
      detectVideoPollingRef.current = null;
    }
    if (detectImagePollingRef.current) {
      clearInterval(detectImagePollingRef.current);
      detectImagePollingRef.current = null;
    }
    setVideoLoading(false);
    setDetectVideoLoading(false);
    setDetectImageLoading(false);

    try {
      await fetch(`${API}/shutdown`, { method: "POST" });
    } catch {
      // Server hat sich ggf. bereits während der Antwort beendet
    }
    setServerStatus("stopped");
    setGpuInfo(null);
  };

  const drawBoxesOnImage = (matches) => {
    const reader = new FileReader();
    reader.onload = (event) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0);
        ctx.strokeStyle = '#00FF00';
        ctx.lineWidth = Math.max(2, img.width / 400);
        ctx.font = `bold ${Math.max(12, img.width / 80)}px Arial`;
        ctx.fillStyle = "#00FF00";
        matches.forEach(match => {
          const [x1, y1, x2, y2] = match.bbox;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          const scoreText = `${(match.similarity_score * 100).toFixed(1)}%`;
          ctx.fillText(scoreText, x1, y1 > 20 ? y1 - 5 : y2 + 20);
        });
        setImageWithBoxes(canvas.toDataURL());
      };
      img.src = event.target.result;
    };
    reader.readAsDataURL(groupImage);
  };

  return (
    <div style={{ maxWidth: "1400px", margin: "0 auto", padding: "20px", fontFamily: "sans-serif", textAlign: "center" }}>
      <h1>Gesichtserkennung AI</h1>

      {/* Status-Leiste: GPU-Badge + Server-Beenden-Button */}
      <div style={{
        display: "flex", justifyContent: "center", alignItems: "center",
        flexWrap: "wrap", gap: "10px", marginBottom: "16px"
      }}>
        {gpuInfo && serverStatus === "running" && (
          <div style={{
            display: "inline-flex", alignItems: "center", gap: "8px",
            padding: "6px 16px", borderRadius: "20px",
            backgroundColor: gpuInfo.gpu_acceleration ? "#e8f5e9" : "#fff3e0",
            border: `1px solid ${gpuInfo.gpu_acceleration ? "#4caf50" : "#ff9800"}`,
            fontSize: "13px", fontWeight: "bold",
            color: gpuInfo.gpu_acceleration ? "#2e7d32" : "#e65100"
          }}>
            <span>{gpuInfo.gpu_acceleration ? "⚡ GPU aktiv" : "🖥️ CPU Modus"}</span>
            <span style={{ fontWeight: "normal", color: "#555" }}>
              {gpuInfo.active_provider}
            </span>
          </div>
        )}

        <button
          onClick={handleShutdownServer}
          disabled={serverStatus !== "running"}
          style={{
            display: "inline-flex", alignItems: "center", gap: "6px",
            padding: "6px 16px", borderRadius: "20px",
            border: "none", fontSize: "13px", fontWeight: "bold",
            cursor: serverStatus === "running" ? "pointer" : "default",
            backgroundColor: serverStatus === "running" ? "#dc3545" : "#6c757d",
            color: "white",
            boxShadow: serverStatus === "running" ? "0 1px 3px rgba(0,0,0,0.18)" : "none"
          }}
          title="Beendet Backend, laufende Video-/Kamera-Prozesse und schließt die Konsole automatisch"
        >
          {serverStatus === "running" && "⏻ Server beenden"}
          {serverStatus === "stopping" && "⏳ Wird beendet..."}
          {serverStatus === "stopped" && "✅ Server beendet"}
        </button>
      </div>

      {serverStatus === "stopped" && (
        <div style={{
          maxWidth: "700px", margin: "0 auto 20px auto", padding: "12px 18px",
          borderRadius: "8px", backgroundColor: "#e8f5e9", border: "1px solid #4caf50",
          color: "#1b5e20", fontSize: "14px", fontWeight: "bold"
        }}>
          ✅ Server und alle Prozesse wurden beendet – das Konsolenfenster schließt sich automatisch. Du kannst diesen Browser-Tab jetzt schließen.
        </div>
      )}

      {/* ── Ergebnis-Galerie ── */}
      <div style={{
        marginBottom: "24px", padding: "16px 20px",
        backgroundColor: "#f8f9fa", borderRadius: "10px",
        border: "1px solid #dee2e6", maxWidth: "900px", margin: "0 auto 24px auto"
      }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: galleryOpen ? "14px" : "0" }}>
          <h3 style={{ margin: 0, fontSize: "16px" }}>
            🗂️ Gespeicherte Ergebnisse
            {savedResults.length > 0 && (
              <span style={{ marginLeft: "8px", backgroundColor: "#6c757d", color: "#fff", borderRadius: "12px", padding: "2px 8px", fontSize: "12px" }}>
                {savedResults.length}
              </span>
            )}
          </h3>
          <button
            onClick={() => { setGalleryOpen(o => !o); fetchSavedResults(); }}
            style={{ padding: "5px 14px", cursor: "pointer", border: "1px solid #adb5bd", borderRadius: "6px", backgroundColor: "#fff", fontSize: "13px" }}
          >
            {galleryOpen ? "▲ Schließen" : "▼ Öffnen"}
          </button>
        </div>

        {galleryOpen && (
          savedResults.length === 0 ? (
            <p style={{ color: "#888", fontSize: "14px", textAlign: "center", margin: "10px 0" }}>
              Noch keine Ergebnisse gespeichert.
            </p>
          ) : (
            <div>
              {/* Dropdown */}
              <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "14px" }}>
                <label style={{ fontWeight: "bold", fontSize: "14px", whiteSpace: "nowrap" }}>Ergebnis wählen:</label>
                <select
                  value={selectedResult ? selectedResult.filename : ""}
                  onChange={e => {
                    const found = savedResults.find(r => r.filename === e.target.value);
                    setSelectedResult(found || null);
                  }}
                  style={{ flex: 1, padding: "7px 10px", borderRadius: "6px", border: "1px solid #ced4da", fontSize: "14px" }}
                >
                  <option value="">— Bitte wählen —</option>
                  {savedResults.map(r => (
                    <option key={r.filename} value={r.filename}>
                      [{r.created_at}] {r.label} – {r.filename.slice(-20)}
                    </option>
                  ))}
                </select>
                {selectedResult && (
                  <button
                    onClick={() => handleDeleteResult(selectedResult.filename)}
                    title="Ergebnis löschen"
                    style={{ padding: "7px 12px", cursor: "pointer", border: "1px solid #dc3545", borderRadius: "6px", backgroundColor: "#fff5f5", color: "#dc3545", fontWeight: "bold", fontSize: "13px" }}
                  >
                    🗑 Löschen
                  </button>
                )}
              </div>

              {/* Vorschau */}
              {selectedResult && (
                <div style={{ textAlign: "center", backgroundColor: "#fff", borderRadius: "8px", padding: "12px", border: "1px solid #dee2e6" }}>
                  <p style={{ margin: "0 0 10px 0", fontSize: "13px", color: "#555" }}>
                    <strong>{selectedResult.label}</strong> &nbsp;·&nbsp; {selectedResult.created_at}
                  </p>
                  {selectedResult.media_type === "video/mp4" ? (
                    <video
                      key={selectedResult.filename}
                      src={`${API}/results/${encodeURIComponent(selectedResult.filename)}`}
                      controls
                      style={{ maxWidth: "100%", maxHeight: "420px", borderRadius: "8px" }}
                    />
                  ) : (
                    <img
                      key={selectedResult.filename}
                      src={`${API}/results/${encodeURIComponent(selectedResult.filename)}`}
                      alt={selectedResult.label}
                      style={{ maxWidth: "100%", maxHeight: "420px", borderRadius: "8px" }}
                    />
                  )}
                  <div style={{ marginTop: "10px" }}>
                    <a
                      href={`${API}/results/${encodeURIComponent(selectedResult.filename)}`}
                      download={selectedResult.filename}
                      style={{ padding: "7px 18px", backgroundColor: "#0d6efd", color: "#fff", borderRadius: "6px", textDecoration: "none", fontSize: "13px", fontWeight: "bold" }}
                    >
                      ⬇ Herunterladen
                    </a>
                  </div>
                </div>
              )}
            </div>
          )
        )}
      </div>

      <div style={{ marginBottom: "30px", padding: "15px", backgroundColor: "#f0f0f0", borderRadius: "8px", maxWidth: "600px", margin: "0 auto 30px auto" }}>
        <label style={{ fontWeight: "bold", marginRight: "10px" }}>Wähle das KI-Modell:</label>
        <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)} style={{ padding: "8px", borderRadius: "4px", border: "1px solid #ccc" }}>
          <option value="buffalo_l">Buffalo Large (Genau, Langsamer)</option>
          <option value="buffalo_s">Buffalo Small (Schnell, Ungenauer)</option>
        </select>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "30px" }}>
      
        {/* Area 1 */}
        <div style={{ border: "1px solid #eee", padding: "20px", borderRadius: "8px", backgroundColor: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.1)" }}>
          <h2>1. Gesichter vergleichen</h2>
          <div style={{ display: "flex", justifyContent: "center", gap: "10px", margin: "20px 0" }}>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Person A</h3>
              <input type="file" accept="image/*" onChange={handleImage1Change} style={{ width: "100%" }} />
              {image1Preview && <img src={image1Preview} alt="Preview A" style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Person B</h3>
              <input type="file" accept="image/*" onChange={handleImage2Change} style={{ width: "100%" }} />
              {image2Preview && <img src={image2Preview} alt="Preview B" style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
          </div>
          <button onClick={handleMatch} disabled={matchLoading} style={{ padding: "10px 20px", fontSize: "16px", cursor: "pointer", backgroundColor: matchLoading ? "#ccc" : "#000", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold", width: "100%" }}>
            {matchLoading ? "Berechne..." : "Vergleichen"}
          </button>
          {matchErrorMsg && <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>⚠️ {matchErrorMsg}</div>}
          {matchResult && (
            <div style={{ marginTop: "20px", padding: "15px", backgroundColor: matchResult.match ? "#e6fffa" : "#fff5f5", border: `2px solid ${matchResult.match ? "#38b2ac" : "#fc8181"}`, borderRadius: "8px" }}>
              <h2>{matchResult.match ? "✅ Match!" : "❌ Kein Match."}</h2>
              <div style={{ display: 'flex', justifyContent: 'center', gap: '10px', marginTop: '15px' }}>
                {image1Preview && <img src={image1Preview} alt="Result A" style={{ maxWidth: '45%', borderRadius: '8px' }} />}
                {image2Preview && <img src={image2Preview} alt="Result B" style={{ maxWidth: '45%', borderRadius: '8px' }} />}
              </div>
              <p style={{ fontSize: "16px", marginTop: '15px' }}>Ähnlichkeit: <strong>{(matchResult.similarity_score * 100).toFixed(2)}%</strong></p>
              <p style={{ fontSize: "12px", color: "#555" }}>Modell: {matchResult.model_used}</p>
            </div>
          )}
        </div>

        {/* Area 2 */}
        <div style={{ border: "1px solid #eee", padding: "20px", borderRadius: "8px", backgroundColor: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.1)" }}>
          <h2>2. Person im Gruppenbild finden</h2>
          <div style={{ display: "flex", justifyContent: "center", gap: "10px", margin: "20px 0" }}>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Person A (Ziel)</h3>
              <input type="file" accept="image/*" onChange={handleTargetImageChange} style={{ width: "100%" }} />
              {targetImagePreview && <img src={targetImagePreview} alt="Preview Target" style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Gruppenbild</h3>
              <input type="file" accept="image/*" onChange={handleGroupImageChange} style={{ width: "100%" }} />
              {groupImagePreview && <img src={groupImagePreview} alt="Preview Group" style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
          </div>
          <button onClick={handleFind} disabled={findLoading} style={{ padding: "10px 20px", fontSize: "16px", cursor: "pointer", backgroundColor: findLoading ? "#ccc" : "#007bff", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold", width: "100%" }}>
            {findLoading ? "Suche läuft..." : "Suchen"}
          </button>
          {findErrorMsg && <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>⚠️ {findErrorMsg}</div>}
          {findResult && (
            <div style={{ marginTop: "20px" }}>
              <h3>Ergebnis</h3>
              <p style={{fontSize: "16px", fontWeight: "bold"}}>{findResult.matches_found > 0 ? `✅ ${findResult.matches_found} Treffer!` : "❌ Keine Treffer."}</p>
              <p style={{ fontSize: "12px", color: "#555" }}>Modell: {findResult.model_used}</p>
              {imageWithBoxes && <img src={imageWithBoxes} alt="Group with detected faces" style={{ maxWidth: '100%', borderRadius: '8px', marginTop: '10px' }} />}
            </div>
          )}
        </div>

        {/* Area 3 */}
        <div style={{ border: "1px solid #eee", padding: "20px", borderRadius: "8px", backgroundColor: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.1)" }}>
          <h2>3. Person im Video finden</h2>
          <div style={{ display: "flex", justifyContent: "center", gap: "10px", margin: "20px 0" }}>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Person A (Ziel)</h3>
              <input type="file" accept="image/*" onChange={handleVideoTargetImageChange} style={{ width: "100%" }} />
              {videoTargetImagePreview && <img src={videoTargetImagePreview} alt="Preview Target Video" style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Video</h3>
              <input type="file" accept="video/*" onChange={handleVideoFileChange} style={{ width: "100%" }} />
              {videoFilePreview && <video src={videoFilePreview} controls style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
          </div>

          <div style={{ display: "flex", gap: "10px" }}>
            <button
              onClick={handleVideoFind}
              disabled={videoLoading}
              style={{ flex: 1, padding: "10px 20px", fontSize: "16px", cursor: videoLoading ? "not-allowed" : "pointer", backgroundColor: videoLoading ? "#ccc" : "#28a745", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold" }}
            >
              {videoLoading ? "Verarbeitung läuft..." : "Im Video suchen"}
            </button>
            {videoLoading && (
              <button
                onClick={() => {
                  if (pollingRef.current) clearInterval(pollingRef.current);
                  setVideoLoading(false);
                  setVideoStatus("");
                  setVideoProgress(0);
                  saveJob(null);
                }}
                style={{ padding: "10px 16px", fontSize: "14px", cursor: "pointer", backgroundColor: "#dc3545", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold" }}
              >
                ✕ Abbrechen
              </button>
            )}
          </div>

          {/* Fortschrittsanzeige */}
          {videoLoading && (
            <div style={{ marginTop: "16px" }}>
              {videoStatus.includes("wiederhergestellt") && (
                <div style={{ marginBottom: "8px", padding: "8px 12px", backgroundColor: "#fff8e1", border: "1px solid #ffc107", borderRadius: "6px", fontSize: "13px", color: "#795548" }}>
                  🔄 Browser wurde neu geladen – Verarbeitung läuft weiter im Hintergrund
                </div>
              )}
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px", fontSize: "14px", color: "#555" }}>
                <span>{videoStatus}</span>
                <span>{videoProgress}%</span>
              </div>
              <div style={{ width: "100%", height: "12px", backgroundColor: "#e0e0e0", borderRadius: "6px", overflow: "hidden" }}>
                <div style={{
                  width: `${videoProgress}%`,
                  height: "100%",
                  backgroundColor: "#28a745",
                  borderRadius: "6px",
                  transition: "width 0.4s ease"
                }} />
              </div>
            </div>
          )}

          {videoErrorMsg && <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>⚠️ {videoErrorMsg}</div>}
          {videoResultUrl && (
            <div style={{ marginTop: "20px" }}>
              <h3>Ergebnis-Video</h3>
              <video src={videoResultUrl} controls autoPlay style={{ maxWidth: '100%', borderRadius: '8px' }} />
            </div>
          )}
        </div>

        {/* Area 4 */}
        <div style={{ border: "1px solid #eee", padding: "20px", borderRadius: "8px", backgroundColor: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.1)" }}>
          <h2>4. Live-Kamera Überwachung</h2>
          <div style={{ display: "flex", justifyContent: "center", gap: "10px", margin: "20px 0" }}>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Person A (Ziel)</h3>
              <input type="file" accept="image/*" onChange={(e) => setLiveTargetImage(e.target.files[0])} style={{ width: "100%" }} />
            </div>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Kamera URL / Index</h3>
              <input 
                type="text" 
                value={cameraUrl} 
                onChange={(e) => setCameraUrl(e.target.value)} 
                placeholder="0 oder rtsp://..."
                style={{ width: "90%", padding: "8px", marginTop: "10px" }}
              />
              <p style={{fontSize: "10px", color: "#666"}}>0 = Webcam, oder RTSP-Link</p>
            </div>
          </div>
          
          {!isStreaming ? (
            <button onClick={startLiveStream} style={{ padding: "10px 20px", fontSize: "16px", cursor: "pointer", backgroundColor: "#d63384", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold", width: "100%" }}>
              Live-Überwachung starten
            </button>
          ) : (
            <button onClick={stopLiveStream} style={{ padding: "10px 20px", fontSize: "16px", cursor: "pointer", backgroundColor: "#dc3545", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold", width: "100%" }}>
              Stoppen
            </button>
          )}

          {liveErrorMsg && <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>⚠️ {liveErrorMsg}</div>}

          {isStreaming && (
            <div style={{ marginTop: "20px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                <h3 style={{ margin: 0 }}>Live Feed</h3>
                <span style={{ fontSize: "12px", color: "#555", backgroundColor: "#f1f3f5", padding: "3px 10px", borderRadius: "12px" }}>
                  {liveMode === "browser"
                    ? `⚡ Direkt-Webcam${liveInferenceMs !== null ? ` • KI: ${liveInferenceMs} ms` : ""}`
                    : "📡 Server-Stream (MJPEG)"}
                </span>
              </div>
              {liveMode === "browser" ? (
                <div style={{ position: "relative", display: "inline-block", maxWidth: "100%" }}>
                  <video
                    ref={liveVideoRef}
                    autoPlay
                    playsInline
                    muted
                    style={{ display: "block", maxWidth: "100%", borderRadius: "8px", border: "2px solid #d63384" }}
                  />
                  <canvas
                    ref={liveOverlayRef}
                    style={{ position: "absolute", top: 0, left: 0, width: "100%", height: "100%", pointerEvents: "none", borderRadius: "8px" }}
                  />
                </div>
              ) : (
                <img
                  src={`${API}/video_feed?url=${encodeURIComponent(cameraUrl)}&model_name=${selectedModel}&t=${streamKey}`}
                  alt="Live Stream"
                  style={{ maxWidth: '100%', borderRadius: '8px', border: "2px solid #d63384" }}
                />
              )}
            </div>
          )}
        </div>

        {/* Area 5: Detect Faces in Video */}
        <div style={{ border: "1px solid #eee", padding: "20px", borderRadius: "8px", backgroundColor: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.1)" }}>
          <h2>5. Alle Gesichter im Video erkennen</h2>
          <div style={{ display: "flex", justifyContent: "center", gap: "10px", margin: "20px 0" }}>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "100%" }}>
              <h3>Video</h3>
              <input type="file" accept="video/*" onChange={handleDetectVideoFileChange} style={{ width: "100%" }} />
              {detectVideoPreview && <video src={detectVideoPreview} controls style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
          </div>
          <div style={{ display: "flex", gap: "10px" }}>
            <button onClick={handleDetectVideo} disabled={detectVideoLoading} style={{ flex: 1, padding: "10px 20px", fontSize: "16px", cursor: detectVideoLoading ? "not-allowed" : "pointer", backgroundColor: detectVideoLoading ? "#ccc" : "#6f42c1", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold" }}>
              {detectVideoLoading ? "Verarbeitung läuft..." : "Gesichter erkennen"}
            </button>
            {detectVideoLoading && (
              <button onClick={() => { clearInterval(detectVideoPollingRef.current); setDetectVideoLoading(false); setDetectVideoStatus(""); setDetectVideoProgress(0); }}
                style={{ padding: "10px 16px", fontSize: "14px", cursor: "pointer", backgroundColor: "#dc3545", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold" }}>
                ✕
              </button>
            )}
          </div>
          {detectVideoLoading && (
            <div style={{ marginTop: "14px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "4px", fontSize: "14px", color: "#555" }}>
                <span>{detectVideoStatus}</span><span>{detectVideoProgress}%</span>
              </div>
              <div style={{ width: "100%", height: "12px", backgroundColor: "#e0e0e0", borderRadius: "6px", overflow: "hidden" }}>
                <div style={{ width: `${detectVideoProgress}%`, height: "100%", backgroundColor: "#6f42c1", borderRadius: "6px", transition: "width 0.4s ease" }} />
              </div>
            </div>
          )}
          {detectVideoErrorMsg && <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>⚠️ {detectVideoErrorMsg}</div>}
          {detectVideoResultUrl && (
            <div style={{ marginTop: "20px" }}>
              <h3>Ergebnis-Video</h3>
              <video src={detectVideoResultUrl} controls autoPlay style={{ maxWidth: '100%', borderRadius: '8px' }} />
            </div>
          )}
        </div>

        {/* Area 6: Detect Faces in Image */}
        <div style={{ border: "1px solid #eee", padding: "20px", borderRadius: "8px", backgroundColor: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.1)" }}>
          <h2>6. Alle Gesichter im Bild erkennen</h2>
          <div style={{ display: "flex", justifyContent: "center", gap: "10px", margin: "20px 0" }}>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "100%" }}>
              <h3>Bild</h3>
              <input type="file" accept="image/*" onChange={handleDetectImageFileChange} style={{ width: "100%" }} />
              {detectImagePreview && <img src={detectImagePreview} alt="Preview Detect Image" style={{ maxWidth: '100%', marginTop: '10px', borderRadius: '8px' }} />}
            </div>
          </div>
          <button onClick={handleDetectImage} disabled={detectImageLoading} style={{ padding: "10px 20px", fontSize: "16px", cursor: detectImageLoading ? "not-allowed" : "pointer", backgroundColor: detectImageLoading ? "#ccc" : "#fd7e14", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold", width: "100%" }}>
            {detectImageLoading ? "⏳ Bild wird verarbeitet..." : "Gesichter erkennen"}
          </button>
          {detectImageErrorMsg && <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>⚠️ {detectImageErrorMsg}</div>}
          {detectImageResultUrl && (
            <div style={{ marginTop: "20px" }}>
              <h3>Ergebnis-Bild</h3>
              <img src={detectImageResultUrl} alt="Result Detect Image" style={{ maxWidth: '100%', borderRadius: '8px' }} />
            </div>
          )}
        </div>

      </div>
    </div>
  );
}

export default App;