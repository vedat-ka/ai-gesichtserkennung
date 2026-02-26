import React, { useState } from 'react';

function App() {
  // Global Settings
  const [selectedModel, setSelectedModel] = useState("buffalo_l");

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
  const [videoFile, setVideoFile] = useState(null);
  const [videoResultUrl, setVideoResultUrl] = useState(null);
  const [videoLoading, setVideoLoading] = useState(false);
  const [videoErrorMsg, setVideoErrorMsg] = useState("");

  // States for Live Camera
  const [liveTargetImage, setLiveTargetImage] = useState(null);
  const [cameraUrl, setCameraUrl] = useState("0"); // Default: Webcam 0
  const [isStreaming, setIsStreaming] = useState(false);
  const [liveErrorMsg, setLiveErrorMsg] = useState("");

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
      const response = await fetch("http://localhost:8000/match_faces", { method: "POST", body: formData });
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
      const response = await fetch("http://localhost:8000/find_face_in_group", { method: "POST", body: formData });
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
    const formData = new FormData();
    formData.append("target_image", videoTargetImage);
    formData.append("video_file", videoFile);
    formData.append("model_name", selectedModel);
    try {
      const response = await fetch("http://localhost:8000/find_face_in_video", { method: "POST", body: formData });
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: "Unbekannter Serverfehler" }));
        throw new Error(errorData.detail || "Fehler bei der Videoverarbeitung");
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      setVideoResultUrl(url);
    } catch (error) {
      setVideoErrorMsg(error.message);
    } finally {
      setVideoLoading(false);
    }
  };

  const startLiveStream = async () => {
    if (!liveTargetImage) {
      setLiveErrorMsg("Bitte lade zuerst ein Zielbild hoch!");
      return;
    }
    setLiveErrorMsg("");
    
    const formData = new FormData();
    formData.append("target_image", liveTargetImage);
    formData.append("model_name", selectedModel);
    
    try {
      const response = await fetch("http://localhost:8000/set_live_target", { method: "POST", body: formData });
      const data = await response.json();
      if (data.status === "error") {
        setLiveErrorMsg(data.message);
        return;
      }
      setIsStreaming(true);
    } catch (error) {
      setLiveErrorMsg("Fehler beim Setzen des Zielbildes.");
    }
  };

  const stopLiveStream = () => {
    setIsStreaming(false);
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
      
      <div style={{ marginBottom: "30px", padding: "15px", backgroundColor: "#f0f0f0", borderRadius: "8px", maxWidth: "600px", margin: "0 auto 30px auto" }}>
        <label style={{ fontWeight: "bold", marginRight: "10px" }}>Wähle das KI-Modell:</label>
        <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)} style={{ padding: "8px", borderRadius: "4px", border: "1px solid #ccc" }}>
          <option value="buffalo_l">Buffalo Large (Genau, Langsamer)</option>
          <option value="buffalo_s">Buffalo Small (Schnell, Ungenauer)</option>
        </select>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "30px" }}>
      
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

        <div style={{ border: "1px solid #eee", padding: "20px", borderRadius: "8px", backgroundColor: "#fff", boxShadow: "0 2px 4px rgba(0,0,0,0.1)" }}>
          <h2>3. Person im Video finden</h2>
          <div style={{ display: "flex", justifyContent: "center", gap: "10px", margin: "20px 0" }}>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Person A (Ziel)</h3>
              <input type="file" accept="image/*" onChange={(e) => setVideoTargetImage(e.target.files[0])} style={{ width: "100%" }} />
            </div>
            <div style={{ border: "2px dashed #ccc", padding: "10px", borderRadius: "8px", width: "48%" }}>
              <h3>Video</h3>
              <input type="file" accept="video/*" onChange={(e) => setVideoFile(e.target.files[0])} style={{ width: "100%" }} />
            </div>
          </div>
          <button onClick={handleVideoFind} disabled={videoLoading} style={{ padding: "10px 20px", fontSize: "16px", cursor: "pointer", backgroundColor: videoLoading ? "#ccc" : "#28a745", color: "white", border: "none", borderRadius: "8px", fontWeight: "bold", width: "100%" }}>
            {videoLoading ? "Video wird verarbeitet..." : "Im Video suchen"}
          </button>
          {videoErrorMsg && <div style={{ marginTop: "20px", color: "red", fontWeight: "bold" }}>⚠️ {videoErrorMsg}</div>}
          {videoResultUrl && (
            <div style={{ marginTop: "20px" }}>
              <h3>Ergebnis-Video</h3>
              <video src={videoResultUrl} controls autoPlay style={{ maxWidth: '100%', borderRadius: '8px' }} />
            </div>
          )}
        </div>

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
              <h3>Live Feed</h3>
              <img 
                src={`http://localhost:8000/video_feed?url=${encodeURIComponent(cameraUrl)}&model_name=${selectedModel}`} 
                alt="Live Stream" 
                style={{ maxWidth: '100%', borderRadius: '8px', border: "2px solid #d63384" }} 
              />
            </div>
          )}
        </div>

      </div>
    </div>
  );
}

export default App;