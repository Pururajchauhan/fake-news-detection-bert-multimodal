"use client";

import { useRef, useState } from "react";

const TABS = [
  { id: "text", label: "✍️ Text" },
  { id: "image", label: "🖼️ Image" },
  { id: "video", label: "🎬 Video" },
  { id: "voice", label: "🎤 Voice" },
];

async function ocrImage(source) {
  const Tesseract = (await import("tesseract.js")).default;
  const result = await Tesseract.recognize(source, "eng");
  return (result.data.text || "").trim();
}

export default function Home() {
  const [tab, setTab] = useState("text");
  const [headline, setHeadline] = useState("");
  const [article, setArticle] = useState("");
  const [imageUrl, setImageUrl] = useState("");
  const [videoUrl, setVideoUrl] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [extracted, setExtracted] = useState("");
  const [result, setResult] = useState(null);
  const [listening, setListening] = useState(false);
  const imageFileRef = useRef(null);
  const videoFileRef = useRef(null);
  const videoRef = useRef(null);

  async function classify(text, sourceLabel) {
    setError("");
    setResult(null);
    setExtracted(text);
    if (!text || text.trim().length < 10) {
      setError("Not enough text could be extracted to classify. Please try clearer input.");
      return;
    }
    setBusy("BERT is analysing the news...");
    try {
      const response = await fetch("/api/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Classification failed.");
      setResult({ ...data, sourceLabel });
    } catch (err) {
      setError(String(err.message || err));
    } finally {
      setBusy("");
    }
  }

  async function checkImage() {
    const file = imageFileRef.current?.files?.[0];
    if (!file) return setError("Please choose an image first.");
    setBusy("Reading text from the image (OCR)...");
    setError("");
    try {
      const text = await ocrImage(file);
      await classify(text, "image OCR");
    } catch (err) {
      setError("OCR failed: " + String(err.message || err));
      setBusy("");
    }
  }

  async function checkVideo() {
    const file = videoFileRef.current?.files?.[0];
    const video = videoRef.current;
    if (!file || !video) return setError("Please choose a video first.");
    setBusy("Extracting frames and reading on-screen text...");
    setError("");
    try {
      await new Promise((resolve, reject) => {
        if (video.readyState >= 1) return resolve();
        video.onloadedmetadata = resolve;
        video.onerror = reject;
      });
      const duration = video.duration || 0;
      const frameCount = 6;
      const canvas = document.createElement("canvas");
      const texts = [];
      for (let i = 0; i < frameCount; i++) {
        const time = duration ? (duration * (i + 0.5)) / frameCount : 0;
        await new Promise((resolve) => {
          video.onseeked = resolve;
          video.currentTime = time;
        });
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 360;
        canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
        const text = await ocrImage(canvas);
        if (text && !texts.includes(text)) texts.push(text);
      }
      await classify(texts.join(" "), "video frames OCR");
    } catch (err) {
      setError("Video processing failed: " + String(err.message || err));
      setBusy("");
    }
  }

  function startVoice() {
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      setError(
        "Voice recognition is not supported in this browser. Please use Chrome, " +
          "or use the Python version of this project for audio-file transcription."
      );
      return;
    }
    const recognition = new Recognition();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      setListening(false);
      classify(transcript, "voice transcript");
    };
    recognition.onerror = (event) => {
      setListening(false);
      setError("Voice recognition error: " + event.error);
    };
    recognition.onend = () => setListening(false);
    setListening(true);
    setError("");
    recognition.start();
  }

  return (
    <main className="wrap">
      <div className="hero">
        <h1>📰 Fake News Detection with BERT</h1>
        <p>
          Check whether news looks REAL or FAKE from text, an image, a video, or your
          voice — powered by a fine-tuned BERT model.
        </p>
      </div>

      <div className="card">
        <div className="tabs">
          {TABS.map((item) => (
            <button
              key={item.id}
              className={"tab" + (tab === item.id ? " active" : "")}
              onClick={() => setTab(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>

        {tab === "text" && (
          <div>
            <input
              type="text"
              placeholder="News headline (optional)"
              value={headline}
              onChange={(e) => setHeadline(e.target.value)}
            />
            <textarea
              placeholder="Paste the news text here"
              value={article}
              onChange={(e) => setArticle(e.target.value)}
            />
            <button
              className="btn"
              disabled={!!busy}
              onClick={() => classify(`${headline}. ${article}`, "typed text")}
            >
              Check News
            </button>
          </div>
        )}

        {tab === "image" && (
          <div>
            <p className="note">
              Upload a news screenshot or photo. Text is read in your browser with OCR,
              then classified by BERT.
            </p>
            <input
              ref={imageFileRef}
              className="file"
              type="file"
              accept="image/*"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) setImageUrl(URL.createObjectURL(file));
              }}
            />
            {imageUrl && <img className="preview" src={imageUrl} alt="Uploaded news" />}
            <br />
            <button className="btn" disabled={!!busy} onClick={checkImage}>
              Extract Text and Check
            </button>
          </div>
        )}

        {tab === "video" && (
          <div>
            <p className="note">
              Upload a news video. This web version reads the on-screen text from video
              frames. Full speech transcription of video files is available in the Python
              version of this project.
            </p>
            <input
              ref={videoFileRef}
              className="file"
              type="file"
              accept="video/*"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) setVideoUrl(URL.createObjectURL(file));
              }}
            />
            {videoUrl && (
              <video ref={videoRef} className="preview" src={videoUrl} controls muted />
            )}
            <br />
            <button className="btn" disabled={!!busy} onClick={checkVideo}>
              Analyse Video
            </button>
          </div>
        )}

        {tab === "voice" && (
          <div>
            <p className="note">
              Tap the button and read the news aloud. Your browser transcribes your voice
              (best in Chrome), then BERT classifies it. Audio-file upload transcription
              is available in the Python version of this project.
            </p>
            <button className="btn" disabled={!!busy || listening} onClick={startVoice}>
              {listening ? "🎙️ Listening... speak now" : "🎤 Start Voice Recording"}
            </button>
          </div>
        )}

        {busy && <p className="note" style={{ marginTop: 16 }}>⏳ {busy}</p>}
        {error && <div className="error">{error}</div>}

        {extracted && (
          <div className="extracted">
            <strong>Extracted text:</strong>
            {"\n"}
            {extracted}
          </div>
        )}

        {result && (
          <div className={"verdict " + (result.label === "REAL" ? "real" : "fake")}>
            <h2>
              {result.label === "REAL" ? "✅" : "🚨"} {result.label} NEWS
            </h2>
            <div>Confidence: {(result.confidence * 100).toFixed(1)}%</div>
            {["REAL", "FAKE"].map((label) => (
              <div className="bar-row" key={label}>
                {label}: {((result.probabilities[label] || 0) * 100).toFixed(1)}%
                <div className="bar">
                  <div
                    style={{
                      width: `${(result.probabilities[label] || 0) * 100}%`,
                      background: label === "REAL" ? "#1a9e4b" : "#d92d20",
                    }}
                  />
                </div>
              </div>
            ))}
            <p className="note" style={{ marginTop: 14 }}>
              Model: {result.model}. This is a machine-learning prediction based on
              writing patterns, not a guaranteed fact-check. Always verify important
              news with trusted sources.
            </p>
          </div>
        )}
      </div>

      <p className="footer">
        Built by Pururaj Chauhan. BERT model credit:
        chathurab1120/bert-fake-news-detector (fine-tuned bert-base-uncased on the
        WELFake dataset; label 0 = Real, 1 = Fake).
      </p>
    </main>
  );
}
