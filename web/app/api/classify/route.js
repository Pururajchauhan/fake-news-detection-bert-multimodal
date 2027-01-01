import { NextResponse } from "next/server";

// Same BERT model as the Python app.
// Verified label mapping from the model config (id2label): 0 = Real, 1 = Fake.
// Model credit: https://huggingface.co/chathurab1120/bert-fake-news-detector
const MODEL = process.env.BERT_MODEL_NAME || "chathurab1120/bert-fake-news-detector";
const HF_URLS = [
  `https://router.huggingface.co/hf-inference/models/${MODEL}`,
  `https://api-inference.huggingface.co/models/${MODEL}`,
];

function normaliseLabel(label) {
  const value = String(label || "").toLowerCase();
  if (value.includes("fake") || value === "label_1" || value === "1") return "FAKE";
  if (value.includes("real") || value === "label_0" || value === "0") return "REAL";
  return null;
}

export async function POST(request) {
  let text = "";
  try {
    const body = await request.json();
    text = String(body.text || "").trim();
  } catch {
    return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
  }
  if (text.length < 10) {
    return NextResponse.json(
      { error: "Text is too short to classify. Please provide a headline or article." },
      { status: 400 }
    );
  }

  const headers = { "Content-Type": "application/json" };
  if (process.env.HF_TOKEN) {
    headers.Authorization = `Bearer ${process.env.HF_TOKEN}`;
  }

  let lastError = "Hugging Face Inference API could not be reached.";
  for (const url of HF_URLS) {
    try {
      const response = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify({
          inputs: text.slice(0, 4000),
          options: { wait_for_model: true },
        }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        lastError =
          (data && (data.error || data.message)) ||
          `Hugging Face API returned status ${response.status}.`;
        if (response.status === 503) {
          lastError =
            "The BERT model is still loading on Hugging Face. Please wait about 30 seconds and try again.";
        }
        continue;
      }
      const rows = Array.isArray(data) ? (Array.isArray(data[0]) ? data[0] : data) : [];
      const probabilities = { REAL: 0, FAKE: 0 };
      for (const row of rows) {
        const label = normaliseLabel(row.label);
        if (label) probabilities[label] = Number(row.score) || 0;
      }
      if (probabilities.REAL === 0 && probabilities.FAKE === 0) {
        lastError = "Unexpected response from the BERT model.";
        continue;
      }
      const label = probabilities.FAKE > probabilities.REAL ? "FAKE" : "REAL";
      return NextResponse.json({
        label,
        confidence: probabilities[label],
        probabilities,
        model: MODEL,
      });
    } catch (error) {
      lastError = String(error.message || error);
    }
  }
  return NextResponse.json({ error: lastError }, { status: 502 });
}
