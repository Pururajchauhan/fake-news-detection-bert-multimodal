# Fake News Detection with BERT — Web App (Vercel)

The deployable web version of the Fake News Detection project. The Python/Streamlit
version in the repository root runs BERT and Whisper locally; this Next.js app is
built for Vercel serverless hosting:

- **Text** — classified through a Next.js API route calling the Hugging Face
  Inference API for `chathurab1120/bert-fake-news-detector`
  (verified label mapping: 0 = Real, 1 = Fake; credit to the model author).
- **Image** — OCR in the browser with tesseract.js, then classification.
- **Video** — frames are extracted in the browser with canvas and OCR'd with
  tesseract.js. Full speech transcription of video files runs in the Python version.
- **Voice** — microphone recording with the Web Speech API (best in Chrome).
  Audio-file transcription runs in the Python version.

## Deploy on Vercel (one import)

1. Go to [vercel.com](https://vercel.com) and sign in (free Hobby plan is fine).
2. Click **Add New → Project** and import the GitHub repository
   `Pururajchauhan/fake-news-detection-bert-multimodal`.
3. Set **Root Directory** to `web`.
4. Optional but recommended: add an environment variable `HF_TOKEN` with a free
   Hugging Face access token (huggingface.co → Settings → Access Tokens). Without
   it the app still works, but Hugging Face rate limits are stricter. The token is
   only used server-side and is never exposed to the browser.
5. Click **Deploy**. Vercel gives you a live link to share.

## Run Locally

```bash
cd web
npm install
npm run dev
```

Open http://localhost:3000
