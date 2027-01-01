# Fake News Detection with BERT (Multimodal)

Hi, I am Pururaj Chauhan, a B.Tech CSE (Data Science) student. I built this project to check whether a piece of news looks **REAL** or **FAKE** using a fine-tuned **BERT** model. Most fake news tools only take text, but in real life news reaches us as screenshots, videos, and voice notes, so this app accepts all four formats: **text, image, video, and voice**.

## Features

- **Text** — paste a headline and/or article and get a REAL/FAKE verdict.
- **Image** — upload a news screenshot or photo; text is extracted with OCR (Tesseract) and classified.
- **Video** — upload a news video; speech is transcribed (faster-whisper) and on-screen text is read from sampled frames (OpenCV + OCR), then the combined text is classified.
- **Voice** — record from your microphone in the browser or upload an audio file; speech is transcribed and classified.
- **Clear output** — verdict card with confidence percentage, REAL/FAKE probability bars, and the extracted text so you can see exactly what was analysed.
- **Train your own model** — `train.py` fine-tunes `bert-base-uncased` on your own CSV dataset.

## Architecture

```mermaid
flowchart TD
    A[Text input] --> E[Cleaned text]
    B[Image upload] -->|OCR - Tesseract| E
    C[Video upload] -->|ffmpeg audio + faster-whisper| E
    C -->|OpenCV frames + OCR| E
    D[Voice / audio] -->|faster-whisper transcription| E
    E --> F[BERT sequence classifier]
    F --> G[REAL / FAKE verdict + confidence + probabilities]
```

## Model

- Default model: [`chathurab1120/bert-fake-news-detector`](https://huggingface.co/chathurab1120/bert-fake-news-detector) — a fine-tuned `bert-base-uncased` trained on the WELFake dataset. Full credit to its author, **chathurab1120** (MIT licence).
- Verified label mapping from the model config: **0 = Real, 1 = Fake**.
- The model (about 440 MB) is downloaded automatically on first use and cached.
- Use a different model with environment variables:

```bash
BERT_MODEL_NAME=your/model-name BERT_LABEL_0=REAL BERT_LABEL_1=FAKE streamlit run app.py
```

## Deploy on Streamlit Community Cloud (shareable link)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** (Create app).
3. Select repository `Pururajchauhan/fake-news-detection-bert-multimodal`, branch `main`, and main file path `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` and the system packages from `packages.txt` (Tesseract OCR + ffmpeg) automatically.
5. First load downloads the BERT model (about 440 MB), so the first prediction can take a few minutes on the free tier. After that the model stays cached.
6. Share the live link Streamlit gives you.

Note: Streamlit Cloud free tier has limited memory. The app loads the BERT model once and caches it; the Whisper transcription model is loaded only when voice/video transcription is used.

An optional Next.js version for Vercel is in the `web/` folder (see `web/README.md`).

## Setup

Requirements: Python 3.10+, plus system tools **Tesseract OCR** and **ffmpeg** for image/video features.

```bash
git clone https://github.com/Pururajchauhan/fake-news-detection-bert-multimodal.git
cd fake-news-detection-bert-multimodal
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Install system tools if needed:

- Ubuntu/Debian: `sudo apt install tesseract-ocr ffmpeg`
- macOS: `brew install tesseract ffmpeg`
- Windows: install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and [ffmpeg](https://ffmpeg.org/download.html), then add both to PATH.

### Docker (includes Tesseract + ffmpeg)

```bash
docker build -t fake-news-detection-bert .
docker run -p 8501:8501 fake-news-detection-bert
```

Then open http://localhost:8501

## How Each Input Type Works

| Input | Pipeline |
|---|---|
| Text | Headline + article → cleaning → BERT |
| Image | Image → Tesseract OCR → extracted text → BERT |
| Video | Video → ffmpeg extracts audio → faster-whisper transcribes speech; OpenCV samples frames → OCR reads on-screen text; combined text → BERT |
| Voice | Microphone recording or audio file → faster-whisper transcription → BERT |

Speech transcription uses faster-whisper (`base` model, about 140 MB, downloaded on first use). Set `WHISPER_MODEL_SIZE=tiny|small|medium` to change speed/accuracy.

## Train Your Own BERT Model

Prepare a CSV with `text,label` columns where **0 = REAL** and **1 = FAKE** (see `data/sample_data.csv` for the format — it is only a tiny example, use a real dataset such as WELFake or ISOT for training):

```bash
python train.py --data data/your_dataset.csv --output models/my-bert-fake-news
BERT_MODEL_NAME=models/my-bert-fake-news streamlit run app.py
```

## Project Structure

```
fake-news-detection-bert-multimodal/
├── app.py                  # Streamlit UI (Text / Image / Video / Voice tabs)
├── train.py                # Fine-tune bert-base-uncased on a CSV dataset
├── requirements.txt
├── Dockerfile              # Python + Tesseract + ffmpeg
├── data/
│   └── sample_data.csv     # Tiny format example (not a training set)
├── src/
│   ├── classifier.py       # BERT classifier (lazy load, cached)
│   ├── ocr.py              # Image OCR (Tesseract, optional EasyOCR)
│   ├── transcribe.py       # Speech-to-text (faster-whisper)
│   └── video.py            # Video audio + frame extraction
└── tests/
    └── test_classifier_utils.py
```

## Tests

```bash
python -m pytest tests/ -q
```

## Limitations

- The BERT model predicts from **writing patterns**, not by checking facts against trusted sources. A well-written false story can be marked REAL and an unusual true story can be marked FAKE. Treat the verdict as a signal, not guaranteed truth, and verify important news with reliable sources.
- The default model was trained mainly on English news (WELFake); other languages and very recent events may score poorly.
- OCR quality depends on image clarity; blurry screenshots extract poor text.
- Video/voice accuracy depends on audio quality and the Whisper model size.
- First run downloads models (BERT about 440 MB, Whisper base about 140 MB), so it needs internet and some patience.

## Licence

MIT — see [LICENSE](LICENSE). The default BERT model is credited above and remains under its author's licence.
