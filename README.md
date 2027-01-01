# Fake News Detection with BERT (Multimodal)

Hi, I am Pururaj Chauhan, a B.Tech CSE (Data Science) student. I built this project to check whether a piece of news looks **REAL** or **FAKE** using a fine-tuned **BERT** model. Most fake news tools only take text, but in real life news reaches us as screenshots, videos, and voice notes, so this app accepts all four formats: **text, image, video, and voice**.

## Features

- **Text** — paste a headline and/or article and get a REAL/FAKE verdict.
- **Image** — upload a news screenshot or photo; text is extracted with OCR (Tesseract) and classified.
- **Video** — upload a news video; speech is transcribed (faster-whisper) and on-screen text is read from sampled frames (OpenCV + OCR), then the combined text is classified.
- **Voice** — record from your microphone in the browser or upload an audio file; speech is transcribed and classified.
- **Clear output** — verdict card with confidence percentage, REAL/FAKE probability bars, and the extracted text so you can see exactly what was analysed.
- **Source verification** — after every check, the app searches the web for matching coverage and lists the sources it found (with links), so you can see whether known news outlets reported the same story. It is a cross-check hint, not proof.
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

- Default model: [`ahmednawaz8813/BERT_Fine_Tuned`](https://huggingface.co/ahmednawaz8813/BERT_Fine_Tuned) — a fine-tuned `bert-base-uncased` trained on a balanced real/fake news dataset. Full credit to its author, **ahmednawaz8813**.
- Label mapping: **0 = Fake, 1 = Real** (from the model card, confirmed by testing the model on labelled real and fake examples).
- An earlier default model trained on the WELFake dataset was replaced after testing showed it marked genuine Indian news (for example the ISRO Chandrayaan-3 landing) as FAKE with 99% confidence — a shortcut-learning problem in that training data.
- The model (about 440 MB) is downloaded automatically on first use and cached.
- Use a different model with environment variables:

```bash
BERT_MODEL_NAME=your/model-name BERT_LABEL_0=FAKE BERT_LABEL_1=REAL streamlit run app.py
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
- The default model was trained mainly on English news; other languages and very recent events may score poorly. Short one-line opinions are not news and can score either way — full article text gives the most reliable result.
- OCR quality depends on image clarity; blurry screenshots extract poor text.
- Video/voice accuracy depends on audio quality and the Whisper model size.
- First run downloads models (BERT about 440 MB, Whisper base about 140 MB), so it needs internet and some patience.

## Licence

MIT — see [LICENSE](LICENSE). The default BERT model is credited above and remains under its author's licence.

## The Problem

Fake news spreads fast on social media and messaging apps. It usually does not arrive as plain text — it comes as a screenshot, a forwarded video, or a voice note. A person cannot easily tell whether it is true just by reading it once. This project gives a quick first check: it takes the news in whatever format it arrived, extracts the text, and uses a BERT model to estimate whether the writing looks like real news or fake news.

## What Is BERT, in Simple Words?

BERT is a language model made by Google. It reads a full sentence and understands words from their context — the words before and after them — instead of reading only left to right. During pre-training it learned English from a very large amount of text. After that, it can be fine-tuned (trained a little more) on a specific task. In this project BERT was fine-tuned on labelled real and fake news articles, so it learned the writing patterns that usually separate the two.

## How Each Input Works, Step by Step

**Text**
1. You paste a headline and article.
2. The text is cleaned (extra spaces and links removed).
3. The BERT tokenizer splits the text into tokens (small word pieces) and converts them to numbers.
4. The BERT model reads the tokens and outputs two scores, one for REAL and one for FAKE.
5. Softmax converts the scores into probabilities that add up to 100%.
6. The app shows the higher-probability label as the verdict, with a confidence meter.

**Image**
1. You upload a screenshot or photo of news.
2. Tesseract OCR reads the letters in the image and converts them to text.
3. That extracted text goes through the same BERT steps as above.

**Voice**
1. You record your voice in the browser or upload an audio file.
2. The faster-whisper speech-to-text model transcribes the speech into text.
3. The transcript goes through the same BERT steps.

**Video**
1. You upload a video file.
2. ffmpeg extracts the audio track, and faster-whisper transcribes what is spoken.
3. OpenCV samples frames from the video, and OCR reads any text shown on screen.
4. Speech text and on-screen text are combined and sent to BERT.

## Tech Stack

| Part | Technology | Why |
|---|---|---|
| Web app (main) | Streamlit | Fast to build a data app in pure Python, free hosting on Streamlit Cloud |
| Classification model | BERT (bert-base-uncased, fine-tuned) via Hugging Face Transformers + PyTorch | Understands sentence context, strong results on text classification |
| Image text extraction | Tesseract OCR (pytesseract) | Free, works offline |
| Speech to text | faster-whisper | Lightweight Whisper, runs on CPU |
| Video processing | ffmpeg + OpenCV | Audio extraction and frame sampling |
| Training | Hugging Face Trainer + scikit-learn | Standard fine-tuning loop with accuracy/F1 metrics |
| Web version (optional) | Next.js + tesseract.js + Hugging Face Inference API | Deployable on Vercel serverless |

## What Each File Does

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app: four tabs (Text, Image, Video, Voice), verdict card, confidence meter, probability bars, extracted-text preview, sample news, and session history |
| `src/classifier.py` | Loads the BERT model once (cached), cleans text, tokenizes, runs the model, applies softmax, returns label + probabilities |
| `src/ocr.py` | Extracts text from images using Tesseract, with a clear error message if Tesseract is not installed |
| `src/transcribe.py` | Converts speech to text using faster-whisper, loaded only when needed |
| `src/video.py` | Extracts audio with ffmpeg, samples frames with OpenCV, combines transcript + frame text |
| `src/verify.py` | Source verification: searches the web for matching coverage and lists sources with links and a credibility hint |
| `train.py` | Fine-tunes bert-base-uncased on your own CSV dataset so you can train your own model |
| `data/sample_data.csv` | A tiny file showing the dataset format for training (not a real training set) |
| `requirements.txt` | Python libraries needed by the app |
| `packages.txt` | System packages Streamlit Cloud must install (tesseract-ocr, ffmpeg) |
| `.streamlit/config.toml` | App theme colours and upload size limit |
| `Dockerfile` | Runs the app in Docker with Tesseract and ffmpeg included |
| `tests/` | Unit tests for text cleaning and label mapping that run without downloading BERT |
| `web/` | Optional Next.js version for Vercel deployment |

## Understanding the Project / Viva Points

**Q: What does your project do?**
It checks whether news looks real or fake. It accepts text, image, video, and voice input, extracts the text from each, and classifies it with a fine-tuned BERT model.

**Q: Why BERT and not simple models like Naive Bayes?**
BERT understands context. The same word can mean different things in different sentences, and BERT reads the whole sentence together, so it usually gives better accuracy than word-count models.

**Q: How does the model decide REAL or FAKE?**
The model outputs two scores. Softmax converts them into probabilities, for example REAL 92% and FAKE 8%. The app shows the higher one as the verdict and that probability as the confidence.

**Q: How do image, voice, and video inputs work if BERT only reads text?**
Each format is first converted to text: images through OCR, voice through speech-to-text, and video through both speech transcription and OCR on frames. After that, everything follows the same text classification path.

**Q: Which dataset and label mapping are used?**
The default model is ahmednawaz8813/BERT_Fine_Tuned, a fine-tuned bert-base-uncased. Label 0 means Fake and label 1 means Real.

**Q: Is the prediction always correct?**
The BERT model itself judges writing patterns, not facts. That is why the app also has a source-verification section: it searches the web for matching coverage on known news outlets and shows the links, so you can cross-check the claim yourself. Neither part alone is a guaranteed fact-check.

**Q: How can you improve this project further?**
Train on a bigger and more recent dataset, add source-credibility checking, support Hindi news, and combine the text score with image analysis.

**Q: What was the hardest part?**
Handling four input formats in one app and making heavy models (BERT and Whisper) load lazily and stay cached so the app remains usable on free hosting.

## Extra Features

- **News URL checker** — paste a news article link; the app fetches the page, extracts the title and main article text (requests + BeautifulSoup), shows a preview, and classifies it. If a site blocks automated access, the app shows a clear error and you can paste the text manually.
- **Downloadable report** — after every check you can download a PDF report (reportlab; plain text if reportlab is missing) with input type, extracted text, verdict, confidence, probabilities, date/time, model name, and disclaimer.
- **Model comparison** — every result also shows a TF-IDF + Logistic Regression baseline verdict next to BERT. The baseline only counts words and is trained on a small built-in sample set, so it is weaker. BERT reads the full sentence with context, which is why its verdict is the main result. The baseline is never presented as BERT.
- **Hindi / Hinglish support** — if the input is Hindi (Devanagari) or Hinglish (Hindi written in English letters), the app detects it and translates it to English with deep-translator before sending it to BERT, showing both the original and translated text. Translation needs internet; if it fails, the original text is classified and the app warns that the result may be less reliable, because BERT was trained on English news.
- **Source credibility hint** — for URL checks, the app compares the domain with a small built-in list of well-known outlets (BBC, Reuters, The Hindu, PIB, and similar) and shows a hint. It is only a hint, not a verdict: a known outlet can still be wrong and an unknown source can still be right.
- **Sample news, processing steps, and history** — try built-in sample news, watch the checking steps, and see your session history of checks with verdicts.

### Extra viva points

**Q: Why did you add a TF-IDF baseline?**
To compare a classical word-count model with BERT on the same input. It shows clearly why context-aware models like BERT are stronger for this task.

**Q: How does the URL checker work?**
It downloads the article page, removes menus and scripts, collects the main paragraphs, and sends that text to BERT. Some sites block bots, so error handling and a manual paste option are included.

**Q: How do you handle Hindi news?**
The app detects Devanagari or Hinglish, translates it to English, and then classifies it, because the BERT model was trained on English news. Translation quality is a limitation.

**Q: What is the credibility hint?**
A small list of well-known outlets used only as a hint about the source. The final verdict always comes from the BERT model, not from the source list.
