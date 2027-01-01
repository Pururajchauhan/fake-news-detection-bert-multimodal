#!/usr/bin/env python3
"""Generate docs/Fake-News-Detection-Project-Explanation.pdf with reportlab."""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Fake-News-Detection-Project-Explanation.pdf")
NAVY = colors.HexColor("#0f172a")
TEAL = colors.HexColor("#0f766e")
LIGHT = colors.HexColor("#f1f5f9")

styles = getSampleStyleSheet()
title_style = ParagraphStyle("Title2", parent=styles["Title"], textColor=NAVY, fontSize=30, leading=36)
subtitle_style = ParagraphStyle("Sub", parent=styles["Normal"], alignment=TA_CENTER, fontSize=14, leading=20, textColor=TEAL)
h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=NAVY, fontSize=18, spaceBefore=16, spaceAfter=8)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=TEAL, fontSize=14, spaceBefore=12, spaceAfter=6)
body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=11.5, leading=17, spaceAfter=7)
bullet = ParagraphStyle("Bullet", parent=body, leftIndent=16, bulletIndent=6, spaceAfter=4)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(15 * mm, 12 * mm, "Fake News Detection with BERT - Pururaj Chauhan")
    canvas.drawRightString(A4[0] - 15 * mm, 12 * mm, f"Page {doc.page}")
    canvas.restoreState()


def p(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(item, bullet, bulletText="-") for item in items]


def table(rows, widths):
    data = [[Paragraph(f"<b>{cell}</b>" if i == 0 else cell, body) for cell in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


story = []
# Title page
story += [Spacer(1, 55 * mm), p("Fake News Detection<br/>with BERT", title_style), Spacer(1, 8 * mm),
          p("A multimodal project: text, image, video, voice and news URL", subtitle_style),
          Spacer(1, 18 * mm),
          p("Project explanation and interview preparation guide", subtitle_style),
          Spacer(1, 10 * mm),
          p("<b>Pururaj Chauhan</b>", subtitle_style),
          p("B.Tech CSE (Data Science)", subtitle_style),
          p("GitHub: github.com/Pururajchauhan/fake-news-detection-bert-multimodal", subtitle_style),
          PageBreak()]

story.append(p("1. Problem Statement", h1))
story.append(p("Fake news spreads very fast on social media and messaging apps. Most of the time it does not arrive as plain text. It comes as a screenshot, a forwarded video, or a voice note. A normal person cannot easily decide whether such news is true just by reading or watching it once."))
story.append(p("My project gives a quick first check. The user gives the news in any format - text, image, video, voice, or a news link. The system extracts the text from it and uses a BERT model to estimate whether the writing looks like real news or fake news, along with a confidence percentage."))

story.append(p("2. Features", h1))
story += bullets([
    "<b>Text check</b> - paste a headline and article, get a REAL or FAKE verdict.",
    "<b>Image check</b> - upload a news screenshot; OCR reads the text and BERT classifies it.",
    "<b>Video check</b> - upload a video; speech is transcribed and on-screen text is read from frames.",
    "<b>Voice check</b> - record your voice or upload audio; speech is converted to text and classified.",
    "<b>News URL check</b> - paste an article link; the app fetches and extracts the article text automatically.",
    "<b>Confidence and probabilities</b> - verdict card, confidence meter, and REAL/FAKE probability bars.",
    "<b>Model comparison</b> - a TF-IDF + Logistic Regression baseline is shown next to BERT.",
    "<b>Hindi and Hinglish support</b> - Hindi text is detected and translated to English before classification.",
    "<b>Source credibility hint</b> - known outlets like BBC or Reuters are recognised for URL checks.",
    "<b>Downloadable report</b> - a PDF report of every check with verdict, confidence and extracted text.",
    "<b>Sample news and history</b> - built-in samples to try, and a history of checks in the session.",
])

story.append(p("3. Architecture and Flow", h1))
story.append(p("Every input format is first converted into text. After that, all inputs follow the same path: text cleaning, BERT tokenization, BERT model, softmax probabilities, and finally the verdict."))
story.append(table([
    ["Input", "Conversion to text", "Then"],
    ["Text", "Used directly after cleaning", "BERT classification"],
    ["Image", "Tesseract OCR reads letters from the image", "BERT classification"],
    ["Voice / audio", "faster-whisper transcribes speech", "BERT classification"],
    ["Video", "ffmpeg extracts audio for transcription; OpenCV samples frames for OCR", "Combined text to BERT"],
    ["News URL", "requests + BeautifulSoup extract title and article paragraphs", "BERT classification"],
], [32 * mm, 82 * mm, 55 * mm]))

story.append(p("4. What Is BERT, in Simple Words?", h1))
story.append(p("BERT is a language model created by Google. Its full name is Bidirectional Encoder Representations from Transformers. In simple words, BERT reads a full sentence and understands every word from its context - the words before and after it. Older models read text in one direction only, so they missed half the meaning."))
story.append(p("BERT was first pre-trained on a very large amount of English text, so it learned grammar, meaning and context. After that, it can be fine-tuned, which means trained a little more, for one specific task. In this project, BERT was fine-tuned on labelled real and fake news articles, so it learned the writing patterns that usually separate real reporting from fake stories. After the verdict, the app also does source verification: it searches the web for matching coverage and shows which known news sources reported the same story, with links."))
story.append(p("When you give text to the model, the tokenizer first splits it into tokens, which are small word pieces, and converts them into numbers. BERT processes these numbers and outputs two scores, one for REAL and one for FAKE. A softmax function converts the scores into probabilities that add up to 100 percent. The higher probability becomes the verdict, and that probability is shown as the confidence."))

story.append(p("5. How Each Input Type Works", h1))
story.append(p("Text input", h2))
story.append(p("The user pastes a headline and article. The app cleans the text by removing links and extra spaces, tokenizes it, runs the BERT model, applies softmax, and shows the verdict with confidence and probability bars."))
story.append(p("Image input", h2))
story.append(p("The user uploads a screenshot or photo. Tesseract OCR scans the image and extracts the written text. The extracted text is shown to the user first, so they can confirm what was read, and then it is classified by BERT. Clear images give better OCR results."))
story.append(p("Voice input", h2))
story.append(p("The user records their voice in the browser or uploads an audio file. The faster-whisper model, a lightweight version of OpenAI Whisper, transcribes the speech into text. The transcript is then classified by BERT."))
story.append(p("Video input", h2))
story.append(p("The user uploads a video. ffmpeg extracts the audio track and faster-whisper transcribes what is spoken. At the same time, OpenCV samples frames from the video and OCR reads any text shown on screen, such as news headlines or banners. Both texts are combined and sent to BERT."))
story.append(p("News URL input", h2))
story.append(p("The user pastes a news article link. The app downloads the page, removes menus, scripts and advertisements, and collects the main article paragraphs and title. A source credibility hint is shown for the domain, and the article text is classified by BERT. Some websites block automated access; in that case the app shows a clear error and the user can paste the text manually."))

story.append(p("6. Tech Stack", h1))
story.append(table([
    ["Part", "Technology", "Why I used it"],
    ["Main web app", "Streamlit", "Build a data app in pure Python; free hosting on Streamlit Cloud"],
    ["Classification model", "BERT via Hugging Face Transformers and PyTorch", "Understands sentence context; strong text classification results"],
    ["Image OCR", "Tesseract OCR", "Free and works offline"],
    ["Speech to text", "faster-whisper", "Lightweight Whisper that runs on CPU"],
    ["Video processing", "ffmpeg and OpenCV", "Audio extraction and frame sampling"],
    ["URL extraction", "requests and BeautifulSoup", "Fetch pages and extract article text"],
    ["Baseline model", "TF-IDF and Logistic Regression (scikit-learn)", "Classical model for comparison with BERT"],
    ["Translation", "deep-translator", "Hindi/Hinglish to English before classification"],
    ["Report", "reportlab", "Generate downloadable PDF reports"],
    ["Optional web version", "Next.js, tesseract.js, Hugging Face Inference API", "Deployable on Vercel"],
], [38 * mm, 62 * mm, 69 * mm]))

story.append(p("7. Folder Structure Explained", h1))
story.append(table([
    ["File or folder", "What it does"],
    ["app.py", "The Streamlit app: tabs for Text, News URL, Image, Video and Voice, verdict card, confidence meter, samples, history, report download"],
    ["src/classifier.py", "Loads BERT once and caches it, cleans text, tokenizes, runs the model, applies softmax, returns verdict and probabilities"],
    ["src/ocr.py", "Extracts text from images using Tesseract, with a helpful error if Tesseract is missing"],
    ["src/transcribe.py", "Converts speech to text using faster-whisper, loaded only when needed"],
    ["src/video.py", "Extracts audio with ffmpeg, samples frames with OpenCV, combines transcript and frame text"],
    ["src/url_extract.py", "Fetches a news URL and extracts title and article text"],
    ["src/baseline.py", "TF-IDF and Logistic Regression baseline trained on a small sample set, for comparison"],
    ["src/translate.py", "Detects Hindi/Hinglish and translates it to English before classification"],
    ["src/credibility.py", "Small list of well-known outlets used for the source credibility hint"],
    ["src/report.py", "Creates the downloadable PDF check report"],
    ["train.py", "Fine-tunes bert-base-uncased on your own CSV dataset"],
    ["data/sample_data.csv", "Tiny file showing the training data format"],
    ["requirements.txt and packages.txt", "Python libraries and system packages needed to run and deploy"],
    ["tests/", "Unit tests for cleaning, label mapping, Hindi detection, credibility and reports"],
    ["web/", "Optional Next.js version for Vercel deployment"],
    ["docs/", "This explanation PDF"],
], [52 * mm, 117 * mm]))

story.append(p("8. Model Comparison: BERT vs Baseline", h1))
story.append(p("The app also runs a classical TF-IDF + Logistic Regression model on the same text and shows both verdicts side by side. TF-IDF only counts which words appear and how often. It does not understand word order or context. BERT reads the complete sentence and understands meaning, so it is normally much stronger for this task. The baseline is trained on a small built-in sample set and is included only for comparison and learning. It is never presented as BERT."))

story.append(p("9. Hindi and Hinglish Support", h1))
story.append(p("The BERT model was trained on English news, so Hindi input needs one extra step. The app detects Devanagari script and common Hinglish words. If Hindi or Hinglish is detected, the text is translated to English using deep-translator, and both the original and translated text are shown. Translation needs internet. If translation fails, the original text is classified and the app warns that the result may be less reliable."))

story.append(p("10. Limitations", h1))
story += bullets([
    "The BERT model judges writing patterns, not facts. The app therefore adds a source-verification cross-check that searches for matching coverage on known outlets, but even together the result is a helpful signal, not a guaranteed fact-check.",
    "The default model was trained mainly on English news. Other languages, regions, very recent events and short one-line opinions may score poorly; full article text works best.",
    "OCR quality depends on image clarity. Blurry screenshots produce poor text and weaker results.",
    "Voice and video accuracy depends on audio quality and the Whisper model size.",
    "Some news websites block automated fetching, so the URL checker cannot read every link.",
    "First run downloads the BERT model (about 440 MB), so the first prediction takes time, especially on free hosting.",
])

story.append(p("11. Future Scope", h1))
story += bullets([
    "Train BERT on a bigger, more recent and India-focused dataset.",
    "Add a multilingual model so Hindi news can be classified directly without translation.",
    "Verify claims against trusted sources using search or fact-check APIs.",
    "Analyse images themselves, not only the text inside them, to catch edited photos.",
    "Add user accounts, saved history and an admin dashboard.",
    "Deploy with a custom domain and add analytics for checked news trends.",
])

story.append(p("12. Interview Questions and Simple Answers", h1))
qa = [
    ("What does your project do?",
     "It checks whether news looks real or fake. It accepts text, image, video, voice and news URL input, extracts the text from each format, and classifies it using a fine-tuned BERT model with a confidence percentage."),
    ("Why did you choose BERT?",
     "Because BERT understands context. It reads the full sentence in both directions, so it understands meaning better than word-count models like Naive Bayes or TF-IDF, which gives better accuracy for fake news detection."),
    ("What is fine-tuning?",
     "BERT is first pre-trained on huge English text. Fine-tuning means training it a little more on labelled real and fake news so it specialises in this one task."),
    ("How does the model decide REAL or FAKE?",
     "The model outputs two scores. Softmax converts them into probabilities, for example REAL 92 percent and FAKE 8 percent. The higher probability is the verdict and also the confidence."),
    ("Which dataset and label mapping are used?",
     "The default model is ahmednawaz8813/BERT_Fine_Tuned on Hugging Face, a fine-tuned bert-base-uncased. Label 0 means Fake and label 1 means Real. I tested several public models on labelled real and fake examples and chose the one that separated them correctly, including Indian news such as the ISRO Chandrayaan-3 landing."),
    ("How do image, voice and video inputs work if BERT only reads text?",
     "Each format is first converted to text. Images go through OCR, voice through speech-to-text, and video through both speech transcription and OCR on frames. After conversion, everything follows the same BERT path."),
    ("Why did you add a TF-IDF baseline?",
     "For comparison. It shows the difference between a classical word-count model and a context-aware model like BERT on the same input."),
    ("How do you handle Hindi news?",
     "The app detects Hindi or Hinglish, translates it to English, and then classifies it, because the model was trained on English news. Translation quality is a limitation I mention honestly."),
    ("Is your prediction always correct?",
     "No. The model reads writing style, not facts. A well-written false story can be marked real. That is why the app clearly says it is a prediction, not a guaranteed fact-check."),
    ("How is the app deployed?",
     "The main app is built with Streamlit and deployed on Streamlit Community Cloud. The repository contains requirements.txt for Python libraries and packages.txt for system tools like Tesseract and ffmpeg. There is also an optional Next.js version for Vercel."),
    ("What was the hardest part?",
     "Handling five input formats in one app and managing heavy models. BERT and Whisper are loaded lazily and cached, so the app stays usable even on free hosting."),
    ("How would you improve this project?",
     "Train on a larger and more recent dataset, add direct Hindi support with a multilingual model, deepen the source-verification cross-check, and analyse images for editing signs."),
]
for question, answer in qa:
    story.append(p(f"<b>Q: {question}</b>", h2))
    story.append(p(answer))

story.append(p("13. One-Minute Explanation Script", h1))
story.append(p("\"My project is a Fake News Detection system built with BERT. Fake news usually reaches us as screenshots, videos and voice notes, not only as text, so my app accepts five input types: text, image, video, voice and news URL. Each format is first converted into text - images through OCR, voice through speech-to-text, and video through both. Then a fine-tuned BERT model classifies the text as REAL or FAKE with a confidence percentage. I also added a TF-IDF baseline for comparison, Hindi support through translation, a source credibility hint, and a downloadable PDF report. The app is built with Streamlit and deployed on Streamlit Cloud.\""))

story.append(p("14. Three-Minute Explanation Script", h1))
story.append(p("\"The problem I worked on is fake news. It spreads quickly on social media, and most of the time it comes as a screenshot, a forwarded video or a voice note. A person cannot easily judge whether it is true. So I built an application that gives a quick first check for news in any format.\""))
story.append(p("\"The core model is BERT, a language model by Google that understands words from their full context. The model I use is a fine-tuned BERT where label 0 means Fake and label 1 means Real, and after the verdict the app cross-checks the claim against coverage on known news sources. When text is given, it is cleaned, split into tokens, passed through BERT, and softmax converts the output scores into REAL and FAKE probabilities. The app shows the verdict, the confidence, and the full probability breakdown.\""))
story.append(p("\"For other formats, everything is converted to text first. Images are read with Tesseract OCR. Voice recordings and audio files are transcribed with faster-whisper. For video, ffmpeg extracts the audio for transcription and OpenCV samples frames so OCR can read on-screen text. For a news URL, the app fetches the article and extracts the main text automatically. Hindi and Hinglish input is detected and translated to English before classification, because the model was trained on English news.\""))
story.append(p("\"I also added features that make the project more complete. A TF-IDF and Logistic Regression baseline runs next to BERT so users can compare a classical model with a transformer model. A source credibility hint recognises well-known outlets for URL checks. Every check can be downloaded as a PDF report, and the app keeps a session history. The project is built with Streamlit, deployed on Streamlit Community Cloud, and the code is organised into modules for classification, OCR, transcription, video, URL extraction, translation and reporting. A training script is included so the model can be fine-tuned on a new dataset.\""))
story.append(p("\"The main limitation is that the model judges writing patterns, not facts, so it is a helpful signal and not a guaranteed fact-check. In future, I want to train on a larger and more recent dataset, support Hindi directly with a multilingual model, and make the source verification deeper. Thank you.\""))

story.append(Spacer(1, 10 * mm))
story.append(p("Model credit: ahmednawaz8813/BERT_Fine_Tuned on Hugging Face, fine-tuned from bert-base-uncased. Project by Pururaj Chauhan.", body))

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                        topMargin=16 * mm, bottomMargin=16 * mm,
                        title="Fake News Detection with BERT - Project Explanation",
                        author="Pururaj Chauhan")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", OUT)
