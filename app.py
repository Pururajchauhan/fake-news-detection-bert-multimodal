"""Fake News Detection with BERT - multimodal Streamlit app.

Inputs: text, image (OCR), video (speech + on-screen text), voice (speech).
Run: streamlit run app.py
"""

import streamlit as st
from PIL import Image

from src.classifier import BertFakeNewsClassifier


@st.cache_resource(show_spinner="Loading BERT model (first load downloads it, please wait)...")
def load_classifier():
    classifier = BertFakeNewsClassifier()
    classifier._load()
    return classifier


def classify_text(text):
    return load_classifier().predict(text)
from src.ocr import OCRUnavailableError, extract_text_from_image
from src.transcribe import TranscriptionUnavailableError, transcribe_audio_bytes
from src.video import VideoProcessingError, extract_text_from_video, save_uploaded_video

st.set_page_config(page_title="Fake News Detection with BERT", page_icon="📰", layout="centered")

st.markdown(
    """
    <style>
    .verdict-real {background:#e6f7ec;border:2px solid #1a9e4b;border-radius:14px;
                   padding:22px;text-align:center;}
    .verdict-fake {background:#fdecec;border:2px solid #d92d20;border-radius:14px;
                   padding:22px;text-align:center;}
    .verdict-title {font-size:34px;font-weight:800;margin:0;}
    .verdict-sub {font-size:17px;margin-top:6px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📰 Fake News Detection with BERT")
st.caption(
    "Check whether news looks REAL or FAKE from text, an image, a video, or voice. "
    "Powered by a fine-tuned BERT model."
)


def show_verdict(text: str, source_label: str):
    if not text or len(text.strip()) < 10:
        st.warning("Not enough text could be extracted to classify. Please try clearer input.")
        return
    with st.expander(f"Extracted text ({source_label})", expanded=True):
        st.write(text)
    try:
        with st.spinner("BERT is analysing the news... (first run downloads the model)"):
            result = classify_text(text)
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
        return

    css_class = "verdict-real" if result.label == "REAL" else "verdict-fake"
    icon = "✅" if result.label == "REAL" else "🚨"
    st.markdown(
        f'<div class="{css_class}"><p class="verdict-title">{icon} {result.label} NEWS</p>'
        f'<p class="verdict-sub">Confidence: {result.confidence * 100:.1f}%</p></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.write("**Probability breakdown**")
    for label in ("REAL", "FAKE"):
        prob = result.probabilities.get(label, 0.0)
        st.write(f"{label}: {prob * 100:.1f}%")
        st.progress(prob)
    st.caption(
        f"Model: {result.model_name}. This is a machine-learning prediction based on "
        "writing patterns, not a guaranteed fact-check. Always verify important news "
        "with trusted sources."
    )


tab_text, tab_image, tab_video, tab_voice = st.tabs(
    ["✍️ Text", "🖼️ Image", "🎬 Video", "🎤 Voice"]
)

with tab_text:
    headline = st.text_input("News headline (optional)")
    article = st.text_area("Paste the news text here", height=180)
    if st.button("Check News", key="check_text", type="primary"):
        show_verdict(f"{headline}. {article}".strip(". "), "typed text")

with tab_image:
    uploaded_image = st.file_uploader(
        "Upload a news screenshot or photo", type=["png", "jpg", "jpeg", "webp"]
    )
    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        if st.button("Extract Text and Check", key="check_image", type="primary"):
            try:
                with st.spinner("Reading text from the image (OCR)..."):
                    extracted = extract_text_from_image(image)
                show_verdict(extracted, "image OCR")
            except OCRUnavailableError as exc:
                st.error(str(exc))

with tab_video:
    uploaded_video = st.file_uploader(
        "Upload a news video", type=["mp4", "mov", "mkv", "webm", "avi"]
    )
    if uploaded_video is not None:
        st.video(uploaded_video)
        if st.button("Analyse Video", key="check_video", type="primary"):
            suffix = "." + uploaded_video.name.rsplit(".", 1)[-1].lower()
            video_path = save_uploaded_video(uploaded_video.getvalue(), suffix)
            try:
                with st.spinner("Transcribing speech and reading on-screen text..."):
                    parts = extract_text_from_video(video_path)
                if parts["transcript"]:
                    st.write("**Speech transcript found.**")
                if parts["frame_text"]:
                    st.write("**On-screen text found.**")
                show_verdict(parts["combined"], "video speech + frames")
            except (VideoProcessingError, TranscriptionUnavailableError) as exc:
                st.error(str(exc))

with tab_voice:
    st.write("Record your voice or upload an audio file of the news being read aloud.")
    recorded = None
    if hasattr(st, "audio_input"):
        recorded = st.audio_input("Record voice")
    uploaded_audio = st.file_uploader(
        "Or upload audio", type=["wav", "mp3", "m4a", "ogg", "flac"]
    )
    audio_source = recorded or uploaded_audio
    if audio_source is not None:
        st.audio(audio_source)
        if st.button("Transcribe and Check", key="check_voice", type="primary"):
            name = getattr(audio_source, "name", "recording.wav")
            suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ".wav"
            try:
                with st.spinner("Transcribing speech... (first run downloads the model)"):
                    transcript = transcribe_audio_bytes(audio_source.getvalue(), suffix)
                show_verdict(transcript, "voice transcript")
            except TranscriptionUnavailableError as exc:
                st.error(str(exc))

st.divider()
st.caption(
    "Built by Pururaj Chauhan. BERT model credit: chathurab1120/bert-fake-news-detector "
    "(fine-tuned bert-base-uncased on the WELFake dataset; label 0 = Real, 1 = Fake)."
)
