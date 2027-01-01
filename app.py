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
from src.baseline import baseline_predict
from src.credibility import credibility_hint
from src.report import make_report
from src.translate import translate_to_english
from src.url_extract import URLFetchError, extract_article
from src.verify import verify_sources

st.set_page_config(page_title="Fake News Detection with BERT", layout="centered")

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

st.title("Fake News Detection with BERT")
st.caption(
    "Paste news text, or upload an image, video, or voice recording. "
    "A fine-tuned BERT model will tell you whether it looks REAL or FAKE."
)


SAMPLES = {
    "Sample 1: Regular news report": (
        "The city council approved the new annual budget on Tuesday after a long "
        "public meeting. Officials said the budget focuses on road repairs, water "
        "supply, and school maintenance, and the detailed report has been published "
        "on the council website for residents to read."
    ),
    "Sample 2: Sensational claim": (
        "SHOCKING secret that doctors do not want you to know! This one miracle "
        "drink cures every disease overnight and makes you rich in seven days. "
        "Share this message with everyone before it gets deleted forever!!!"
    ),
}

if "history" not in st.session_state:
    st.session_state.history = []


def show_verdict(text: str, source_label: str, domain: str = ""):
    if not text or len(text.strip()) < 10:
        st.warning("Not enough text could be extracted to classify. Please try clearer input.")
        return
    with st.expander(f"Extracted text ({source_label})", expanded=True):
        st.write(text)
    text_to_classify, was_translated, translate_note = translate_to_english(text)
    if translate_note:
        st.info(translate_note)
    if was_translated:
        with st.expander("Translated text sent to BERT", expanded=False):
            st.write(text_to_classify)
    try:
        with st.status("Checking this news...", expanded=True) as status:
            st.write("Step 1: Text received from", source_label)
            st.write("Step 2: Cleaning the text and splitting it into BERT tokens")
            st.write("Step 3: Running the BERT model (first run downloads the model)")
            result = classify_text(text_to_classify)
            st.write("Step 4: Converting model scores to probabilities with softmax")
            status.update(label="Check complete", state="complete", expanded=False)
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
        return

    css_class = "verdict-real" if result.label == "REAL" else "verdict-fake"
    icon = ""
    st.markdown(
        f'<div class="{css_class}"><p class="verdict-title">{result.label} NEWS</p>'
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
    hint = credibility_hint(domain=domain, text=text)
    if hint:
        st.info(hint)

    st.write("**Source verification**")
    st.caption(
        "Cross-checking this claim against coverage on the web. This is a "
        "hint to help you verify, not proof by itself."
    )
    try:
        with st.spinner("Searching for matching coverage..."):
            verification = verify_sources(text_to_classify)
    except Exception:
        verification = None
    if verification and verification["matches"]:
        if verification["known_count"]:
            st.success(verification["summary"])
        else:
            st.warning(verification["summary"])
        for match in verification["matches"]:
            source_name = match.known_source or match.domain
            st.markdown(f"- [{match.title}]({match.url}) — {source_name}")
            if match.snippet:
                st.caption(match.snippet[:220])
    elif verification:
        if verification.get("status") == "search_failed":
            st.info(verification["summary"])
        else:
            st.warning(verification["summary"])
    else:
        st.caption("Source verification could not run right now.")

    st.write("**Model comparison**")
    col_bert, col_base = st.columns(2)
    with col_bert:
        st.metric("BERT (main model)", f"{result.label} - {result.confidence * 100:.1f}%")
    try:
        baseline = baseline_predict(text_to_classify)
        with col_base:
            st.metric(
                "TF-IDF + Logistic Regression (baseline)",
                f"{baseline['label']} - {baseline['confidence'] * 100:.1f}%",
            )
    except Exception:
        baseline = None
    st.caption(
        "The baseline only counts words (TF-IDF) and was trained on a small sample "
        "set for comparison. BERT reads the full sentence with context, so its "
        "verdict is the main result."
    )

    report_bytes, report_name, report_mime = make_report(
        {
            "input_type": source_label,
            "text": text,
            "label": result.label,
            "confidence": result.confidence,
            "probabilities": result.probabilities,
            "model": result.model_name,
        }
    )
    st.download_button(
        "Download check report",
        data=report_bytes,
        file_name=report_name,
        mime=report_mime,
    )

    st.session_state.history.insert(
        0,
        {
            "source": source_label,
            "label": result.label,
            "confidence": f"{result.confidence * 100:.1f}%",
            "text": text[:120] + ("..." if len(text) > 120 else ""),
        },
    )


tab_text, tab_url, tab_image, tab_video, tab_voice = st.tabs(
    ["Text", "News URL", "Image", "Video", "Voice"]
)

with tab_text:
    sample_name = st.selectbox(
        "Try a sample first (optional)", ["Write my own"] + list(SAMPLES.keys())
    )
    headline = st.text_input("News headline (optional)")
    article = st.text_area(
        "Paste the news text here",
        height=180,
        value=SAMPLES.get(sample_name, ""),
    )
    if st.button("Check News", key="check_text", type="primary"):
        show_verdict(f"{headline}. {article}".strip(". "), "typed text")

with tab_url:
    news_url = st.text_input("Paste a news article link")
    if st.button("Fetch Article and Check", key="check_url", type="primary"):
        try:
            with st.spinner("Fetching the article..."):
                article_data = extract_article(news_url)
            if article_data["title"]:
                st.write("**Article title:**", article_data["title"])
            show_verdict(
                article_data["text"],
                "news URL",
                domain=article_data["domain"],
            )
        except URLFetchError as exc:
            st.error(str(exc))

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

if st.session_state.history:
    st.divider()
    st.subheader("History of checks in this session")
    st.table(st.session_state.history)

st.divider()
st.caption(
    "Built by Pururaj Chauhan. BERT model credit: ahmednawaz8813/BERT_Fine_Tuned "
    "(fine-tuned bert-base-uncased; label 0 = Fake, 1 = Real)."
)
