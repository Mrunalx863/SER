# app.py
# Speech Emotion Recognition — Streamlit App
# Run: streamlit run app.py

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import io
from keras.models import load_model

from utils.preprocess import preprocess_ser
from utils.explain import explain_ser, SER_CLASSES

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global CSS ────────────────────────────────────────────────────────────────
with open("style.css", "r", encoding="utf-8") as f:
    css = f.read()
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_ser_model():
    return load_model("models/ser_model.keras")

model = load_ser_model()

# ── Emotion → CSS badge class mapping ────────────────────────────────────────
BADGE_CLASS = {
    'Angry':    'badge-angry',
    'Disgust':  'badge-disgust',
    'Fear':     'badge-fear',
    'Happy':    'badge-happy',
    'Neutral':  'badge-neutral',
    'Sad':      'badge-sad',
    'Surprise': 'badge-surprise',
}

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div class="title-block">
        <div class="label">Speech Emotion Recognition</div>
        <h1>SER Diagnostic Console</h1>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Chart style helper ────────────────────────────────────────────────────────
def apply_chart_style(fig, ax):
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#080c10")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#1e2d3d")
    ax.spines["bottom"].set_color("#1e2d3d")
    ax.tick_params(colors="#5a7a96", labelsize=8)
    ax.xaxis.label.set_color("#5a7a96")
    ax.yaxis.label.set_color("#5a7a96")
    ax.grid(True, color="#111920", linewidth=0.8, linestyle="--")
    return fig, ax

# ── File Upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload Audio File (.wav or .mp3)",
    type=["wav", "mp3"]
)

# ── Main Inference Logic ──────────────────────────────────────────────────────
if uploaded_file is not None:

    # Load audio
    audio_bytes = uploaded_file.read()
    audio_data, sample_rate = librosa.load(io.BytesIO(audio_bytes), sr=None)

    # ── Audio Player ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Uploaded Audio</div>', unsafe_allow_html=True)
    st.audio(audio_bytes, format="audio/wav")

    # ── Waveform Plot ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Audio Waveform</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(14, 3.5))
    apply_chart_style(fig, ax)
    time_axis = np.linspace(0, len(audio_data) / sample_rate, len(audio_data))
    ax.plot(time_axis, audio_data, color="#3d8ef0", linewidth=1.0)
    ax.fill_between(time_axis, audio_data, alpha=0.07, color="#3d8ef0")
    ax.set_xlabel("Time (s)", fontsize=8, fontfamily="monospace")
    ax.set_ylabel("Amplitude", fontsize=8, fontfamily="monospace")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── MFCC Heatmap ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">MFCC Feature Map</div>', unsafe_allow_html=True)
    mfcc_full = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=40)
    fig2, ax2 = plt.subplots(figsize=(14, 3.5))
    apply_chart_style(fig2, ax2)
    img = librosa.display.specshow(
        mfcc_full, x_axis='time', ax=ax2, sr=sample_rate, cmap='cool'
    )
    fig2.colorbar(img, ax=ax2, format="%+2.0f")
    ax2.set_title("MFCC Coefficients over Time", color="#dce8f5", fontsize=9, pad=6)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # ── Inference ─────────────────────────────────────────────────────────────
    X = preprocess_ser(audio_data, sample_rate)           # (1, 40, 1)
    pred_probs  = model.predict(X, verbose=0)[0]           # (7,)
    pred_class  = int(np.argmax(pred_probs))
    confidence  = float(np.max(pred_probs))
    pred_label  = SER_CLASSES[pred_class]
    badge_cls   = BADGE_CLASS[pred_label]

    # ── Result Cards ──────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="result-grid">
        <div class="result-card card-predicted">
            <div class="card-label">Predicted Emotion</div>
            <div class="card-value">{pred_label}</div>
            <span class="emotion-badge {badge_cls}">{pred_label}</span>
        </div>
        <div class="result-card card-confidence">
            <div class="card-label">Confidence Score</div>
            <div class="card-value">{confidence:.4f}</div>
        </div>
        <div class="result-card card-actual">
            <div class="card-label">Sample Rate</div>
            <div class="card-value">{sample_rate:,} Hz</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Probability Distribution ───────────────────────────────────────────────
    st.markdown('<div class="section-label">Emotion Probability Distribution</div>',
                unsafe_allow_html=True)
    fig3, ax3 = plt.subplots(figsize=(14, 3.5))
    apply_chart_style(fig3, ax3)
    emotion_names = [SER_CLASSES[i] for i in range(7)]
    bar_colors = [
        '#1fcf7a' if i == pred_class else '#3d8ef0'
        for i in range(7)
    ]
    bars = ax3.bar(emotion_names, pred_probs, color=bar_colors, width=0.6, alpha=0.85)
    for bar, prob in zip(bars, pred_probs):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{prob:.3f}",
            ha='center', va='bottom',
            color='#5a7a96', fontsize=7.5, fontfamily='monospace'
        )
    ax3.set_ylabel("Probability", fontsize=8, fontfamily="monospace")
    ax3.set_ylim(0, 1.1)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

# ── No Upload State ───────────────────────────────────────────────────────────
else:
    st.markdown("""
    <div class="info-panel" style="margin-top:2rem; padding: 2rem;">
        Awaiting input &mdash; Upload a <strong>.wav or .mp3 audio file</strong> to begin emotion inference.<br>
        The model will extract <strong>40 MFCC features</strong> and classify into one of 7 emotions:
        Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <div class="authors">
        Developed by<br>    
        <span>Mrunal Mehar &nbsp;&middot;&nbsp; Revannath Khatkepatil&nbsp;&middot;&nbsp; Prerana Shigavan</span>
    </div>
    <div class="authors">
        Under Guidance of<br>
        <span>Dr. L. K. Wani</span>
    </div>
</div>
""", unsafe_allow_html=True)