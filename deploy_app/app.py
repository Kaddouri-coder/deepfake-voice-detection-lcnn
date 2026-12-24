import os
import time
import base64
import tempfile
import warnings
import numpy as np
import librosa
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf
from spafe.features.lfcc import lfcc as spafe_lfcc

warnings.filterwarnings("ignore")

# ==========================================
# 1. CONFIGURATION (IDENTIQUE À L'ENTRAÎNEMENT)
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))      # .../Projet_ASVspoof/deploy_app
PROJECT_ROOT = os.path.dirname(BASE_DIR)                   # .../Projet_ASVspoof

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "lcnn_amsoftmax_seed_2026_best.keras")
LOGO_UMI_PATH = os.path.join(PROJECT_ROOT, "logo_umi.png")
LOGO_FST_PATH = os.path.join(PROJECT_ROOT, "logo_fst.png")

OPTIMAL_THRESHOLD = -21.54
SAMPLE_RATE = 16000
MAX_FRAMES = 600
NUM_CEPS = 20
SCALE_S = 30.0

st.set_page_config(
    page_title="Détection des Deepfakes Vocaux",
    layout="wide",
    initial_sidebar_state="collapsed"
)

def load_logo_b64(path):
    """Charge un logo en base64 (cherche au chemin donné, puis à côté de app.py)."""
    candidates = [path, os.path.join(BASE_DIR, os.path.basename(path))]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "rb") as f:
                ext = os.path.splitext(p)[1].lower().lstrip(".") or "png"
                mime = "jpeg" if ext in ("jpg", "jpeg") else ext
                return f"data:image/{mime};base64,{base64.b64encode(f.read()).decode()}"
    return None

# ==========================================
# 2. DESIGN SYSTEM SPLIT-SCREEN CLAIR (CSS)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* Masquer les éléments par défaut de Streamlit */
#MainMenu, footer, header[data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="collapsedControl"] {
    display: none !important;
    visibility: hidden !important;
}

/* Fond global et typographie */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Conteneur principal calé à gauche avec faible marge gauche */
.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding-top: 1.6rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: calc(34vw + 2.5rem) !important;
}

/* ==========================================
   PANNEAU LATÉRAL DROIT (THÈME CLAIR SLIDES)
   ========================================== */
.right-panel {
    position: fixed;
    top: 0;
    right: 0;
    width: 34vw;
    height: 100vh;
    background:
        radial-gradient(circle at 85% 15%, rgba(18, 94, 124, 0.11) 0%, rgba(18, 94, 124, 0) 55%),
        radial-gradient(circle at 15% 88%, rgba(0, 149, 217, 0.08) 0%, rgba(0, 149, 217, 0) 50%),
        linear-gradient(165deg, #F1F7FA 0%, #E7F2F7 55%, #DFEEF5 100%);
    border-left: 1px solid #D4E4EC;
    padding: 2rem 2.3rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    color: #0F172A;
    z-index: 99;
    box-sizing: border-box;
    overflow: hidden;
}

.rp-top {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 0.65rem;
}

.rp-live-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.28rem 0.7rem;
    border-radius: 9999px;
    background-color: #FFFFFF;
    border: 1px solid #CBE3EC;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    color: #065F46;
    text-transform: uppercase;
    box-shadow: 0 1px 2px rgba(18, 94, 124, 0.06);
}

.rp-live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #10B981;
    box-shadow: 0 0 6px rgba(16, 185, 129, 0.6);
    animation: pulse-dot 2s infinite;
}

@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.85); }
}

.rp-tag {
    font-size: 0.75rem;
    font-weight: 600;
    color: #125E7C;
    font-variant-numeric: tabular-nums;
    padding-left: 0.55rem;
    border-left: 1px solid #C6DCE6;
}

.rp-center {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    margin: auto 0;
}

.rp-emblem {
    width: 68px;
    height: 68px;
    border-radius: 18px;
    background-color: #FFFFFF;
    border: 1px solid #CBE3EC;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 1.4rem;
    box-shadow: 0 8px 24px rgba(18, 94, 124, 0.10);
}

.rp-heading {
    font-size: 1.5rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0 0 0.6rem 0;
}

.rp-desc {
    font-size: 0.88rem;
    line-height: 1.55;
    color: #475569;
    max-width: 315px;
    margin: 0 0 1.8rem 0;
}

.rp-features {
    width: 100%;
    max-width: 330px;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
    text-align: left;
}

.rp-feat-item {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    background-color: rgba(255, 255, 255, 0.78);
    border: 1px solid #D4E4EC;
    border-radius: 11px;
    padding: 0.7rem 0.9rem;
    box-shadow: 0 1px 3px rgba(18, 94, 124, 0.04);
}

.rp-feat-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.rp-icon-teal {
    background-color: #EBF5F8;
    border: 1px solid #CBE3EC;
    color: #125E7C;
}

.rp-icon-green {
    background-color: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #059669;
}

.rp-icon-sky {
    background-color: #F0F9FF;
    border: 1px solid #BAE6FD;
    color: #0284C7;
}

.rp-feat-text {
    font-size: 0.85rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.3;
}

.rp-feat-sub {
    font-size: 0.74rem;
    color: #64748B;
    margin-top: 0.1rem;
}

.rp-footer {
    text-align: center;
    font-size: 0.74rem;
    font-weight: 500;
    color: #64748B;
    padding-top: 1rem;
    border-top: 1px solid #D4E4EC;
}

/* ==========================================
   EN-TÊTE ACADÉMIQUE SAAS (UMI | TITRE | FST)
   ========================================== */
.academic-header {
    display: grid;
    grid-template-columns: auto 1fr auto;
    align-items: center;
    gap: 1.4rem;
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #125E7C;
    border-radius: 14px;
    padding: 1.15rem 1.5rem;
    margin-bottom: 1.35rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.03);
}

.header-logo {
    height: 70px;
    width: auto;
    max-width: 195px;
    object-fit: contain;
    display: block;
}

.header-logo-fst {
    height: 74px;
    width: auto;
    max-width: 210px;
    object-fit: contain;
    display: block;
}

.header-center {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 0.45rem;
}

.saas-title {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0;
}

.saas-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    width: fit-content;
    padding: 0.22rem 0.68rem;
    border-radius: 9999px;
    background-color: #EBF5F8;
    border: 1px solid #CBE3EC;
    color: #125E7C;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.saas-badge-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: #125E7C;
}

/* Cartes blanches SaaS */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.03) !important;
    padding: 1.4rem !important;
    margin-bottom: 1.15rem !important;
}

.card-section-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.7rem;
}

/* Zone d'importation (File Uploader) */
[data-testid="stFileUploader"] label {
    display: none !important;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #F8FAFC !important;
    border: 1.5px dashed #CBD5E1 !important;
    border-radius: 10px !important;
    padding: 1.35rem 1.25rem !important;
    transition: border-color 0.2s ease, background-color 0.2s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #125E7C !important;
    background-color: #F1F8FA !important;
}

[data-testid="stFileUploaderDropzone"] div,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {
    color: #475569 !important;
}

[data-testid="stFileUploaderDropzone"] svg {
    color: #125E7C !important;
    fill: #125E7C !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 0.35rem 0.9rem !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    border-color: #125E7C !important;
    color: #125E7C !important;
}

[data-testid="stFileUploaderFile"] {
    background-color: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 8px !important;
    padding: 0.45rem 0.75rem !important;
    margin-top: 0.5rem !important;
}

[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFile"] small,
[data-testid="stFileUploaderFile"] div {
    color: #0F172A !important;
}

/* Lecteur audio */
[data-testid="stAudio"] {
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
}

/* Bouton principal */
.stButton > button {
    background-color: #125E7C !important;
    color: #FFFFFF !important;
    border: 1px solid #125E7C !important;
    border-radius: 9px !important;
    padding: 0.65rem 1.25rem !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    width: 100% !important;
    box-shadow: 0 1px 2px rgba(18, 94, 124, 0.2) !important;
    transition: all 0.15s ease !important;
}

.stButton > button:hover {
    background-color: #0E4B63 !important;
    border-color: #0E4B63 !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(18, 94, 124, 0.22) !important;
}

.stButton > button:active {
    transform: translateY(0);
}

/* Spinner */
[data-testid="stSpinner"] p {
    color: #475569 !important;
    font-size: 0.9rem !important;
}

/* Verdict */
.verdict-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1.1rem 1.3rem;
    border-radius: 11px;
    margin-bottom: 1.15rem;
}

.verdict-bonafide {
    background-color: #F0FDF4;
    border: 1px solid #A7F3D0;
}

.verdict-spoof {
    background-color: #FEF2F2;
    border: 1px solid #FECACA;
}

.verdict-left {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}

.verdict-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.icon-bonafide { background-color: #10B981; color: #FFFFFF; }
.icon-spoof { background-color: #EF4444; color: #FFFFFF; }

.verdict-title-bonafide {
    font-size: 1.12rem;
    font-weight: 700;
    color: #065F46;
    line-height: 1.25;
}

.verdict-title-spoof {
    font-size: 1.12rem;
    font-weight: 700;
    color: #991B1B;
    line-height: 1.25;
}

.verdict-subtitle {
    font-size: 0.85rem;
    color: #475569;
    margin-top: 0.15rem;
}

.verdict-pill {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.3rem 0.65rem;
    border-radius: 6px;
}

.pill-bonafide { background-color: #D1FAE5; color: #065F46; }
.pill-spoof { background-color: #FEE2E2; color: #991B1B; }

/* Grille des 3 KPIs */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.85rem;
    margin-bottom: 1.05rem;
}

.kpi-box {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
}

.kpi-label {
    font-size: 0.75rem;
    font-weight: 500;
    color: #64748B;
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-size: 1.28rem;
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}

/* Expander LFCC */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

[data-testid="stExpander"] summary {
    color: #334155 !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    padding: 0.65rem 1rem !important;
}

[data-testid="stExpander"] summary:hover { color: #125E7C !important; }
[data-testid="stExpander"] svg { color: #64748B !important; fill: #64748B !important; }

/* Responsive (petits écrans) */
@media (max-width: 960px) {
    .right-panel { display: none !important; }
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-right: 1.5rem !important;
        padding-left: 1.5rem !important;
    }
}

@media (max-width: 640px) {
    .academic-header {
        grid-template-columns: 1fr;
        justify-items: center;
    }
    .kpi-grid { grid-template-columns: 1fr; }
    .verdict-pill { display: none; }
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. PANNEAU LATÉRAL DROIT (CLAIR & COHÉRENT)
# ==========================================
st.markdown("""
<div class="right-panel">
<div class="rp-top">
<div class="rp-live-badge">
<span class="rp-live-dot"></span>
Modèle actif
</div>
<span class="rp-tag">ASVspoof 2019</span>
<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#125E7C" stroke-width="2" stroke-linecap="round">
<line x1="4" y1="10" x2="4" y2="14"></line>
<line x1="9" y1="6" x2="9" y2="18"></line>
<line x1="14" y1="3" x2="14" y2="21"></line>
<line x1="19" y1="8" x2="19" y2="16"></line>
</svg>
</div>

<div class="rp-center">
<div class="rp-emblem">
<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#125E7C" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
<path d="M8 12h1.5l1.2-3 2.1 6 1.2-3H16" stroke="#0095D9" stroke-width="2"></path>
</svg>
</div>
<h2 class="rp-heading">Anti-Spoofing Vocal</h2>
<p class="rp-desc">
Vérification automatique de l'authenticité vocale face aux attaques de synthèse (TTS) et de conversion de voix (VC).
</p>

<div class="rp-features">
<div class="rp-feat-item">
<div class="rp-feat-icon rp-icon-teal">
<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
<line x1="4" y1="12" x2="4" y2="12.01"></line>
<line x1="8" y1="8" x2="8" y2="16"></line>
<line x1="12" y1="4" x2="12" y2="20"></line>
<line x1="16" y1="8" x2="16" y2="16"></line>
<line x1="20" y1="12" x2="20" y2="12.01"></line>
</svg>
</div>
<div>
<div class="rp-feat-text">Descripteur linéaire LFCC</div>
<div class="rp-feat-sub">Haute résolution spectrale (4–8 kHz)</div>
</div>
</div>

<div class="rp-feat-item">
<div class="rp-feat-icon rp-icon-green">
<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
<polyline points="9 12 11 14 15 10"></polyline>
</svg>
</div>
<div>
<div class="rp-feat-text">Généralisation Open-Set</div>
<div class="rp-feat-sub">EER 2,49 % sur 13 attaques inédites</div>
</div>
</div>

<div class="rp-feat-item">
<div class="rp-feat-icon rp-icon-sky">
<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
</svg>
</div>
<div>
<div class="rp-feat-text">Architecture Light CNN-9</div>
<div class="rp-feat-sub">Marge angulaire AM-Softmax · ~349k params</div>
</div>
</div>
</div>
</div>

<div class="rp-footer">
MST SIDI · Faculté des Sciences et Techniques d'Errachidia
</div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 4. COUCHES PERSONNALISÉES
# ==========================================
class MFM(tf.keras.layers.Layer):
    def call(self, x):
        a, b = tf.split(x, num_or_size_splits=2, axis=-1)
        return tf.maximum(a, b)


class CosineHead(tf.keras.layers.Layer):
    def __init__(self, num_classes=2, s=30.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.s = s

    def build(self, input_shape):
        self.W = self.add_weight(
            name="W",
            shape=(input_shape[-1], self.num_classes),
            initializer="glorot_uniform",
            trainable=True
        )

    def call(self, inputs):
        x_norm = tf.math.l2_normalize(inputs, axis=-1)
        w_norm = tf.math.l2_normalize(self.W, axis=0)
        return self.s * tf.matmul(x_norm, w_norm)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_classes": self.num_classes, "s": self.s})
        return cfg


@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(
        path,
        custom_objects={"MFM": MFM, "CosineHead": CosineHead},
        compile=False
    )

# ==========================================
# 5. EXTRACTION LFCC (IDENTIQUE AU SCRIPT SPAFE)
# ==========================================
def extract_lfcc_600(audio_path, max_frames=MAX_FRAMES):
    audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    features = spafe_lfcc(
        sig=audio,
        fs=sr,
        num_ceps=NUM_CEPS,
        nfilts=20,
        nfft=512
    )

    if features.shape[0] > max_frames:
        features = features[:max_frames, :]
    else:
        pad_width = max_frames - features.shape[0]
        features = np.pad(features, pad_width=((0, pad_width), (0, 0)), mode="constant")

    return features.astype(np.float32)


def predict_audio(model, lfcc_matrix):
    x = lfcc_matrix[np.newaxis, ..., np.newaxis]  # (1, 600, 20, 1)
    logits = model.predict(x, verbose=0)[0]
    score = float(logits[1] - logits[0])          # Spoof (1) - Bonafide (0)
    is_spoof = score >= OPTIMAL_THRESHOLD
    return is_spoof, score

# ==========================================
# 6. INTERFACE PRINCIPALE (ZONE GAUCHE)
# ==========================================

# --- BLOC 1 : HEADER ACADÉMIQUE (UMI | TITRE | FST) ---
umi_b64 = load_logo_b64(LOGO_UMI_PATH)
fst_b64 = load_logo_b64(LOGO_FST_PATH)

umi_html = f'<img src="{umi_b64}" class="header-logo" alt="UMI" />' if umi_b64 else '<div></div>'
fst_html = f'<img src="{fst_b64}" class="header-logo-fst" alt="FST Errachidia" />' if fst_b64 else '<div></div>'

st.markdown(f"""
<div class="academic-header">
{umi_html}
<div class="header-center">
<h1 class="saas-title">Détection des Deepfakes Vocaux</h1>
<div class="saas-badge">
<span class="saas-badge-dot"></span>
LFCC · LCNN-9 · AM-Softmax
</div>
</div>
{fst_html}
</div>
""", unsafe_allow_html=True)

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Impossible de charger le modèle ({MODEL_PATH}) : {e}")
    st.stop()

# --- BLOC 2 : CARTE D'IMPORTATION & ANALYSE ---
analyze_clicked = False
with st.container(border=True):
    st.markdown('<div class="card-section-label">Échantillon audio · 16 kHz Mono</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Importer un fichier audio",
        type=["wav", "flac", "mp3"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)
        analyze_clicked = st.button("Analyser l'audio", use_container_width=True)

# --- BLOC 3 : CARTE DE VERDICT & RÉSULTATS ---
if uploaded_file is not None and analyze_clicked:
    with st.spinner("Extraction LFCC et inférence en cours..."):
        t0 = time.perf_counter()
        suffix = "." + uploaded_file.name.split(".")[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            lfcc_matrix = extract_lfcc_600(tmp_path)
            is_spoof, score = predict_audio(model, lfcc_matrix)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        elapsed = time.perf_counter() - t0

    with st.container(border=True):
        st.markdown('<div class="card-section-label">Résultat de l\'analyse</div>', unsafe_allow_html=True)

        if is_spoof:
            st.markdown("""
<div class="verdict-banner verdict-spoof">
<div class="verdict-left">
<div class="verdict-icon icon-spoof">
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
<line x1="18" y1="6" x2="6" y2="18"></line>
<line x1="6" y1="6" x2="18" y2="18"></line>
</svg>
</div>
<div>
<div class="verdict-title-spoof">Voix falsifiée</div>
<div class="verdict-subtitle">Artefacts de synthèse vocale détectés</div>
</div>
</div>
<span class="verdict-pill pill-spoof">Spoof</span>
</div>
""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div class="verdict-banner verdict-bonafide">
<div class="verdict-left">
<div class="verdict-icon icon-bonafide">
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
<polyline points="20 6 9 17 4 12"></polyline>
</svg>
</div>
<div>
<div class="verdict-title-bonafide">Voix réelle</div>
<div class="verdict-subtitle">Aucune anomalie synthétique détectée</div>
</div>
</div>
<span class="verdict-pill pill-bonafide">Bonafide</span>
</div>
""", unsafe_allow_html=True)

        st.markdown(f"""
<div class="kpi-grid">
<div class="kpi-box">
<div class="kpi-label">Score de décision</div>
<div class="kpi-value">{score:.2f}</div>
</div>
<div class="kpi-box">
<div class="kpi-label">Seuil calibré</div>
<div class="kpi-value">{OPTIMAL_THRESHOLD:.2f}</div>
</div>
<div class="kpi-box">
<div class="kpi-label">Temps d'analyse</div>
<div class="kpi-value">{elapsed:.2f} s</div>
</div>
</div>
""", unsafe_allow_html=True)

        with st.expander("Afficher l'empreinte LFCC (600 × 20)", expanded=False):
            fig, ax = plt.subplots(figsize=(8, 2.5), dpi=150)
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            ax.imshow(lfcc_matrix.T, aspect="auto", origin="lower", cmap="magma")
            ax.set_xlabel("Trames temporelles (600 ≈ 6 s)", fontsize=9, color="#475569", labelpad=6)
            ax.set_ylabel("Coefficients LFCC", fontsize=9, color="#475569", labelpad=6)
            ax.tick_params(colors="#64748B", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#E2E8F0")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)