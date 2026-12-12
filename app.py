"""Aplikasi Streamlit untuk satu sistem hibrida QDA + MLP + Forward Chaining-CF."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import kualitas_air as ka
import mesin_aturan as ma
import halaman as hl

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "hasil" / "model" / "hybrid_wqd_model.pkl"
TABEL = BASE / "hasil" / "tabel"
st.set_page_config(page_title="AQUA INTEL | Hybrid Water Quality", page_icon="💧", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource(show_spinner="Memuat sistem hibrida QDA + MLP + FC-CF...")
def load_model():
    return ka.muat_model(MODEL_PATH, BASE / ka.FILE_DATASET)


@st.cache_data(show_spinner=False)
def load_dataset():
    X, y = ka.muat_data(BASE / ka.FILE_DATASET)
    split = ka.bagi_data(X, y)
    return X.agg(["min", "max", "median"]).T, split["X_test"], split["y_test"]


@st.cache_data(show_spinner=False)
def load_full():
    X, y = ka.muat_data(BASE / ka.FILE_DATASET)
    return X, y


def get_basis():
    """Basis aturan aktif; salinan di session_state agar bisa diubah saat demo tanpa menimpa berkas."""
    if "basis_aturan" not in st.session_state:
        st.session_state["basis_aturan"] = ma.muat_aturan()
    return st.session_state["basis_aturan"]


def baca_csv(nama):
    f = TABEL / nama
    return pd.read_csv(f) if f.exists() else None


ma_input = hl.INPUT_SENSOR
model, model_source = load_model()
stats, X_test, y_test = load_dataset()

# ── Futuristic Aqua Interface ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--cyan:#4de3df;--muted:#8fa9bd;--line:rgba(104,205,226,.16)}
.stApp{background:radial-gradient(ellipse at 8% 0%,rgba(23,144,173,.18),transparent 32%),radial-gradient(ellipse at 92% 8%,rgba(37,105,190,.16),transparent 30%),linear-gradient(160deg,#07111f 0%,#081827 48%,#07111d 100%);color:#e8f5ff;font-family:'Manrope',sans-serif}
[data-testid="stHeader"]{background:rgba(7,17,31,.78)}
.block-container{max-width:1440px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3,h4,p,label,[data-testid="stMarkdownContainer"]{font-family:'Manrope',sans-serif}
h1{letter-spacing:-.045em;font-weight:800!important;color:#f2fbff} h2,h3{letter-spacing:-.025em;color:#e9f8ff}
p,li,label{color:#c2d5e4} [data-testid="stCaptionContainer"]{color:var(--muted)!important} hr{border-color:var(--line)!important}
.aqua-hero{position:relative;overflow:hidden;padding:30px 34px 28px;border:1px solid rgba(77,227,223,.24);border-radius:24px;background:linear-gradient(115deg,rgba(13,39,57,.96),rgba(10,27,46,.90) 58%,rgba(17,52,72,.82));box-shadow:0 18px 60px rgba(0,0,0,.22),inset 0 1px 0 rgba(255,255,255,.04);margin:0 0 22px}
.aqua-hero:after{content:"";position:absolute;width:360px;height:360px;right:-90px;top:-190px;border-radius:50%;border:1px solid rgba(77,227,223,.24);box-shadow:0 0 0 28px rgba(77,227,223,.035),0 0 0 58px rgba(77,227,223,.025),0 0 90px rgba(77,227,223,.12)}
.aqua-kicker{color:#75eee3;font:500 11px 'DM Mono',monospace;letter-spacing:.18em;text-transform:uppercase}
.aqua-title{margin:10px 0 8px;color:#f3fbff;font-size:clamp(27px,4vw,43px);line-height:1.12;font-weight:800;letter-spacing:-.05em}.aqua-title span{color:#64e7df}
.aqua-sub{color:#a9c2d4;font-size:14px;max-width:760px;line-height:1.7}.aqua-pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.aqua-pill{border:1px solid rgba(105,229,222,.22);background:rgba(49,176,177,.09);color:#b5fff0;border-radius:99px;padding:6px 11px;font:11px 'DM Mono',monospace}
.aqua-orb{position:absolute;right:9%;top:28%;width:110px;height:110px;border-radius:50%;background:radial-gradient(circle at 35% 30%,rgba(140,255,239,.7),rgba(34,176,198,.17) 28%,rgba(32,106,168,.08) 62%,transparent 70%);filter:blur(1px);opacity:.8}
div[data-testid="stAlert"]{border-radius:14px;border:1px solid var(--line);background:rgba(13,31,48,.76)}
div[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(16,43,62,.92),rgba(10,27,43,.92));border:1px solid rgba(92,196,218,.17);border-radius:16px;padding:16px 18px;box-shadow:0 10px 28px rgba(0,0,0,.13)}
[data-testid="stMetricLabel"]{color:#9bb8cb!important;font-size:12px!important}[data-testid="stMetricValue"]{color:#78eee1!important;font-weight:800}
button[data-baseweb="tab"]{color:#9bb6c9;font-weight:700;border-radius:10px 10px 0 0;padding:13px 16px}button[data-baseweb="tab"][aria-selected="true"]{color:#7af0e4!important;background:rgba(52,183,184,.09)}
div[data-baseweb="tab-highlight"]{background:#59e5dc!important;height:3px}div[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid var(--line)}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div,[data-testid="stFileUploader"] section{background:rgba(10,27,43,.9)!important;border-color:rgba(107,190,212,.24)!important;border-radius:11px!important;color:#eaf8ff!important}input,textarea{color:#eaf8ff!important}div[data-testid="stNumberInput"] button{color:#72e9df!important}
.stRadio label{color:#c4d9e8!important}.stButton>button,.stDownloadButton>button{border:1px solid rgba(93,230,220,.38);border-radius:11px;color:#eafffb;background:linear-gradient(110deg,rgba(26,145,151,.92),rgba(32,103,157,.92));font-weight:800;padding:.58rem 1rem;transition:all .18s ease;box-shadow:0 7px 22px rgba(16,148,157,.15)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#8affef;transform:translateY(-1px);box-shadow:0 10px 28px rgba(46,207,205,.22);color:white}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:13px;overflow:hidden}[data-testid="stExpander"]{border:1px solid var(--line);border-radius:13px;background:rgba(12,29,45,.55)}[data-testid="stExpander"] summary{color:#d9f5ff;font-weight:700}
.aqua-section{color:#73e9df;font:500 10px 'DM Mono',monospace;letter-spacing:.16em;text-transform:uppercase;margin:8px 0 5px}.aqua-foot{color:#7695aa;font:10px 'DM Mono',monospace;text-align:center;padding:24px 0 5px;letter-spacing:.08em}
@media(max-width:700px){.block-container{padding:1rem .8rem 2rem}.aqua-hero{padding:22px 20px;border-radius:18px}.aqua-orb{right:-15px;opacity:.35}button[data-baseweb="tab"]{padding:10px 8px;font-size:12px}}

/* ── Readability patch: all Streamlit form controls ───────────────────── */
:root { color-scheme: dark; }
html, body, [class*="css"], [data-testid="stAppViewContainer"] { color:#eaf6ff !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
[data-testid="stMarkdownContainer"] p, [data-testid="stRadio"] label,
[data-testid="stCheckbox"] label, [data-testid="stToggle"] label,
[data-testid="stSlider"] label, [data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label, [data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label, [data-testid="stTextArea"] label,
[data-testid="stFileUploader"] label { color:#e1f2ff !important; opacity:1 !important; }
div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] div[data-baseweb="input"] > div {
 background:#10283b !important; border:1px solid #3b718c !important; border-radius:11px !important;
}
div[data-baseweb="input"] input, div[data-baseweb="textarea"] textarea,
div[data-testid="stNumberInput"] input, input[type="text"], input[type="number"],
input[type="date"], input[type="time"] {
 color:#f4fbff !important; -webkit-text-fill-color:#f4fbff !important;
 caret-color:#66eee4 !important; background:transparent !important; opacity:1 !important;
}
div[data-baseweb="input"] input::placeholder, div[data-baseweb="textarea"] textarea::placeholder,
input::placeholder, textarea::placeholder { color:#a9c3d5 !important; -webkit-text-fill-color:#a9c3d5 !important; opacity:1 !important; }
div[data-baseweb="select"] *, div[data-baseweb="popover"] *, ul[role="listbox"] *,
li[role="option"] *, div[role="option"] * { color:#edf8ff !important; }
div[data-baseweb="select"] span { color:#f4fbff !important; }
div[data-baseweb="select"] svg { fill:#8ceee5 !important; }
div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
 background:#10283b !important; border:1px solid #3b718c !important;
}
li[role="option"]:hover, div[role="option"]:hover { background:#1b4960 !important; }
span[data-baseweb="tag"] { background:#155568 !important; border:1px solid #3b9ca0 !important; }
span[data-baseweb="tag"] * { color:#f0fffe !important; }
[data-testid="stRadio"] div[role="radiogroup"] label, [data-testid="stCheckbox"] label,
[data-testid="stToggle"] label, [data-testid="stRadio"] div[role="radiogroup"] p,
[data-testid="stCheckbox"] p, [data-testid="stToggle"] p { color:#e1f2ff !important; }
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] { color:#c4d8e7 !important; }
[data-testid="stFileUploader"] section { background:#10283b !important; border:1px dashed #4a91a8 !important; }
[data-testid="stFileUploader"] section *, [data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span { color:#e5f5ff !important; opacity:1 !important; }
[data-testid="stFileUploader"] button { color:#f3ffff !important; background:#155568 !important; border:1px solid #4caeb1 !important; }
[data-testid="stDataFrame"] *, [data-testid="stTable"] *,
[data-testid="stExpander"] summary { color:#e8f5ff !important; }
[data-testid="stCaptionContainer"] *, small, .stCaption { color:#b2c9d9 !important; opacity:1 !important; }
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="textarea"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
 border-color:#65e9df !important; box-shadow:0 0 0 2px rgba(101,233,223,.18) !important;
}

/* ── AQUA INTEL: high-contrast controls and dark notices ── */
:root { color-scheme: dark !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background-color: #071522 !important;
  color: #eaf6ff !important;
}

/* Number input / text input: style the OUTER BaseWeb control as well as input text. */
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stDateInput"] [data-baseweb="input"],
[data-testid="stTimeInput"] [data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div {
  background: #102b40 !important;
  background-color: #102b40 !important;
  border: 1px solid #39738d !important;
  border-radius: 11px !important;
  box-shadow: none !important;
}
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input,
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea {
  background: transparent !important;
  background-color: transparent !important;
  color: #f4fbff !important;
  -webkit-text-fill-color: #f4fbff !important;
  caret-color: #62eee2 !important;
  opacity: 1 !important;
}
[data-testid="stNumberInput"] button {
  color: #72eee4 !important;
  background: #15394d !important;
  border-left: 1px solid #39738d !important;
}
[data-testid="stNumberInput"] button:hover { background: #1c5266 !important; }
input::placeholder, textarea::placeholder {
  color: #9db9ca !important;
  -webkit-text-fill-color: #9db9ca !important;
  opacity: 1 !important;
}

/* Labels and help text */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] *,
[data-testid="stMarkdownContainer"] p,
[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label,
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label {
  color: #dcecf7 !important;
  opacity: 1 !important;
}

/* Select controls and dropdown menu */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
  background: #102b40 !important;
  border: 1px solid #39738d !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"] * {
  color: #f1faff !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {
  background: #102b40 !important;
  border: 1px solid #39738d !important;
}
[role="option"], [role="option"] * { color: #f1faff !important; }
[role="option"]:hover { background: #1b4b60 !important; }

/* Streamlit warning/info/success/error banners: no more pale boxes. */
[data-testid="stAlert"] {
  border-radius: 14px !important;
  border: 1px solid #3b7186 !important;
  background: #10283a !important;
  color: #eaf6ff !important;
}
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] svg {
  color: #eaf6ff !important;
  fill: currentColor !important;
  opacity: 1 !important;
}
[data-testid="stAlert"][kind="warning"] {
  background: #302819 !important;
  border-color: #9b7837 !important;
}
[data-testid="stAlert"][kind="info"] {
  background: #102b40 !important;
  border-color: #367d9a !important;
}
[data-testid="stAlert"][kind="success"] {
  background: #102f2d !important;
  border-color: #328b78 !important;
}
[data-testid="stAlert"][kind="error"] {
  background: #351f29 !important;
  border-color: #a34b62 !important;
}

/* Upload area, tables, expanders */
[data-testid="stFileUploader"] section {
  background: #102b40 !important;
  border: 1px dashed #4b91a7 !important;
}
[data-testid="stFileUploader"] section *,
[data-testid="stFileUploader"] button {
  color: #effaff !important;
  opacity: 1 !important;
}
[data-testid="stExpander"] {
  background: #0c2233 !important;
  border: 1px solid #28536a !important;
  border-radius: 13px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * { color: #e6f7ff !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid #28536a !important;
  border-radius: 12px !important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {
  color: #a9c2d3 !important;
}

/* Left navigation / AQUA INTEL sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #091b2a 0%, #0b2233 58%, #081925 100%) !important;
  border-right: 1px solid rgba(77,227,223,.22) !important;
}
[data-testid="stSidebar"] > div:first-child { background: transparent !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #b8cfdd !important; }
.side-brand { padding: 12px 8px 22px; text-align: left; border-bottom: 1px solid rgba(104,205,226,.16); margin-bottom: 20px; }
.side-brand-icon { font-size: 29px; margin-bottom: 7px; filter: drop-shadow(0 0 12px rgba(77,227,223,.45)); }
.side-brand-name { color: #f0fbff; font: 800 21px 'Manrope',sans-serif; letter-spacing: .08em; }
.side-brand-name span { color: #59e4dc; }
.side-brand-caption { color: #789eb2; font: 9px 'DM Mono',monospace; letter-spacing: .14em; margin-top: 5px; }
.side-label { color: #62e5dc; font: 500 10px 'DM Mono',monospace; letter-spacing: .17em; margin: 8px 8px 12px; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap: 7px; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
  background: rgba(15,43,62,.58) !important; border: 1px solid rgba(104,205,226,.10) !important;
  border-radius: 11px !important; padding: 11px 12px !important; color: #c8dce8 !important;
  transition: all .18s ease; min-height: 42px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
  background: rgba(35,105,119,.28) !important; border-color: rgba(77,227,223,.38) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(100deg,rgba(31,143,145,.30),rgba(23,83,112,.32)) !important;
  border-color: rgba(77,227,223,.55) !important; box-shadow: inset 3px 0 #55e5dc, 0 5px 18px rgba(0,0,0,.12);
  color: #f0fffd !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label * { color: inherit !important; }
.side-status { margin: 28px 5px 10px; padding: 10px 11px; border: 1px solid rgba(77,227,223,.20); border-radius: 10px; background: rgba(28,113,111,.12); color: #9cebe1; font: 9px 'DM Mono',monospace; letter-spacing: .08em; }
.status-dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#59e4a9; margin-right:7px; box-shadow:0 0 9px #59e4a9; }
.side-footer { color:#6f91a6; font:8px 'DM Mono',monospace; line-height:1.8; letter-spacing:.07em; padding:8px 6px; }
@media(max-width: 700px) { [data-testid="stSidebar"] { min-width: 245px; } }

/* Plot containers blend into the app surface. */
[data-testid="stPyplot"], [data-testid="stPlotlyChart"],
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {
  background: transparent !important;
}

/* FINAL OVERRIDES — input controls and readable notice panels */
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="input"] > div,
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="input"] > div,
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextArea"] [data-baseweb="textarea"] > div {
  background: #102b40 !important;
  background-color: #102b40 !important;
  border-color: #4b879e !important;
  box-shadow: none !important;
}
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
  background: transparent !important;
  background-color: transparent !important;
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
  opacity: 1 !important;
  font-weight: 600 !important;
}
[data-testid="stNumberInput"] button {
  background: #15394d !important;
  color: #72eee4 !important;
  border-color: #39738d !important;
}
[data-testid="stNumberInput"] button svg { fill: #72eee4 !important; }

/* Do not rely on Streamlit's changing stAlert DOM for the two research notices. */
.aqua-notice {
  display: block; width: 100%; box-sizing: border-box;
  padding: 17px 20px; margin: 12px 0 18px;
  border-radius: 14px; color: #eaf6ff !important;
  font: 14px/1.7 'Manrope', sans-serif;
  opacity: 1 !important;
}
.aqua-notice, .aqua-notice * { color: #eaf6ff !important; opacity: 1 !important; }
.aqua-notice strong { color: #ffffff !important; font-weight: 800; }
.aqua-notice.warning { background: #302819 !important; border: 1px solid #a17c39 !important; }
.aqua-notice.info { background: #102b40 !important; border: 1px solid #367d9a !important; }
.aqua-notice .notice-title { display:block; margin-bottom:4px; font-weight:800; color:#fff4d5 !important; }
.aqua-notice.info .notice-title { color:#9df4ed !important; }

/* Kotak angka pada Streamlit versi baru: latar gelap agar nilai terbaca */
[data-testid="stNumberInputContainer"] {
  background-color: #102b40 !important;
  border: 1px solid #4b879e !important;
}
[data-testid="stNumberInputField"] {
  color: #ffffff !important;
  -webkit-text-fill-color: #ffffff !important;
  font-weight: 600 !important;
}
[data-testid="stNumberInputContainer"]:focus-within { border-color: #65e9df !important; }

/* Kotak pesan (info/warning/success/error) pada Streamlit versi baru */
[data-testid="stAlertContainer"] {
  background-color: #102b40 !important;
  border: 1px solid #367d9a !important;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="aqua-hero"><div class="aqua-orb"></div>
<div class="aqua-kicker">AQUA INTEL / WATER QUALITY ANALYTICS</div>
<div class="aqua-title">Klasifikasi Kualitas Air<br><span>Sistem Hibrida Cerdas</span></div>
<div class="aqua-sub">Platform analitik kualitas air budidaya perikanan dengan integrasi Quadratic Discriminant Analysis, Multilayer Perceptron, Forward Chaining, dan Certainty Factor dalam satu keputusan klasifikasi.</div>
<div class="aqua-pills"><span class="aqua-pill">QDA ENGINE</span><span class="aqua-pill">MLP NEURAL NETWORK</span><span class="aqua-pill">FORWARD CHAINING</span><span class="aqua-pill">CERTAINTY FACTOR</span></div></div>
""", unsafe_allow_html=True)


st.markdown('<div class="aqua-section">STUDI KASUS KENDARI · DATA SEKUNDER WQD</div>', unsafe_allow_html=True)
wq, wm, wf = model["bobot_fusi"]

# Navigasi utama di sidebar kiri
st.sidebar.markdown("""
<div class="side-brand">
  <div class="side-brand-icon">💧</div>
  <div class="side-brand-name">AQUA <span>INTEL</span></div>
  <div class="side-brand-caption">WATER QUALITY ANALYTICS</div>
</div>
<div class="side-label">MAIN MENU</div>
""", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Navigasi aplikasi",
    ["🏠  Analisis Masalah", "🔍  Prediksi & Aerator", "📄  Prediksi Massal", "📊  Evaluasi ML", "🧠  Mesin Aturan", "⚖️  Etika & SDGs", "ℹ️  Metodologi"],
    label_visibility="collapsed",
    key="main_navigation",
)
st.sidebar.markdown("""
<div class="side-status"><span class="status-dot"></span> HYBRID ENGINE ACTIVE</div>
<div class="side-footer">QDA · MLP · FORWARD CHAINING-CF<br/>KENDARI · SULAWESI TENGGARA · PROTOTYPE</div>
""", unsafe_allow_html=True)


def show_result(data, actual=None):
    result = ka.prediksi_hibrida(model, data)
    kelas = int(result["prediksi"][0])
    nama = ka.NAMA_KELAS[kelas]
    scores = result["skor_fusi"][0]
    st.subheader("Hasil klasifikasi akhir sistem hibrida")
    color = {0: "normal", 1: "normal", 2: "inverse"}.get(kelas, "normal")
    st.metric("Kualitas air terklasifikasi", nama)
    st.caption("Keputusan akhir diperoleh dari Weighted Decision Fusion QDA + MLP + FC-CF.")
    # Dark-themed chart that visually matches the AQUA INTEL navy/cyan interface.
    fig, ax = plt.subplots(figsize=(9, 2.8), constrained_layout=True)
    fig.patch.set_facecolor("#0b1d2b")
    ax.set_facecolor("#0b1d2b")
    bars = ax.barh(
        list(ka.URUTAN_KELAS), scores,
        color=["#42d6c8", "#319fc1", "#5279a8"],
        edgecolor="#8af3e7", linewidth=0.7, height=0.52
    )
    ax.invert_yaxis()
    ax.set_xlabel("Skor keputusan hibrida", color="#b8d0df", labelpad=9)
    ax.tick_params(axis="x", colors="#a9c2d3", labelsize=9)
    ax.tick_params(axis="y", colors="#e5f5ff", labelsize=10)
    ax.grid(axis="x", color="#29485b", alpha=0.65, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#29485b")
    ax.xaxis.label.set_color("#b8d0df")
    ax.set_xlim(0, max(float(np.max(scores)) * 1.18, 0.05))
    for bar, value in zip(bars, scores):
        ax.text(
            bar.get_width() + max(float(np.max(scores)) * 0.018, 0.002),
            bar.get_y() + bar.get_height()/2, f"{value:.4f}",
            va="center", ha="left", color="#eafcff", fontsize=9, fontweight="bold"
        )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Skor keputusan bukan probabilitas terkalibrasi dan bukan nilai Certainty Factor.")
    if actual is not None:
        st.write("✅ Prediksi sesuai label WQD" if kelas == int(actual) else "❌ Prediksi berbeda dari label WQD")
        st.caption(f"Label aktual dataset: **{ka.NAMA_KELAS[int(actual)]}**")

    sensor = {f: float(data[f].iloc[0]) for f in ma_input}
    st.divider()
    hl.tampilkan_rekomendasi(sensor, scores, get_basis())
    st.divider()
    with st.expander("Lihat proses internal QDA + MLP + Forward Chaining-CF"):
        left, right = st.columns(2)
        with left:
            st.markdown("**Kontribusi QDA dan MLP**")
            st.dataframe(pd.DataFrame({
                "QDA (posterior)": result["P_QDA"][0],
                "MLP (posterior)": result["P_MLP"][0],
            }, index=ka.URUTAN_KELAS).style.format("{:.5f}"), use_container_width=True)
        with right:
            st.markdown("**Skor CF per kelas**")
            st.dataframe(pd.DataFrame({
                "CF mentah": result["skor_CF_mentah"][0],
                "CF setelah Softmax": result["P_CF"][0],
            }, index=ka.URUTAN_KELAS).style.format("{:.5f}"), use_container_width=True)
            st.caption("CF mentah adalah MB − MD; Softmax hanya normalisasi skor untuk fusi, bukan probabilitas pakar.")
        st.markdown("**Forward Chaining — aturan yang aktif**")
        active = result["aktivasi"].iloc[0]["aturan_aktif"]
        if active == "-":
            st.info("Tidak ada aturan Forward Chaining yang aktif. Fusi menggunakan QDA dan MLP dengan bobot dinormalisasi ulang.")
        else:
            for rule in active.split(", "):
                st.write(f"- **{rule}:** {ka.DESKRIPSI_ATURAN[rule]}")
        st.markdown("**Bobot Weighted Decision Fusion**")
        st.write(f"QDA = {wq:.2f} · MLP = {wm:.2f} · FC-CF = {wf:.2f} · Temperature = {model['temperature']:.2f}")
        if wf == 0:
            st.warning("Bobot FC-CF = 0,00 sesuai hasil optimasi notebook; FC-CF belum memengaruhi skor keputusan akhir.")


if page == "🏠  Analisis Masalah":
    hl.analisis_masalah()


elif page == "🔍  Prediksi & Aerator":
    mode = st.radio("Sumber data", ["Input parameter manual", "Pilih sampel dari data uji"], horizontal=True)
    if mode == "Input parameter manual":
        st.write("Masukkan 14 parameter. Nilai awal diisi menggunakan median dataset WQD.")
        values = {}
        cols = st.columns(3)
        for i, feature in enumerate(ka.FITUR):
            low = float(stats.loc[feature, "min"])
            high = float(stats.loc[feature, "max"])
            median = float(stats.loc[feature, "median"])
            with cols[i % 3]:
                values[feature] = st.number_input(feature, min_value=low, max_value=high,
                    value=median, step=max((high-low)/500, 0.0001), format="%.5f", key=f"hy_{feature}")
        data = pd.DataFrame([values], columns=ka.FITUR)
        actual = None
    else:
        idx = st.number_input("Nomor sampel data uji", min_value=0, max_value=len(X_test)-1, value=0, step=1)
        data = X_test.iloc[[int(idx)]]
        actual = int(y_test.iloc[int(idx)])
        st.caption(f"Indeks dataset: {data.index[0]} | Label WQD aktual: {ka.NAMA_KELAS[actual]}")
        st.dataframe(data.T.rename(columns={data.index[0]: "Nilai"}), use_container_width=True)

    warnings_data = []
    if data["Temp"].iloc[0] > 40 or data["Temp"].iloc[0] < 5:
        warnings_data.append("Temperatur di luar rentang pemeriksaan 5–40 °C.")
    if data["pH`"].iloc[0] < 0 or data["pH`"].iloc[0] > 14:
        warnings_data.append("pH di luar skala 0–14.")
    if warnings_data:
        st.warning(" ".join(warnings_data) + " Nilai ekstrem seperti ini juga terdapat pada dataset WQD dan tidak dihapus dalam penelitian.")
    st.divider()
    show_result(data, actual)


elif page == "📄  Prediksi Massal":
    st.write("Unggah CSV atau Excel yang memiliki 14 kolom fitur dengan nama kolom persis seperti dataset WQD.")
    template = pd.DataFrame([stats["median"].to_dict()], columns=ka.FITUR)
    st.download_button("⬇️ Unduh templat CSV", template.to_csv(index=False).encode("utf-8"),
        file_name="template_input_kualitas_air.csv", mime="text/csv")
    upload = st.file_uploader("Pilih file CSV/XLSX", type=["csv", "xlsx"])
    if upload is not None:
        try:
            data = pd.read_csv(upload) if upload.name.lower().endswith(".csv") else pd.read_excel(upload)
            missing = [f for f in ka.FITUR if f not in data.columns]
            if missing:
                st.error("Kolom fitur tidak ditemukan: " + ", ".join(missing))
            else:
                numeric = data[ka.FITUR].apply(pd.to_numeric, errors="coerce")
                if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
                    st.error("Semua 14 fitur harus berisi angka yang valid dan tidak kosong.")
                else:
                    data = numeric.reset_index(drop=True)
                    result = ka.prediksi_hibrida(model, data)
                    out = data.copy()
                    out["Hasil_Klasifikasi_Hibrida"] = result["nama_prediksi"]
                    out["Skor_Excellent"] = result["skor_fusi"][:, 0]
                    out["Skor_Good"] = result["skor_fusi"][:, 1]
                    out["Skor_Poor"] = result["skor_fusi"][:, 2]
                    out["Aturan_Forward_Chaining_Aktif"] = result["aktivasi"]["aturan_aktif"].values
                    basis = get_basis()
                    rek = [ma.jalankan(data.iloc[i][hl.INPUT_SENSOR].to_dict(), result["skor_fusi"][i], basis)
                           for i in range(len(data))]
                    out["Rekomendasi_Aerator"] = [ma.TINDAKAN[r["aerator"]] if r["aerator"] else "Verifikasi manual" for r in rek]
                    out["CF_Rekomendasi"] = [round(r["cf_aerator"], 4) for r in rek]
                    out["Tindakan_Pendukung"] = ["; ".join(ma.TINDAKAN[k] for k, _ in r["aksi_lain"]) or "-" for r in rek]
                    st.success(f"Berhasil mengklasifikasikan {len(out)} baris menggunakan satu sistem hibrida.")
                    st.dataframe(out, use_container_width=True)
                    st.download_button("⬇️ Unduh hasil klasifikasi hibrida", out.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_klasifikasi_hibrida.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"File tidak dapat diproses: {exc}")


elif page == "📊  Evaluasi ML":
    hl.evaluasi_ml(TABEL, model, wq, wm, wf)


elif page == "🧠  Mesin Aturan":
    hl.mesin_aturan_page(model, stats["median"])


elif page == "⚖️  Etika & SDGs":
    X_all, y_all = load_full()
    hl.etika_sdgs(X_all, y_all, TABEL)


elif page == "ℹ️  Metodologi":
    st.subheader("Arsitektur sistem hibrida")
    st.markdown("""
    1. **Preprocessing:** imputasi median dan StandardScaler di dalam pipeline; parameter dipelajari dari data pengembangan.
    2. **QDA:** Quadratic Discriminant Analysis, `reg_param = 0.00`, menggunakan 14 fitur.
    3. **MLP:** Multilayer Perceptron, arsitektur `(128, 64)`, ReLU, Adam, early stopping.
    4. **Forward Chaining:** delapan aturan berbasis temperatur, pH, dan Dissolved Oxygen.
    5. **Certainty Factor:** `CF = MB − MD`, Laplace smoothing `alpha = 1`, agregasi Maximum CF.
    6. **Weighted Decision Fusion:** menggabungkan skor QDA, MLP, dan skor CF yang dinormalisasi Softmax.
    7. **Keputusan akhir:** kelas dengan skor fusi terbesar.
    8. **Mesin aturan aerator:** forward chaining berlapis dengan certainty factor (`aturan_aerator.json`, 22 aturan) memakai nilai sensor dan skor fusi model untuk merekomendasikan tindakan aerator, ganti air, pakan, dan verifikasi manual.
    """)
    st.write("**Bobot fusi terpilih:**", {"QDA": wq, "MLP": wm, "FC-CF": wf}, "| Temperature:", model["temperature"])
    st.caption(model_source)
    st.subheader("Keterbatasan penelitian")
    st.markdown("""
    - Dataset WQD adalah dataset sekunder; belum terbukti berasal dari kolam budidaya Kota Kendari atau khusus ikan lele.
    - Label Excellent, Good, dan Poor mengikuti label dataset WQD, bukan standar ambang kualitas air yang divalidasi untuk spesies tertentu.
    - Dataset memiliki sejumlah nilai ekstrem pada temperatur dan pH; notebook memeriksanya tetapi tidak menghapusnya.
    - Aturan R1–R8 hanya menggunakan temperatur, pH, dan DO; CF-nya empiris dari label WQD dan berbobot 0 pada fusi. Aturan aerator (A–C) memakai ambang rancangan awal dan CF yang ditetapkan manual, belum divalidasi pakar.
    - Hasil evaluasi bukan pengganti validasi lapangan.
    """)
    for filename, title in [("RINGKASAN_HASIL_DAN_KETERBATASAN.md", "Dokumentasi hasil dan keterbatasan"),
                            ("AI_USAGE_STATEMENT.md", "Pernyataan penggunaan AI")]:
        path = BASE / "dokumentasi" / filename if filename.startswith("RINGKASAN") else BASE / filename
        if path.exists():
            with st.expander(title):
                st.markdown(path.read_text(encoding="utf-8"))


st.markdown("""<div class="aqua-foot">AQUA INTEL · HYBRID QDA / MLP / FC-CF · RESEARCH PROTOTYPE</div>""", unsafe_allow_html=True)
