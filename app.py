"""
app.py — EmojiSense AI
Complete production-ready Streamlit application.
Run: streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import json
import time

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Optional word cloud
try:
    from wordcloud import WordCloud
    _WC_OK = True
except ImportError:
    _WC_OK = False

from utils import (
    model_exists,
    load_mapping,
    load_train_data,
    load_test_data,
    get_training_progress,
    get_dataset_stats,
    get_model_size,
    get_model_modified_time,
    format_number,
)

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EmojiSense AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "EmojiSense AI — Bidirectional LSTM Emoji Predictor"},
)

# ─────────────────────────────────────────────────────────────
# INJECT CSS
# ─────────────────────────────────────────────────────────────
def _inject_css() -> None:
    # External stylesheet
    css_file = "assets/styles.css"
    if os.path.exists(css_file):
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    # Inline master styles
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Reset & base ──────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    background: #06060f !important;
    color: #e2e8f0 !important;
}

/* ── Sidebar ───────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: rgba(6,6,15,0.97) !important;
    border-right: 1px solid rgba(99,102,241,0.18) !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 0 !important; }

/* ── Block container ───────────────────────────────── */
.main .block-container {
    padding: 1.8rem 2.5rem !important;
    max-width: 1380px !important;
}

/* ── Hide default chrome ──────────────────────────── */
#MainMenu, footer, header { visibility: hidden !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }

/* ── Scrollbar ─────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: rgba(255,255,255,0.02); }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.45); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: rgba(99,102,241,0.7); }

/* ── Buttons ───────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 11px !important;
    padding: 0.6rem 1.5rem !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.38) !important;
    cursor: pointer !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 22px rgba(99,102,241,0.5) !important;
}
.stButton > button:active { transform: translateY(0) !important; }
.stButton > button:disabled {
    background: rgba(255,255,255,0.08) !important;
    color: #475569 !important;
    box-shadow: none !important;
    transform: none !important;
    cursor: not-allowed !important;
}

/* ── Inputs ────────────────────────────────────────── */
.stTextArea > label, .stTextInput > label,
.stSelectbox > label, .stSlider > label,
.stMultiSelect > label { color: #94a3b8 !important; font-size: 13px !important; }

.stTextArea textarea,
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 11px !important;
    color: #f1f5f9 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
.stTextArea textarea:focus,
.stTextInput > div > div > input:focus {
    border-color: rgba(99,102,241,0.55) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.14) !important;
    outline: none !important;
}

/* ── Selectbox ─────────────────────────────────────── */
.stSelectbox > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 11px !important;
    color: #f1f5f9 !important;
}

/* ── Slider ────────────────────────────────────────── */
.stSlider [data-baseweb="slider"] [role="slider"] {
    background: #6366f1 !important;
    border-color: #6366f1 !important;
}

/* ── Progress bar ─────────────────────────────────── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg,#6366f1,#8b5cf6,#ec4899) !important;
    border-radius: 50px !important;
}

/* ── Tabs ──────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 2px;
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 3px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 7px 18px;
    font-size: 13px;
    font-weight: 500;
    color: #64748b;
    transition: all 0.2s ease;
    border: none !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(99,102,241,0.2) !important;
    color: #a5b4fc !important;
}

/* ── Metrics ───────────────────────────────────────── */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] { color: #64748b !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-weight: 700 !important; }

/* ── Dataframe ─────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
.dvn-scroller { background: rgba(255,255,255,0.02) !important; }

/* ── Download button ─────────────────────────────── */
[data-testid="stDownloadButton"] > button {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    color: #94a3b8 !important;
    box-shadow: none !important;
}
[data-testid="stDownloadButton"] > button:hover {
    background: rgba(99,102,241,0.12) !important;
    border-color: rgba(99,102,241,0.35) !important;
    color: #a5b4fc !important;
    transform: translateY(-1px) !important;
}

/* ── Alert / info boxes ────────────────────────────── */
[data-testid="stAlert"] { border-radius: 12px !important; border: none !important; }

/* ── Expander ──────────────────────────────────────── */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 12px !important;
    color: #94a3b8 !important;
}

/* ── Plotly ────────────────────────────────────────── */
.js-plotly-plot .plotly { border-radius: 14px; overflow: hidden; }

/* ── Custom component classes ──────────────────────── */

/* Glass card */
.gc {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 18px;
    padding: 24px;
    backdrop-filter: blur(16px);
    margin-bottom: 16px;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.gc:hover {
    border-color: rgba(99,102,241,0.22);
    box-shadow: 0 4px 28px rgba(99,102,241,0.08);
}

/* Metric card */
.mc {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 22px 20px;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.mc::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg,#6366f1,#8b5cf6,#ec4899);
    opacity: 0;
    transition: opacity 0.3s ease;
}
.mc:hover::after { opacity: 1; }
.mc:hover {
    border-color: rgba(99,102,241,0.28);
    box-shadow: 0 6px 28px rgba(99,102,241,0.12);
    transform: translateY(-2px);
}
.mc-icon  { font-size: 26px; margin-bottom: 10px; }
.mc-val   {
    font-size: 32px; font-weight: 800; line-height: 1;
    background: linear-gradient(135deg,#6366f1,#a5b4fc);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.mc-label {
    font-size: 11px; color: #475569; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin-top: 6px;
}

/* Hero */
.hero { text-align: center; padding: 52px 24px 32px; }
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.28);
    border-radius: 50px; padding: 5px 16px;
    font-size: 12px; font-weight: 600; color: #a5b4fc;
    margin-bottom: 20px;
}
.hero-title {
    font-size: clamp(32px,5.5vw,68px);
    font-weight: 900; line-height: 1.06;
    background: linear-gradient(135deg,#fff 0%,#c7d2fe 50%,#f0abfc 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 16px;
}
.hero-sub {
    font-size: clamp(14px,1.8vw,19px); color: #64748b;
    max-width: 580px; margin: 0 auto 32px; line-height: 1.65; font-weight: 400;
}

/* Section header */
.sh { margin-bottom: 24px; padding-bottom: 14px; border-bottom: 1px solid rgba(255,255,255,0.06); }
.sh-title { font-size: 22px; font-weight: 700; color: #f1f5f9; }
.sh-sub   { font-size: 13px; color: #64748b; margin-top: 4px; }

/* Status badge */
.sb {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 12px; border-radius: 50px;
    font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.07em;
}
.sb-green  { background: rgba(34,197,94,0.12);  border: 1px solid rgba(34,197,94,0.3);  color: #4ade80; }
.sb-yellow { background: rgba(234,179,8,0.12);  border: 1px solid rgba(234,179,8,0.3);  color: #facc15; }
.sb-red    { background: rgba(239,68,68,0.12);  border: 1px solid rgba(239,68,68,0.3);  color: #f87171; }
.sb-indigo { background: rgba(99,102,241,0.12); border: 1px solid rgba(99,102,241,0.3); color: #a5b4fc; }

/* Prediction result card */
.pred-card {
    background: linear-gradient(135deg,rgba(99,102,241,0.14),rgba(139,92,246,0.09));
    border: 1px solid rgba(99,102,241,0.28);
    border-radius: 22px; padding: 36px 28px;
    text-align: center;
    animation: emojiPop 0.55s cubic-bezier(0.34,1.56,0.64,1) both;
}
.pred-emoji { font-size: 92px; line-height: 1; display: block; margin-bottom: 14px; }
.pred-conf  {
    display: inline-block;
    background: rgba(99,102,241,0.18);
    border: 1px solid rgba(99,102,241,0.38);
    border-radius: 50px; padding: 5px 18px;
    font-size: 13px; color: #a5b4fc; font-weight: 700;
}

/* Top-K row */
.tk-row {
    background: rgba(255,255,255,0.028);
    border: 1px solid rgba(255,255,255,0.055);
    border-radius: 11px; padding: 13px 16px;
    margin-bottom: 8px; display: flex; align-items: center; gap: 14px;
    transition: all 0.2s ease;
}
.tk-row:hover {
    background: rgba(99,102,241,0.07);
    border-color: rgba(99,102,241,0.2);
}

/* History row */
.hr-row {
    background: rgba(255,255,255,0.028);
    border: 1px solid rgba(255,255,255,0.055);
    border-radius: 11px; padding: 13px 16px;
    margin-bottom: 7px; transition: all 0.2s ease;
}
.hr-row:hover {
    background: rgba(99,102,241,0.06);
    border-color: rgba(99,102,241,0.18);
}

/* Architecture node */
.arch-node {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 11px; padding: 14px 10px;
    text-align: center; margin-bottom: 10px;
}

/* Epoch badge */
.ep-badge {
    width: 58px; height: 58px;
    background: linear-gradient(135deg,#6366f1,#8b5cf6);
    border-radius: 50%; display: flex; align-items: center; justify-content: center;
    font-size: 18px; font-weight: 800; color: #fff;
    margin: 0 auto 12px;
}

/* Keyframe for emoji pop */
@keyframes emojiPop {
    0%  { transform: scale(0.3) rotate(-12deg); opacity: 0; }
    60% { transform: scale(1.18) rotate(3deg);              }
    100%{ transform: scale(1)    rotate(0deg);  opacity: 1; }
}
@keyframes float {
    0%,100% { transform: translateY(0);   }
    50%     { transform: translateY(-9px);}
}
@keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:.55;} }

.float { animation: float 3.2s ease-in-out infinite; }
.pulse { animation: pulse 2.2s ease-in-out infinite; }
</style>
""",
        unsafe_allow_html=True,
    )


_inject_css()


# ─────────────────────────────────────────────────────────────
# PLOTLY DARK THEME HELPER
# ─────────────────────────────────────────────────────────────
_COLORS = ["#6366f1", "#8b5cf6", "#ec4899", "#06b6d4", "#10b981",
           "#f59e0b", "#ef4444", "#a78bfa", "#34d399", "#fb923c"]


def _theme(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.018)",
        font=dict(family="Inter, sans-serif", color="#94a3b8", size=12),
        colorway=_COLORS,
        title=dict(text=title, font=dict(size=17, color="#f1f5f9", family="Inter")) if title else None,
        margin=dict(l=16, r=16, t=48 if title else 16, b=16),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.08)",
                    borderwidth=1, font=dict(color="#94a3b8", size=11)),
        hoverlabel=dict(bgcolor="rgba(6,6,15,0.92)", bordercolor="rgba(99,102,241,0.4)",
                        font=dict(color="#f1f5f9", family="Inter", size=12)),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False,
                     showline=False, tickfont=dict(color="#475569", size=11))
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False,
                     showline=False, tickfont=dict(color="#475569", size=11))
    return fig


# ─────────────────────────────────────────────────────────────
# CACHED DATA LOADERS (Streamlit cache across reruns)
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _cached_train() -> pd.DataFrame:
    return load_train_data()

@st.cache_data(show_spinner=False)
def _cached_test() -> pd.DataFrame:
    return load_test_data()

@st.cache_data(show_spinner=False)
def _cached_mapping() -> pd.DataFrame:
    return load_mapping()

@st.cache_resource(show_spinner=False)
def _load_model_artifacts():
    """Load (model, tokenizer, le) once per process, cache on disk read."""
    from predict import load_all_artifacts
    return load_all_artifacts()


# ─────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────
_DEFAULTS: dict = {
    "model": None,
    "tokenizer": None,
    "label_encoder": None,
    "model_loaded": False,
    "pred_history": [],          # list of dicts
    "nav": "🏠 Home",
    "settings": {
        "top_k": 5,
        "max_len": 50,
        "vocab_size": 10_000,
        "epochs": 30,
        "batch_size": 64,
        "embedding_dim": 128,
        "lstm_units": 128,
        "dropout_rate": 0.3,
    },
}

for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ─────────────────────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────────────────────
def _try_load_model() -> bool:
    """Attempt to load model artifacts; update session_state. Return success."""
    if not model_exists():
        return False
    if st.session_state.model_loaded:
        return True
    try:
        model, tok, le = _load_model_artifacts()
        st.session_state.model = model
        st.session_state.tokenizer = tok
        st.session_state.label_encoder = le
        st.session_state.model_loaded = True
        return True
    except Exception as exc:
        st.error(f"⚠️ Failed to load model: {exc}")
        return False


def _clear_model_cache() -> None:
    _load_model_artifacts.clear()
    st.session_state.model_loaded = False
    st.session_state.model = None
    st.session_state.tokenizer = None
    st.session_state.label_encoder = None


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
_PAGES = [
    "🏠 Home",
    "🤖 Predict Emoji",
    "📊 Dashboard",
    "📂 Dataset Explorer",
    "📈 Model Performance",
    "🧠 Train Model",
    "⚙ Settings",
    "ℹ About",
]


def _sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
<div style="padding:24px 20px 28px; border-bottom:1px solid rgba(255,255,255,0.06);">
  <div style="text-align:center; font-size:44px; margin-bottom:6px; animation:float 3s ease-in-out infinite;">🤖</div>
  <div style="text-align:center; font-size:20px; font-weight:800;
              background:linear-gradient(135deg,#6366f1,#a5b4fc);
              -webkit-background-clip:text; -webkit-text-fill-color:transparent;
              background-clip:text;">EmojiSense AI</div>
  <div style="text-align:center; font-size:10px; color:#334155;
              text-transform:uppercase; letter-spacing:.12em; margin-top:4px;">
    Powered by Bidirectional LSTM
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        # Model status indicator
        if model_exists():
            st.markdown(
                '<div style="text-align:center;padding:12px 0 4px;">'
                '<span class="sb sb-green">● Model Ready</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="text-align:center;padding:12px 0 4px;">'
                '<span class="sb sb-yellow">● Not Trained</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        page = st.radio(
            "nav",
            _PAGES,
            index=_PAGES.index(st.session_state.nav) if st.session_state.nav in _PAGES else 0,
            label_visibility="collapsed",
            key="__nav_radio",
        )
        st.session_state.nav = page

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()

        # Quick stats if available
        stats = get_dataset_stats()
        if stats:
            st.markdown(
                '<div style="font-size:11px;color:#334155;text-transform:uppercase;'
                'letter-spacing:.1em;padding:0 4px 10px;">Quick Stats</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("Samples", format_number(stats.get("total_samples", 0)))
            c2.metric("Classes", stats.get("num_classes", 20))
            st.divider()

        st.markdown(
            """
<div style="text-align:center;font-size:11px;color:#1e293b;padding:8px 0 16px;">
  EmojiSense AI v1.0 &nbsp;·&nbsp;
  <span style="color:#6366f1;">● Live</span>
</div>
""",
            unsafe_allow_html=True,
        )

    return page


# ─────────────────────────────────────────────────────────────
# ── PAGE: HOME ──────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_home() -> None:
    st.markdown(
        """
<div class="hero">
  <div class="hero-badge">✨ Bidirectional LSTM · 20 Emoji Classes</div>
  <div class="hero-title">AI-Powered<br>Emoji Prediction</div>
  <div class="hero-sub">
    EmojiSense AI analyses your text and surfaces the most contextually
    appropriate emojis using a state-of-the-art deep learning model
    trained on real-world social media data.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Floating emoji bar
    st.markdown(
        '<div class="float" style="text-align:center;font-size:34px;'
        'letter-spacing:10px;margin-bottom:44px;">😊 ❤️ 😂 🔥 🎉 💕 😍 ✨ 😘 💯</div>',
        unsafe_allow_html=True,
    )

    # ── Stat cards ──────────────────────────────────────────
    stats = get_dataset_stats()
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("📦", format_number(stats.get("total_samples", 0) or 0), "Training Samples"),
        ("🎯", str(stats.get("num_classes", 20)), "Emoji Classes"),
        ("📚", format_number(stats.get("vocabulary_size", 0) or 10_000), "Vocabulary Size"),
        ("🧠", get_model_size() if model_exists() else "—", "Model Size"),
    ]
    for col, (icon, val, label) in zip([c1, c2, c3, c4], cards):
        col.markdown(
            f'<div class="mc"><div class="mc-icon">{icon}</div>'
            f'<div class="mc-val">{val}</div>'
            f'<div class="mc-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Feature cards ────────────────────────────────────────
    f1, f2, f3 = st.columns(3)
    features = [
        ("⚡", "Lightning Fast", "Predictions in milliseconds using optimised Bidirectional LSTM with batch inference."),
        ("🎯", "High Accuracy", "Trained on 140K+ real-world tweet-emoji pairs across 20 distinct emoji categories."),
        ("📊", "Full Analytics", "Explore confidence scores, probability distributions, training curves, and dataset insights."),
    ]
    for col, (icon, title, desc) in zip([f1, f2, f3], features):
        col.markdown(
            f'<div class="gc" style="text-align:center;">'
            f'<div style="font-size:34px;margin-bottom:14px;">{icon}</div>'
            f'<div style="font-size:16px;font-weight:700;color:#f1f5f9;margin-bottom:8px;">{title}</div>'
            f'<div style="font-size:13px;color:#64748b;line-height:1.65;">{desc}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Architecture ─────────────────────────────────────────
    st.markdown(
        '<div class="sh"><div class="sh-title">Model Architecture</div>'
        '<div class="sh-sub">Bidirectional LSTM — layer by layer</div></div>',
        unsafe_allow_html=True,
    )
    arch_layers = [
        ("#6366f1", "Embedding", "128-dim word vectors"),
        ("#7c3aed", "SpatialDropout", "0.2 — regularise embeddings"),
        ("#9333ea", "BiLSTM × 128", "captures forward & backward context"),
        ("#c026d3", "Dropout", "0.3 — prevent overfit"),
        ("#db2777", "BiLSTM × 64", "deep feature extraction"),
        ("#e11d48", "Dense 128 ReLU", "fully connected + L2"),
        ("#f97316", "BatchNorm", "stabilise activations"),
        ("#eab308", "Dense 20 Softmax", "output probabilities"),
    ]
    cols = st.columns(4)
    for i, (color, name, desc) in enumerate(arch_layers):
        with cols[i % 4]:
            st.markdown(
                f'<div class="arch-node" style="border-top:3px solid {color};">'
                f'<div style="font-size:12px;font-weight:700;color:{color};margin-bottom:5px;">{name}</div>'
                f'<div style="font-size:10px;color:#475569;">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    cta1, cta2, _ = st.columns([1, 1, 3])
    if cta1.button("🤖 Try Prediction", use_container_width=True):
        st.session_state.nav = "🤖 Predict Emoji"
        st.rerun()
    if cta2.button("🧠 Train Model", use_container_width=True):
        st.session_state.nav = "🧠 Train Model"
        st.rerun()


# ─────────────────────────────────────────────────────────────
# ── PAGE: PREDICT EMOJI ──────────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_predict() -> None:
    st.markdown(
        '<div class="sh"><div class="sh-title">🤖 Predict Emoji</div>'
        '<div class="sh-sub">Type any text and get AI-powered emoji predictions with confidence scores</div></div>',
        unsafe_allow_html=True,
    )

    if not model_exists():
        st.info("⚠️ The model has not been trained yet. Go to **🧠 Train Model** to train it first.")
        return

    if not _try_load_model():
        return

    mapping_df = _cached_mapping()

    col_in, col_out = st.columns([1, 1], gap="large")

    # ── Input panel ──────────────────────────────────────────
    with col_in:
        st.markdown('<div class="gc">', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:15px;font-weight:600;color:#f1f5f9;margin-bottom:14px;">✍️ Enter Your Text</div>',
            unsafe_allow_html=True,
        )

        examples = [
            "I love spending time with my family ❤️",
            "Just had the most amazing meal ever",
            "Happy birthday to my best friend!",
            "I'm so tired and exhausted today",
            "This sunset view is absolutely breathtaking",
            "America is the greatest country in the world",
            "Can't stop laughing at this video",
            "Missing you so much right now",
            "The beach looks gorgeous today",
            "Feeling blessed and grateful",
        ]

        ex = st.selectbox(
            "💡 Example prompts",
            ["— Type your own text below —"] + examples,
            key="pred_example",
        )

        default_text = "" if ex.startswith("—") else ex
        user_text = st.text_area(
            "text",
            value=default_text,
            height=115,
            placeholder="e.g. I love spending time with my family",
            label_visibility="collapsed",
            key="pred_text",
        )

        top_k = st.slider("Top-K predictions", 1, 10, st.session_state.settings.get("top_k", 5))

        btn_col1, btn_col2 = st.columns(2)
        predict_clicked = btn_col1.button("⚡ Predict", use_container_width=True, key="do_predict")
        clear_clicked = btn_col2.button("🗑 Clear History", use_container_width=True, key="clear_hist")
        st.markdown("</div>", unsafe_allow_html=True)

    if clear_clicked:
        st.session_state.pred_history = []
        st.rerun()

    # ── Output panel ─────────────────────────────────────────
    with col_out:
        if predict_clicked:
            if not user_text.strip():
                st.warning("Please enter some text first.")
            else:
                from predict import predict_emoji

                with st.spinner("🔮 Predicting…"):
                    preds, elapsed_ms = predict_emoji(
                        user_text,
                        st.session_state.model,
                        st.session_state.tokenizer,
                        st.session_state.label_encoder,
                        mapping_df,
                        top_k=top_k,
                    )

                if preds:
                    top = preds[0]

                    # Save to history
                    st.session_state.pred_history.insert(
                        0,
                        {
                            "text": (user_text[:55] + "…") if len(user_text) > 55 else user_text,
                            "emoji": top["emoji"],
                            "confidence": top["confidence"],
                            "time": time.strftime("%H:%M:%S"),
                            "ms": elapsed_ms,
                        },
                    )

                    # ── Result card ──────────────────────────
                    st.markdown(
                        f'<div class="pred-card">'
                        f'<span class="pred-emoji">{top["emoji"]}</span>'
                        f'<div style="font-size:26px;font-weight:800;color:#f1f5f9;margin-bottom:8px;">Top Prediction</div>'
                        f'<div class="pred-conf">✓ {top["confidence"]:.1f}% Confidence</div>'
                        f'<div style="font-size:12px;color:#475569;margin-top:8px;">⏱ {elapsed_ms:.1f} ms</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # ── Probability bar chart ────────────────
                    st.markdown("<br>", unsafe_allow_html=True)
                    fig = go.Figure(
                        go.Bar(
                            x=[p["confidence"] for p in preds],
                            y=[f"{p['emoji']}  Label {p['label']}" for p in preds],
                            orientation="h",
                            marker=dict(
                                color=[p["confidence"] for p in preds],
                                colorscale=[[0, "#312e81"], [0.5, "#6366f1"], [1, "#c026d3"]],
                                showscale=False,
                            ),
                            text=[f"{p['confidence']:.1f}%" for p in preds],
                            textposition="outside",
                            textfont=dict(color="#94a3b8", size=11),
                        )
                    )
                    _theme(fig, "Prediction Probabilities")
                    fig.update_layout(height=260, yaxis=dict(autorange="reversed"))
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

                    # ── Top-K detail rows ────────────────────
                    st.markdown(
                        '<div style="font-size:14px;font-weight:600;color:#f1f5f9;margin:14px 0 10px;">📋 All Predictions</div>',
                        unsafe_allow_html=True,
                    )
                    for p in preds:
                        bar_w = min(int(p["confidence"]), 100)
                        st.markdown(
                            f'<div class="tk-row">'
                            f'<span style="font-size:30px;min-width:42px;text-align:center;">{p["emoji"]}</span>'
                            f'<div style="flex:1;">'
                            f'  <div style="display:flex;justify-content:space-between;margin-bottom:5px;">'
                            f'    <span style="font-size:13px;font-weight:600;color:#f1f5f9;">#{p["rank"]} Label {p["label"]}</span>'
                            f'    <span style="font-size:13px;color:#6366f1;font-weight:700;">{p["confidence"]:.2f}%</span>'
                            f'  </div>'
                            f'  <div style="background:rgba(255,255,255,0.06);border-radius:4px;height:4px;">'
                            f'    <div style="background:linear-gradient(90deg,#6366f1,#ec4899);'
                            f'height:4px;border-radius:4px;width:{bar_w}%;"></div>'
                            f'  </div>'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )

                    # Download result
                    dl_txt = (
                        f"EmojiSense AI Prediction\n"
                        f"{'─'*40}\n"
                        f"Input : {user_text}\n"
                        f"Emoji : {top['emoji']}\n"
                        f"Label : {top['label']}\n"
                        f"Conf  : {top['confidence']:.2f}%\n"
                        f"Time  : {elapsed_ms:.1f} ms\n"
                    )
                    st.download_button(
                        "⬇ Download Result",
                        data=dl_txt,
                        file_name="emoji_prediction.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

    # ── Prediction History ────────────────────────────────────
    if st.session_state.pred_history:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="sh"><div class="sh-title">📜 Prediction History</div>'
            '<div class="sh-sub">Your recent predictions this session</div></div>',
            unsafe_allow_html=True,
        )

        hist_df = pd.DataFrame(st.session_state.pred_history)
        dl_col, _ = st.columns([1, 4])
        dl_col.download_button(
            "⬇ Export CSV",
            data=hist_df.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

        for item in st.session_state.pred_history[:15]:
            st.markdown(
                f'<div class="hr-row" style="display:flex;align-items:center;justify-content:space-between;">'
                f'  <div style="display:flex;align-items:center;gap:12px;">'
                f'    <span style="font-size:28px;">{item["emoji"]}</span>'
                f'    <div>'
                f'      <div style="font-size:13px;color:#f1f5f9;font-weight:500;">{item["text"]}</div>'
                f'      <div style="font-size:11px;color:#475569;margin-top:2px;">'
                f'        ⏱ {item["ms"]:.1f}ms &nbsp;·&nbsp; {item["time"]}</div>'
                f'    </div>'
                f'  </div>'
                f'  <div style="text-align:right;">'
                f'    <div style="font-size:17px;font-weight:800;color:#6366f1;">{item["confidence"]:.1f}%</div>'
                f'    <div style="font-size:10px;color:#334155;">confidence</div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────
# ── PAGE: DASHBOARD ─────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_dashboard() -> None:
    st.markdown(
        '<div class="sh"><div class="sh-title">📊 Analytics Dashboard</div>'
        '<div class="sh-sub">Dataset & model statistics at a glance</div></div>',
        unsafe_allow_html=True,
    )

    stats = get_dataset_stats()
    mapping_df = _cached_mapping()

    try:
        df = _cached_train()
    except Exception as e:
        st.error(f"Cannot load training data: {e}")
        return

    # Fallback stats from raw data
    if not stats:
        wc = df["TEXT"].apply(lambda x: len(str(x).split()))
        stats = {
            "total_samples": len(df),
            "num_classes": df["Label"].nunique(),
            "vocabulary_size": 10_000,
            "avg_word_count": float(wc.mean()),
            "max_word_count": int(wc.max()),
            "min_word_count": int(wc.min()),
        }

    # ── KPI row ──────────────────────────────────────────────
    kpis = [
        ("📦", format_number(stats.get("total_samples", 0)), "Total Samples"),
        ("🎭", str(stats.get("num_classes", 20)), "Emoji Classes"),
        ("📚", format_number(stats.get("vocabulary_size", 0)), "Vocabulary Size"),
        ("📏", f"{stats.get('avg_word_count', 0):.1f}", "Avg Words / Tweet"),
        ("🔤", str(stats.get("max_word_count", 0)), "Max Tweet Length"),
    ]
    cols = st.columns(5)
    for col, (icon, val, label) in zip(cols, kpis):
        col.markdown(
            f'<div class="mc"><div class="mc-icon">{icon}</div>'
            f'<div class="mc-val">{val}</div>'
            f'<div class="mc-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Helper: map label → emoji ─────────────────────────────
    def _emoji(lbl):
        row = mapping_df[mapping_df["number"] == int(lbl)]
        return row["emoticons"].values[0] if not row.empty else "❓"

    label_counts = df["Label"].value_counts().reset_index()
    label_counts.columns = ["label", "count"]
    label_counts = label_counts.sort_values("label").reset_index(drop=True)
    label_counts["emoji"] = label_counts["label"].apply(_emoji)
    label_counts["display"] = label_counts["emoji"] + " " + label_counts["label"].astype(str)

    cl, cr = st.columns(2, gap="large")

    # ── Bar chart — class distribution ───────────────────────
    with cl:
        fig = go.Figure(
            go.Bar(
                x=label_counts["display"],
                y=label_counts["count"],
                marker=dict(
                    color=label_counts["count"],
                    colorscale=[[0, "#312e81"], [0.5, "#6366f1"], [1, "#c7d2fe"]],
                    showscale=False,
                ),
                text=label_counts["count"].apply(format_number),
                textposition="outside",
                textfont=dict(color="#94a3b8", size=10),
            )
        )
        _theme(fig, "Emoji Class Distribution")
        fig.update_layout(height=370, xaxis_tickangle=-40)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Donut chart ──────────────────────────────────────────
    with cr:
        fig2 = go.Figure(
            go.Pie(
                labels=label_counts["display"],
                values=label_counts["count"],
                hole=0.52,
                textinfo="percent",
                textfont=dict(size=10, color="white"),
                marker=dict(colors=px.colors.qualitative.Pastel,
                            line=dict(color="rgba(0,0,0,0.2)", width=1)),
            )
        )
        _theme(fig2, "Class Share (%)")
        fig2.update_layout(height=370, showlegend=True,
                           legend=dict(font=dict(size=9), orientation="v"))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Histograms ───────────────────────────────────────────
    cl2, cr2 = st.columns(2, gap="large")
    word_counts = df["TEXT"].apply(lambda x: len(str(x).split()))
    char_counts = df["TEXT"].apply(lambda x: len(str(x)))

    with cl2:
        fig3 = go.Figure(
            go.Histogram(x=word_counts, nbinsx=35,
                         marker=dict(color="rgba(99,102,241,0.72)",
                                     line=dict(color="#6366f1", width=0.6)))
        )
        _theme(fig3, "Word Count Distribution")
        fig3.update_xaxes(title_text="Words per Tweet")
        fig3.update_yaxes(title_text="Frequency")
        fig3.update_layout(height=300)
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    with cr2:
        fig4 = go.Figure(
            go.Histogram(x=char_counts, nbinsx=35,
                         marker=dict(color="rgba(236,72,153,0.68)",
                                     line=dict(color="#ec4899", width=0.6)))
        )
        _theme(fig4, "Character Count Distribution")
        fig4.update_xaxes(title_text="Characters per Tweet")
        fig4.update_yaxes(title_text="Frequency")
        fig4.update_layout(height=300)
        st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})


# ─────────────────────────────────────────────────────────────
# ── PAGE: DATASET EXPLORER ───────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_dataset() -> None:
    st.markdown(
        '<div class="sh"><div class="sh-title">📂 Dataset Explorer</div>'
        '<div class="sh-sub">Browse, search, filter, and visualise the training & test data</div></div>',
        unsafe_allow_html=True,
    )

    try:
        mapping_df = _cached_mapping()
        train_df   = _cached_train()
        test_df    = _cached_test()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return

    def _emoji(lbl):
        row = mapping_df[mapping_df["number"] == int(lbl)]
        return row["emoticons"].values[0] if not row.empty else "❓"

    tab_train, tab_test, tab_map = st.tabs(
        ["🎯 Training Data", "🔍 Test Data", "🗺 Emoji Mapping"]
    )

    # ── Tab 1: Training Data ─────────────────────────────────
    with tab_train:
        c1, c2, c3 = st.columns(3)
        c1.metric("Samples", f"{len(train_df):,}")
        c2.metric("Emoji Classes", train_df["Label"].nunique())
        c3.metric("Avg Words", f"{train_df['TEXT'].apply(lambda x: len(str(x).split())).mean():.1f}")

        st.markdown("<br>", unsafe_allow_html=True)

        # Build display copy
        display = train_df.copy()
        display["Emoji"] = display["Label"].apply(_emoji)
        display = display[["Emoji", "Label", "TEXT"]].rename(columns={"TEXT": "Tweet"})

        # Filters
        fc1, fc2, fc3 = st.columns([3, 2, 1])
        search = fc1.text_input("🔍 Search tweet text", placeholder="keyword…", key="ds_search")
        label_opts = ["All"] + sorted([str(x) for x in train_df["Label"].unique()])
        sel_label = fc2.selectbox("Filter label", label_opts, key="ds_label")
        per_page = fc3.selectbox("Rows", [25, 50, 100, 200], key="ds_rows")

        filtered = display.copy()
        if search:
            filtered = filtered[filtered["Tweet"].str.contains(search, case=False, na=False)]
        if sel_label != "All":
            filtered = filtered[filtered["Label"] == int(sel_label)]

        st.markdown(
            f'<div style="font-size:12px;color:#475569;margin-bottom:8px;">'
            f'Showing {min(per_page, len(filtered)):,} of {len(filtered):,} results</div>',
            unsafe_allow_html=True,
        )

        st.dataframe(
            filtered.head(per_page).reset_index(drop=True),
            use_container_width=True,
            height=440,
            column_config={
                "Emoji":  st.column_config.TextColumn("Emoji",  width="small"),
                "Label":  st.column_config.NumberColumn("Label", width="small"),
                "Tweet":  st.column_config.TextColumn("Tweet",  width="large"),
            },
        )

        # Word Cloud
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:16px;font-weight:700;color:#f1f5f9;margin-bottom:12px;">☁️ Word Cloud</div>',
            unsafe_allow_html=True,
        )

        wc_opts = ["All Classes"] + [f"{_emoji(l)}  Label {l}" for l in sorted(train_df["Label"].unique())]
        wc_sel  = st.selectbox("Class for word cloud", wc_opts, key="wc_sel")

        if _WC_OK:
            try:
                if wc_sel == "All Classes":
                    wc_text = " ".join(train_df["TEXT"].dropna().astype(str).tolist())
                else:
                    lbl_id = int(wc_sel.split("Label ")[-1])
                    wc_text = " ".join(
                        train_df[train_df["Label"] == lbl_id]["TEXT"].dropna().astype(str).tolist()
                    )

                wc = WordCloud(
                    width=960, height=360,
                    background_color=None, mode="RGBA",
                    colormap="cool", max_words=150,
                    prefer_horizontal=0.9, min_font_size=9, max_font_size=90,
                ).generate(wc_text)

                fig_wc, ax = plt.subplots(figsize=(11, 4))
                fig_wc.patch.set_alpha(0)
                ax.set_facecolor("none")
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig_wc, use_container_width=True)
                plt.close(fig_wc)
            except Exception as e:
                st.warning(f"Could not generate word cloud: {e}")
        else:
            st.info("Install `wordcloud` to enable word clouds: `pip install wordcloud`")

    # ── Tab 2: Test Data ─────────────────────────────────────
    with tab_test:
        c1, c2 = st.columns(2)
        c1.metric("Test Samples", f"{len(test_df):,}")
        c2.metric("Columns", len(test_df.columns))

        ts = test_df.copy()
        ts_search = st.text_input("🔍 Search test tweets", placeholder="keyword…", key="ts_search")
        if ts_search:
            ts = ts[ts["TEXT"].str.contains(ts_search, case=False, na=False)]

        st.dataframe(
            ts.head(100).reset_index(drop=True),
            use_container_width=True,
            height=440,
        )

    # ── Tab 3: Mapping ────────────────────────────────────────
    with tab_map:
        st.markdown("### 🗺 Label → Emoji Mapping")

        label_counts_s = train_df["Label"].value_counts()
        enh = mapping_df.copy()
        enh["train_count"] = enh["number"].apply(lambda x: int(label_counts_s.get(x, 0)))
        st.dataframe(
            enh,
            use_container_width=True,
            column_config={
                "emoticons": st.column_config.TextColumn("Emoji", width="small"),
                "number": st.column_config.NumberColumn("Label ID", width="small"),
                "train_count": st.column_config.ProgressColumn(
                    "Training Samples",
                    min_value=0,
                    max_value=int(label_counts_s.max()) if len(label_counts_s) else 1,
                ),
            },
        )

        st.markdown("<br>### 🎭 Emoji Gallery")
        gallery_cols = st.columns(10)
        for i, (_, row) in enumerate(mapping_df.iterrows()):
            cnt = int(label_counts_s.get(row["number"], 0))
            with gallery_cols[i % 10]:
                st.markdown(
                    f'<div style="text-align:center;padding:10px 2px;'
                    f'background:rgba(255,255,255,0.03);border-radius:8px;margin-bottom:6px;">'
                    f'<div style="font-size:26px;">{row["emoticons"]}</div>'
                    f'<div style="font-size:9px;color:#475569;margin-top:3px;">{format_number(cnt)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


# ─────────────────────────────────────────────────────────────
# ── PAGE: MODEL PERFORMANCE ──────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_performance() -> None:
    st.markdown(
        '<div class="sh"><div class="sh-title">📈 Model Performance</div>'
        '<div class="sh-sub">Training curves, accuracy, loss, and model information</div></div>',
        unsafe_allow_html=True,
    )

    if not model_exists():
        st.info("ℹ️ Train the model first to see performance metrics.")
        return

    progress = get_training_progress()
    status   = progress.get("status", "idle")
    history  = progress.get("history", {})

    if status not in ("done", "training") or not history:
        st.info("No training history found. Train (or retrain) the model to populate metrics.")
        return

    acc     = history.get("accuracy",     [])
    val_acc = history.get("val_accuracy", [])
    loss    = history.get("loss",         [])
    val_loss= history.get("val_loss",     [])
    epochs  = list(range(1, len(acc) + 1))

    if not epochs:
        st.info("Training history is empty.")
        return

    # ── Summary KPIs ─────────────────────────────────────────
    best_ta  = max(acc)     * 100 if acc     else 0
    best_va  = max(val_acc) * 100 if val_acc else 0
    best_tl  = min(loss)          if loss    else 0
    best_vl  = min(val_loss)      if val_loss else 0

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("🎯", f"{best_ta:.2f}%", "Best Train Accuracy"),
        ("✅", f"{best_va:.2f}%", "Best Val Accuracy"),
        ("📉", f"{best_tl:.4f}", "Best Train Loss"),
        ("📊", str(len(epochs)), "Epochs Trained"),
    ]
    for col, (icon, val, label) in zip([k1, k2, k3, k4], kpis):
        col.markdown(
            f'<div class="mc"><div class="mc-icon">{icon}</div>'
            f'<div class="mc-val">{val}</div>'
            f'<div class="mc-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Accuracy curve ────────────────────────────────────────
    cl, cr = st.columns(2, gap="large")
    with cl:
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(
            x=epochs, y=[a * 100 for a in acc],
            name="Train",
            line=dict(color="#6366f1", width=2.8),
            mode="lines+markers",
            marker=dict(size=5),
            fill="tozeroy", fillcolor="rgba(99,102,241,0.07)",
        ))
        if val_acc:
            fig_acc.add_trace(go.Scatter(
                x=epochs, y=[a * 100 for a in val_acc],
                name="Validation",
                line=dict(color="#ec4899", width=2.8, dash="dot"),
                mode="lines+markers",
                marker=dict(size=5, symbol="diamond"),
            ))
        _theme(fig_acc, "Accuracy Over Epochs")
        fig_acc.update_yaxes(title_text="Accuracy (%)", ticksuffix="%")
        fig_acc.update_xaxes(title_text="Epoch")
        fig_acc.update_layout(height=360)
        st.plotly_chart(fig_acc, use_container_width=True, config={"displayModeBar": False})

    # ── Loss curve ────────────────────────────────────────────
    with cr:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(
            x=epochs, y=loss,
            name="Train",
            line=dict(color="#f59e0b", width=2.8),
            mode="lines+markers",
            marker=dict(size=5),
            fill="tozeroy", fillcolor="rgba(245,158,11,0.07)",
        ))
        if val_loss:
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=val_loss,
                name="Validation",
                line=dict(color="#ef4444", width=2.8, dash="dot"),
                mode="lines+markers",
                marker=dict(size=5, symbol="diamond"),
            ))
        _theme(fig_loss, "Loss Over Epochs")
        fig_loss.update_yaxes(title_text="Loss")
        fig_loss.update_xaxes(title_text="Epoch")
        fig_loss.update_layout(height=360)
        st.plotly_chart(fig_loss, use_container_width=True, config={"displayModeBar": False})

    # ── History table + download ──────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    hist_df = pd.DataFrame({
        "Epoch":        epochs,
        "Train Acc %":  [round(a * 100, 3) for a in acc],
        "Val Acc %":    [round(a * 100, 3) for a in val_acc] if val_acc else [0] * len(epochs),
        "Train Loss":   [round(l, 5) for l in loss],
        "Val Loss":     [round(l, 5) for l in val_loss] if val_loss else [0] * len(epochs),
    })

    dl_c, _ = st.columns([1, 4])
    dl_c.download_button(
        "⬇ Export Training History",
        data=hist_df.to_csv(index=False),
        file_name="training_history.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.dataframe(hist_df, use_container_width=True, height=280)

    # ── Model info box ────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="gc">', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:17px;font-weight:700;color:#f1f5f9;margin-bottom:16px;">🧠 Model Information</div>',
        unsafe_allow_html=True,
    )
    info_rows = [
        ("Architecture", "Bidirectional LSTM"),
        ("Input Length", "50 tokens"),
        ("Vocabulary",   "10,001 words"),
        ("Output",       "20-class Softmax"),
        ("Model File",   "models/emoji_model.keras"),
        ("File Size",    get_model_size()),
        ("Last Saved",   get_model_modified_time()),
    ]
    for label, val in info_rows:
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;padding:8px 0;'
            f'border-bottom:1px solid rgba(255,255,255,0.05);">'
            f'<span style="font-size:13px;color:#64748b;">{label}</span>'
            f'<span style="font-size:13px;color:#f1f5f9;font-weight:600;">{val}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Download model ────────────────────────────────────────
    model_path = "models/emoji_model.keras"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model_bytes = f.read()
        st.download_button(
            "⬇ Download emoji_model.keras",
            data=model_bytes,
            file_name="emoji_model.keras",
            mime="application/octet-stream",
        )


# ─────────────────────────────────────────────────────────────
# ── PAGE: TRAIN MODEL ────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_train() -> None:
    st.markdown(
        '<div class="sh"><div class="sh-title">🧠 Train Model</div>'
        '<div class="sh-sub">Configure hyperparameters and launch the LSTM training pipeline</div></div>',
        unsafe_allow_html=True,
    )

    import train as train_mod

    progress = get_training_progress()
    status   = progress.get("status", "idle")

    col_cfg, col_stat = st.columns([1, 1], gap="large")

    # ── Config panel ──────────────────────────────────────────
    with col_cfg:
        st.markdown('<div class="gc">', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:15px;font-weight:700;color:#f1f5f9;margin-bottom:18px;">⚙️ Hyperparameters</div>',
            unsafe_allow_html=True,
        )
        epochs      = st.slider("Epochs",         5,  50, st.session_state.settings.get("epochs", 30),         key="tr_ep")
        batch_size  = st.selectbox("Batch Size",  [32, 64, 128, 256],
                                   index=[32,64,128,256].index(st.session_state.settings.get("batch_size",64)), key="tr_bs")
        embed_dim   = st.selectbox("Embedding Dim",[64,128,256],
                                   index=[64,128,256].index(st.session_state.settings.get("embedding_dim",128)), key="tr_ed")
        lstm_units  = st.selectbox("LSTM Units",  [64,128,256],
                                   index=[64,128,256].index(st.session_state.settings.get("lstm_units",128)),   key="tr_lu")
        dropout     = st.slider("Dropout",  0.1, 0.5, st.session_state.settings.get("dropout_rate", 0.3), step=0.05, key="tr_do")
        vocab_size  = st.select_slider("Vocab Size", [5_000,8_000,10_000,15_000,20_000],
                                       value=st.session_state.settings.get("vocab_size",10_000),            key="tr_vs")
        st.markdown("</div>", unsafe_allow_html=True)

        # Dataset file checks
        st.markdown('<div class="gc">', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:15px;font-weight:700;color:#f1f5f9;margin-bottom:12px;">📂 Dataset Files</div>',
            unsafe_allow_html=True,
        )
        files = [
            ("dataset/Train.csv",   "Train.csv"),
            ("dataset/Test.csv",    "Test.csv"),
            ("dataset/Mapping.csv", "Mapping.csv"),
        ]
        all_ok = True
        for path, name in files:
            ok = os.path.exists(path)
            if not ok:
                all_ok = False
            icon  = "✅" if ok else "❌"
            color = "#4ade80" if ok else "#f87171"
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:7px;">'
                f'<span style="font-size:16px;">{icon}</span>'
                f'<span style="font-size:13px;color:{color};">{name}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Status panel ─────────────────────────────────────────
    with col_stat:
        if status == "training":
            epoch = progress.get("epoch", 0)
            total = progress.get("total_epochs", epochs)
            pct   = epoch / max(total, 1)
            elapsed = progress.get("elapsed_seconds", 0)
            m, s = divmod(int(elapsed), 60)

            st.markdown(
                f'<div class="gc" style="border-color:rgba(99,102,241,0.4);text-align:center;">'
                f'<div style="font-size:15px;font-weight:700;color:#f1f5f9;margin-bottom:18px;">'
                f'🔄 Training in Progress…</div>'
                f'<div class="ep-badge pulse">{epoch}</div>'
                f'<div style="font-size:13px;color:#64748b;margin-bottom:16px;">Epoch {epoch} / {total}</div>',
                unsafe_allow_html=True,
            )
            st.progress(pct)
            st.markdown(
                f'<div style="font-size:12px;color:#475569;margin:10px 0 16px;">⏱ Elapsed: {m}m {s}s</div></div>',
                unsafe_allow_html=True,
            )

            mc1, mc2 = st.columns(2)
            mc1.metric("Train Acc",  f"{progress.get('accuracy',0)*100:.2f}%")
            mc2.metric("Val Acc",    f"{progress.get('val_accuracy',0)*100:.2f}%")
            mc3, mc4 = st.columns(2)
            mc3.metric("Train Loss", f"{progress.get('loss',0):.4f}")
            mc4.metric("Val Loss",   f"{progress.get('val_loss',0):.4f}")

            # Auto-refresh
            time.sleep(3)
            st.rerun()

        elif status == "done":
            final_va = progress.get("val_accuracy", 0) * 100
            st.markdown(
                f'<div class="gc" style="border-color:rgba(34,197,94,0.4);text-align:center;padding:36px 24px;">'
                f'<div style="font-size:52px;margin-bottom:14px;">🎉</div>'
                f'<div style="font-size:20px;font-weight:800;color:#4ade80;margin-bottom:8px;">Training Complete!</div>'
                f'<div style="font-size:38px;font-weight:900;color:#f1f5f9;">{final_va:.2f}%</div>'
                f'<div style="font-size:13px;color:#475569;margin-bottom:16px;">Best Validation Accuracy</div>'
                f'<span class="sb sb-green">● Model Saved</span></div>',
                unsafe_allow_html=True,
            )
            if model_exists():
                with open("models/emoji_model.keras", "rb") as f:
                    st.download_button(
                        "⬇ Download Model",
                        data=f.read(),
                        file_name="emoji_model.keras",
                        mime="application/octet-stream",
                        use_container_width=True,
                    )

        elif status == "error":
            st.markdown(
                f'<div class="gc" style="border-color:rgba(239,68,68,0.4);">'
                f'<div style="font-size:16px;font-weight:700;color:#f87171;margin-bottom:10px;">❌ Training Error</div>'
                f'<div style="font-size:12px;color:#94a3b8;font-family:monospace;">'
                f'{progress.get("error","Unknown error")}</div></div>',
                unsafe_allow_html=True,
            )

        else:
            # Idle
            st.markdown(
                '<div class="gc" style="text-align:center;padding:40px 24px;">'
                '<div class="float" style="font-size:52px;margin-bottom:18px;">🧠</div>'
                '<div style="font-size:18px;font-weight:700;color:#f1f5f9;margin-bottom:8px;">'
                'Ready to Train</div>'
                '<div style="font-size:13px;color:#64748b;line-height:1.65;">'
                'Set hyperparameters on the left, then click<br><strong>Start Training</strong> below.</div></div>',
                unsafe_allow_html=True,
            )

    # ── Action buttons ────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    can_train = status not in ("training", "loading") and all_ok

    btn1, btn2, _ = st.columns([1, 1, 3])

    if btn1.button(
        "🚀 Start Training" if not model_exists() else "🔄 Retrain Model",
        disabled=not can_train,
        use_container_width=True,
        key="btn_start_train",
    ):
        # Push settings into train.CONFIG
        train_mod.CONFIG.update({
            "EPOCHS":        epochs,
            "BATCH_SIZE":    batch_size,
            "EMBEDDING_DIM": embed_dim,
            "LSTM_UNITS":    lstm_units,
            "DROPOUT_RATE":  dropout,
            "VOCAB_SIZE":    vocab_size,
        })
        _clear_model_cache()
        train_mod.train_in_background()
        st.session_state.settings.update({
            "epochs": epochs, "batch_size": batch_size,
            "embedding_dim": embed_dim, "lstm_units": lstm_units,
            "dropout_rate": dropout, "vocab_size": vocab_size,
        })
        st.rerun()

    if btn2.button("🗑 Delete Model", use_container_width=True, key="btn_del_model",
                   disabled=(not model_exists())):
        for fp in ["models/emoji_model.keras", "models/tokenizer.pkl",
                   "models/label_encoder.pkl", "models/training_progress.json",
                   "models/dataset_stats.json"]:
            if os.path.exists(fp):
                os.remove(fp)
        _clear_model_cache()
        st.success("Model files deleted.")
        st.rerun()

    # ── Live training charts (visible while training or after) ─
    if status in ("training", "done"):
        history = progress.get("history", {})
        acc     = history.get("accuracy",     [])
        val_acc = history.get("val_accuracy", [])
        loss    = history.get("loss",         [])
        val_loss= history.get("val_loss",     [])
        ep      = list(range(1, len(acc) + 1))

        if ep:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                '<div style="font-size:17px;font-weight:700;color:#f1f5f9;margin-bottom:16px;">📈 Live Training Charts</div>',
                unsafe_allow_html=True,
            )

            lc, rc = st.columns(2, gap="large")
            with lc:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=ep, y=[a*100 for a in acc],
                                         name="Train", line=dict(color="#6366f1", width=2.5)))
                if val_acc:
                    fig.add_trace(go.Scatter(x=ep, y=[a*100 for a in val_acc],
                                             name="Validation", line=dict(color="#ec4899", width=2.5, dash="dot")))
                _theme(fig, "Accuracy")
                fig.update_layout(height=280)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            with rc:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=ep, y=loss,
                                          name="Train", line=dict(color="#f59e0b", width=2.5)))
                if val_loss:
                    fig2.add_trace(go.Scatter(x=ep, y=val_loss,
                                              name="Validation", line=dict(color="#ef4444", width=2.5, dash="dot")))
                _theme(fig2, "Loss")
                fig2.update_layout(height=280)
                st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

            # Epoch log table
            log_rows = []
            for i, row in enumerate(zip(acc, val_acc, loss, val_loss), start=1):
                a, va, l, vl = row
                log_rows.append({
                    "Epoch": i,
                    "Train Acc %": f"{a*100:.3f}",
                    "Val Acc %":   f"{va*100:.3f}",
                    "Train Loss":  f"{l:.5f}",
                    "Val Loss":    f"{vl:.5f}",
                })
            if log_rows:
                st.dataframe(pd.DataFrame(log_rows), use_container_width=True, height=220)


# ─────────────────────────────────────────────────────────────
# ── PAGE: SETTINGS ───────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_settings() -> None:
    st.markdown(
        '<div class="sh"><div class="sh-title">⚙ Settings</div>'
        '<div class="sh-sub">Configure application, model, and training preferences</div></div>',
        unsafe_allow_html=True,
    )

    s = st.session_state.settings

    cl, cr = st.columns(2, gap="large")

    with cl:
        st.markdown('<div class="gc">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:15px;font-weight:700;color:#f1f5f9;margin-bottom:16px;">🤖 Prediction</div>', unsafe_allow_html=True)
        top_k   = st.slider("Default Top-K", 1, 10, s.get("top_k", 5), key="s_topk")
        max_len = st.slider("Max Sequence Length", 20, 200, s.get("max_len", 50), key="s_maxlen")
        vocab   = st.select_slider("Vocabulary Size", [5_000, 8_000, 10_000, 15_000, 20_000],
                                   value=s.get("vocab_size", 10_000), key="s_vocab")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="gc">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:15px;font-weight:700;color:#f1f5f9;margin-bottom:16px;">📂 File Paths</div>', unsafe_allow_html=True)
        st.text_input("Train CSV", "dataset/Train.csv",   key="s_train")
        st.text_input("Test CSV",  "dataset/Test.csv",    key="s_test")
        st.text_input("Mapping",   "dataset/Mapping.csv", key="s_map")
        st.markdown("</div>", unsafe_allow_html=True)

    with cr:
        st.markdown('<div class="gc">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:15px;font-weight:700;color:#f1f5f9;margin-bottom:16px;">🏋️ Training Defaults</div>', unsafe_allow_html=True)
        epochs   = st.slider("Epochs",   5, 50, s.get("epochs", 30),    key="s_ep")
        batch    = st.selectbox("Batch Size", [32,64,128,256],
                                index=[32,64,128,256].index(s.get("batch_size",64)), key="s_bs")
        embed_d  = st.selectbox("Embedding Dim", [64,128,256],
                                index=[64,128,256].index(s.get("embedding_dim",128)), key="s_ed")
        lstm_u   = st.selectbox("LSTM Units", [64,128,256],
                                index=[64,128,256].index(s.get("lstm_units",128)),   key="s_lu")
        drop     = st.slider("Dropout", 0.1, 0.5, s.get("dropout_rate",0.3), step=0.05, key="s_dr")
        st.markdown("</div>", unsafe_allow_html=True)

        # System info
        st.markdown('<div class="gc">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:15px;font-weight:700;color:#f1f5f9;margin-bottom:14px;">💻 System Info</div>', unsafe_allow_html=True)
        try:
            import tensorflow as tf
            tf_ver = tf.__version__
        except Exception:
            tf_ver = "Not installed"

        sys_info = [
            ("Python",     sys.version.split()[0]),
            ("TensorFlow", tf_ver),
            ("Streamlit",  st.__version__),
            ("Platform",   sys.platform),
            ("Model",      "✅ Ready" if model_exists() else "❌ Not Trained"),
            ("Model Size", get_model_size()),
        ]
        for k, v in sys_info:
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;padding:7px 0;'
                f'border-bottom:1px solid rgba(255,255,255,0.04);">'
                f'<span style="font-size:12px;color:#64748b;">{k}</span>'
                f'<span style="font-size:12px;color:#f1f5f9;font-weight:600;">{v}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("💾 Save Settings", key="save_settings"):
        st.session_state.settings.update({
            "top_k": top_k, "max_len": max_len, "vocab_size": vocab,
            "epochs": epochs, "batch_size": batch,
            "embedding_dim": embed_d, "lstm_units": lstm_u,
            "dropout_rate": drop,
        })
        st.success("✅ Settings saved.")


# ─────────────────────────────────────────────────────────────
# ── PAGE: ABOUT ──────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
def _page_about() -> None:
    st.markdown(
        """
<div class="hero">
  <div class="hero-badge">🤖 EmojiSense AI</div>
  <div class="hero-title">Built with Deep Learning</div>
  <div class="hero-sub">
    EmojiSense AI uses a Bidirectional LSTM neural network to predict
    contextually appropriate emojis from natural language text,
    trained on real-world social-media data.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    about_cards = [
        ("🧠", "Architecture", [
            "Bidirectional LSTM × 2",
            "Embedding (128-dim)",
            "SpatialDropout1D",
            "Batch Normalisation",
            "Dense + Softmax (20)",
        ]),
        ("📊", "Dataset", [
            "Twitter Emoji Dataset",
            "140K+ Training Samples",
            "20 Emoji Categories",
            "Train / Test Split",
            "Full Text Preprocessing",
        ]),
        ("⚡", "Technology", [
            "TensorFlow 2 / Keras",
            "Streamlit",
            "Plotly Interactive Charts",
            "Scikit-learn",
            "NLTK / WordCloud",
        ]),
    ]
    for col, (icon, title, items) in zip([c1, c2, c3], about_cards):
        col.markdown(
            f'<div class="gc"><div style="font-size:30px;margin-bottom:12px;">{icon}</div>'
            f'<div style="font-size:16px;font-weight:700;color:#f1f5f9;margin-bottom:10px;">{title}</div>'
            f'<ul style="font-size:13px;color:#64748b;line-height:2.1;padding-left:16px;">'
            + "".join(f"<li>{i}</li>" for i in items)
            + "</ul></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # How it works
    st.markdown(
        '<div class="sh"><div class="sh-title">🔬 How It Works</div></div>',
        unsafe_allow_html=True,
    )
    steps = [
        ("1️⃣", "Input",        "User types natural language text"),
        ("2️⃣", "Preprocess",   "Lowercase · remove URLs · tokenise · pad"),
        ("3️⃣", "BiLSTM",       "Capture bidirectional context & features"),
        ("4️⃣", "Softmax",      "Compute 20-class probability distribution"),
        ("5️⃣", "Top-K Output", "Return ranked emojis with confidence scores"),
    ]
    sc = st.columns(5)
    for col, (num, title, desc) in zip(sc, steps):
        col.markdown(
            f'<div style="background:rgba(99,102,241,0.07);border:1px solid rgba(99,102,241,0.2);'
            f'border-radius:12px;padding:18px 10px;text-align:center;">'
            f'<div style="font-size:26px;margin-bottom:8px;">{num}</div>'
            f'<div style="font-size:13px;font-weight:700;color:#a5b4fc;margin-bottom:5px;">{title}</div>'
            f'<div style="font-size:11px;color:#475569;line-height:1.5;">{desc}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Credits / footer
    st.markdown(
        """
<div style="text-align:center; padding:32px 0;
            background:rgba(255,255,255,0.02); border-radius:16px;
            border:1px solid rgba(255,255,255,0.05);">
  <div style="font-size:40px; margin-bottom:10px;">🤖</div>
  <div style="font-size:20px;font-weight:800;
              background:linear-gradient(135deg,#6366f1,#a5b4fc);
              -webkit-background-clip:text;-webkit-text-fill-color:transparent;
              background-clip:text;">EmojiSense AI</div>
  <div style="font-size:13px;color:#334155;margin-top:6px;">
    Production-ready Emoji Prediction · Powered by Bidirectional LSTM · Built with Streamlit
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# AUTO-INITIALISE
# ─────────────────────────────────────────────────────────────
def _auto_init() -> None:
    """Called every rerun. Loads model if it exists and hasn't been loaded yet."""
    if model_exists() and not st.session_state.model_loaded:
        _try_load_model()


# ─────────────────────────────────────────────────────────────
# MAIN ROUTER
# ─────────────────────────────────────────────────────────────
def main() -> None:
    _auto_init()
    page = _sidebar()

    if "🏠 Home" in page:
        _page_home()
    elif "🤖 Predict" in page:
        _page_predict()
    elif "📊 Dashboard" in page:
        _page_dashboard()
    elif "📂 Dataset" in page:
        _page_dataset()
    elif "📈 Model Performance" in page:
        _page_performance()
    elif "🧠 Train" in page:
        _page_train()
    elif "⚙ Settings" in page:
        _page_settings()
    elif "ℹ About" in page:
        _page_about()


if __name__ == "__main__":
    main()
