"""Streamlit web application for the Automatic Question Answering System.

Premium local AI Document QA Dashboard with a futuristic neon interface featuring:
- Top navigation bar (Logo, Home, Features, Analytics, Pricing, Login)
- Animated purple-blue gradient background with glassmorphism & Dark/Light themes
- Collapsible Left Sidebar with live status indicator, retriever/embedding/reranker
  controls, chunk size & overlap sliders, and Advanced Settings accordion
- Split hero with a glowing assistant mascot and the welcome message “Your AI Assistant is Here”
- Mic-enabled rounded chat bar, prompt input, animated Send button, and drag-and-drop documents
  multi-file PDF/TXT uploader with Uploaded Document Preview
- Dynamic suggested questions generated from uploaded documents
- Highlighted answer card with page/chunk citations, confidence bar, retrieved
  chunks visualization, Copy / Download / Regenerate actions, and searchable history
- AI Intelligence Panel & Session Analytics Dashboard

Usage (from qa-system/):
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
import wave
from uuid import uuid4
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Ensure qa-system/ is importable even if launched from the parent folder.
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.chunker import TextChunk, chunk_documents
from src.config import DEFAULT_CONFIG, setup_logging
from src.loader import DocumentPage, load_document
from src.pipeline import PipelineResult, QAPipeline
from src.reader import QAReader
from src.retriever import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    TFIDFRetriever,
)

setup_logging()

RETRIEVER_LABELS: dict[str, str] = {
    "Hybrid (BM25 + Dense RRF)": "hybrid",
    "BM25 (Lexical)": "bm25",
    "Dense (Semantic)": "dense",
    "TF-IDF (Baseline)": "tfidf",
}

DENSE_MODELS: tuple[str, ...] = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
)


def _build_theme_css(dark_mode: bool) -> str:
    """Return responsive neon-dashboard CSS for either Light or Dark theme."""
    if dark_mode:
        bg_gradient = (
            "radial-gradient(circle at 12% 15%, rgba(99, 102, 241, 0.20) 0%, transparent 42%),"
            "radial-gradient(circle at 88% 18%, rgba(168, 85, 247, 0.16) 0%, transparent 44%),"
            "radial-gradient(circle at 50% 85%, rgba(56, 189, 248, 0.13) 0%, transparent 48%),"
            "linear-gradient(135deg, #050819 0%, #0c0d2c 48%, #071329 100%)"
        )
        text_primary = "#eef2ff"
        text_muted = "#c7d2fe"
        glass_bg = "rgba(22, 27, 58, 0.78)"
        glass_strong = "rgba(26, 32, 68, 0.90)"
        sidebar_bg = "rgba(15, 20, 46, 0.88)"
        border_col = "rgba(129, 140, 248, 0.28)"
        input_bg = "#171d42"
        passage_bg = "rgba(15, 23, 42, 0.85)"
        hero_grad = "linear-gradient(135deg, #ffffff 0%, #a5b4fc 52%, #e879f9 100%)"
    else:
        bg_gradient = (
            "radial-gradient(circle at 12% 15%, rgba(99, 102, 241, 0.24) 0%, transparent 42%),"
            "radial-gradient(circle at 88% 18%, rgba(168, 85, 247, 0.22) 0%, transparent 44%),"
            "radial-gradient(circle at 50% 85%, rgba(56, 189, 248, 0.16) 0%, transparent 48%),"
            "linear-gradient(135deg, #eef2ff 0%, #f3e8ff 48%, #e0f2fe 100%)"
        )
        text_primary = "#1e1b4b"
        text_muted = "#4338ca"
        glass_bg = "rgba(255, 255, 255, 0.80)"
        glass_strong = "rgba(255, 255, 255, 0.92)"
        sidebar_bg = "rgba(255, 255, 255, 0.86)"
        border_col = "rgba(99, 102, 241, 0.22)"
        input_bg = "#ffffff"
        passage_bg = "rgba(248, 250, 255, 0.94)"
        hero_grad = "linear-gradient(135deg, #1e1b4b 0%, #4338ca 52%, #7e22ce 100%)"

    return f"""
<style>
@keyframes gradientPulse {{
    0% {{ background-position: 0% 50%; }}
    50% {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}
@keyframes floatOrb {{
    0%, 100% {{ transform: translateY(0px) scale(1); box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35); }}
    50% {{ transform: translateY(-5px) scale(1.04); box-shadow: 0 14px 32px rgba(168, 85, 247, 0.45); }}
}}
@keyframes statusPing {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.45; transform: scale(1.25); }}
}}
@keyframes orbHalo {{
    0%, 100% {{ transform: scale(0.92); opacity: 0.42; }}
    50% {{ transform: scale(1.12); opacity: 0.9; }}
}}
@keyframes orbOrbit {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
@keyframes sendGlow {{
    0%, 100% {{ box-shadow: 0 6px 18px rgba(79, 70, 229, 0.32); }}
    50% {{ box-shadow: 0 8px 26px rgba(34, 211, 238, 0.34), 0 0 18px rgba(168, 85, 247, 0.35); }}
}}
@keyframes micWave {{
    0%, 100% {{ transform: scaleY(0.28); opacity: 0.55; }}
    50% {{ transform: scaleY(1); opacity: 1; }}
}}
@keyframes mascotBob {{
    0%, 100% {{ transform: translateY(0) rotate(-2deg); }}
    50% {{ transform: translateY(-11px) rotate(2deg); }}
}}
@keyframes mascotGlow {{
    0%, 100% {{ opacity: .42; transform: scale(.86); filter: blur(8px); }}
    50% {{ opacity: .9; transform: scale(1.13); filter: blur(15px); }}
}}
@keyframes sparkle {{
    0%, 100% {{ opacity: .3; transform: scale(.72) rotate(0deg); }}
    50% {{ opacity: 1; transform: scale(1.25) rotate(22deg); }}
}}
@keyframes cardFloat {{
    0%, 100% {{ transform: translateY(0); }}
    50% {{ transform: translateY(-4px); }}
}}
@keyframes borderShimmer {{
    0%, 100% {{ box-shadow: 0 14px 38px rgba(79,70,229,.14), 0 0 20px rgba(34,211,238,.18); }}
    50% {{ box-shadow: 0 14px 42px rgba(79,70,229,.24), 0 0 34px rgba(192,132,252,.3); }}
}}

[data-testid="stDecoration"] {{
    background: linear-gradient(90deg, #4f46e5, #9333ea, #38bdf8) !important;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
}}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {{
    color: {text_primary} !important;
    fill: {text_primary} !important;
}}

.stApp {{
    background: {bg_gradient} !important;
    background-size: 160% 160%;
    animation: gradientPulse 18s ease infinite;
    color: {text_primary} !important;
}}
.stApp::after {{
    content:""; position:fixed; left:258px; right:0; bottom:0; height:110px;
    pointer-events:none; z-index:0; opacity:.62;
    background:
      radial-gradient(75% 115% at 50% 120%, rgba(28,89,255,.34), transparent 72%),
      linear-gradient(168deg, transparent 47%, rgba(34,211,238,.22) 48%, transparent 50%),
      linear-gradient(174deg, transparent 57%, rgba(124,58,237,.28) 58%, transparent 61%),
      linear-gradient(178deg, transparent 69%, rgba(34,211,238,.12) 70%, transparent 74%);
}}
.main .block-container {{ position:relative; z-index:1; }}

.stApp p, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    color: {text_primary};
}}

section[data-testid="stSidebar"] {{
    background: {sidebar_bg} !important;
    backdrop-filter: blur(16px);
    border-right: 1px solid {border_col};
    transition: all 0.28s cubic-bezier(0.4, 0, 0.2, 1);
}}

section[data-testid="stSidebar"] * {{
    color: {text_primary};
}}

[data-baseweb="select"] > div,
[data-baseweb="popover"] [data-baseweb="menu"],
[role="listbox"] {{
    background-color: {input_bg} !important;
    color: {text_primary} !important;
    border-color: {border_col} !important;
    border-radius: 10px !important;
}}

[data-baseweb="select"] span,
[data-baseweb="select"] div,
[role="option"] {{
    color: {text_primary} !important;
}}

.block-container {{
    max-width: 1320px;
    padding-top: 3.1rem !important;
    padding-bottom: 3.2rem;
}}

/* Dashboard proportions, glowing navigation and left control rail */
section[data-testid="stSidebar"] > div {{ padding: 0.8rem 0.72rem 1rem; }}
section[data-testid="stSidebar"] {{
    width: 258px !important; min-width: 258px !important;
    background: linear-gradient(180deg, rgba(4, 8, 38, 0.98), rgba(12, 14, 58, 0.96)) !important;
    border-right: 1px solid rgba(69, 115, 255, 0.42);
    box-shadow: 10px 0 48px rgba(27, 41, 180, 0.16);
}}
.sidebar-brand {{ display:flex; align-items:center; gap:0.7rem; padding:0.2rem 0 1rem; }}
.sidebar-brand-icon {{
    width:45px; height:45px; display:flex; align-items:center; justify-content:center;
    border-radius:15px; font-size:1.55rem; color:#dffaff !important;
    background:radial-gradient(circle at 35% 30%, #67e8f9, #2563eb 48%, #6d28d9 82%);
    border:1px solid rgba(125,211,252,.8); box-shadow:0 0 22px rgba(34,211,238,.58);
}}
.sidebar-brand-name {{ color:#f3f6ff !important; font-weight:800; font-size:1.03rem; line-height:1.15; }}
.sidebar-brand-sub {{ color:#9da8d8 !important; font-size:.68rem; margin-top:.22rem; }}
.sidebar-online {{ color:#56f5b7 !important; font-size:.68rem; margin-top:.16rem; }}
.sidebar-footer {{
    margin-top:1.15rem; padding:.85rem .25rem .2rem; text-align:center;
    color:#b9c2ed !important; font-size:.75rem;
    border-top:1px solid rgba(99,102,241,.24);
}}

div[data-testid="stElementContainer"]:has(.chat-shell-hook),
div[data-testid="stElementContainer"]:has(.suggestion-card-hook),
div[data-testid="stElementContainer"]:has(.nav-menu-hook) {{
    display: none !important;
}}

/* Live Sidebar Status Indicator */
.status-pill {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.55rem 0.75rem;
    border-radius: 12px;
    background: {glass_bg};
    border: 1px solid {border_col};
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
}}

.status-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 8px #22c55e;
    animation: statusPing 2s ease-in-out infinite;
    flex-shrink: 0;
}}

/* Top Navbar */
div[data-testid="stHorizontalBlock"]:has(.nav-logo) {{
    width:100% !important;
    max-width:1320px;
    background: transparent;
    border: 0;
    box-shadow: none;
    padding: 0.15rem 0;
    margin: 0 auto 0.3rem;
    align-items: center;
}}

div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) {{
    width:100%;
    max-width:660px;
    margin:0;
    background:rgba(5,11,42,.82);
    backdrop-filter:blur(16px);
    border:1px solid rgba(78,104,255,.35);
    border-radius:999px;
    padding:.24rem .38rem;
    box-shadow:0 0 25px rgba(51,74,255,.16),inset 0 0 14px rgba(72,54,255,.08);
    align-items:center;
}}

.nav-logo {{
    display:flex;
    align-items: center;
    gap: 0.7rem;
    font-weight: 800;
    font-size: 1rem;
    color: {text_primary};
    padding: 0.1rem 0.25rem;
    margin-left:1.5rem;
    white-space: nowrap;
}}

.nav-logo-badge {{
    width: 46px;
    height: 46px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #22d3ee, #6366f1 52%, #c026d3);
    color: #ffffff !important;
    font-size: 1.55rem;
    border:1px solid rgba(125,211,252,.78);
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.62),0 0 30px rgba(99,102,241,.34);
}}
.nav-brand-name {{ color:#f4f7ff !important; font-size:1.02rem; font-weight:850; line-height:1.1; }}
.nav-brand-sub {{ color:#c2c9e5 !important; font-size:.68rem; font-weight:400; margin-top:.2rem; }}
.nav-brand-online {{ color:#52f0b1 !important; font-size:.65rem; margin-top:.12rem; }}

div[data-testid="stHorizontalBlock"]:has(.nav-logo) button {{
    background: transparent !important;
    border: none !important;
    border-radius: 999px !important;
    color: {text_primary} !important;
    font-weight: 600 !important;
    padding: 0.42rem 0.85rem !important;
    transition: all 0.18s ease !important;
    box-shadow: none !important;
    white-space: nowrap !important;
}}

div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) button {{
    background:transparent !important;
    border:0 !important;
    border-radius:999px !important;
    color:#e9edff !important;
    font-size:.84rem !important;
    font-weight:600 !important;
    padding:.48rem .42rem !important;
    box-shadow:none !important;
    white-space:nowrap !important;
}}
div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) button:hover {{
    background:rgba(76,91,255,.2) !important;
}}
div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) button[data-testid="stBaseButton-primary"],
div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) button[kind="primary"] {{
    background:linear-gradient(105deg,#12c8ff,#4338ff 52%,#c000ff) !important;
    color:#fff !important; box-shadow:0 0 18px rgba(63,90,255,.65) !important;
}}
div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) button[data-testid="stBaseButton-primary"] p,
div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) button[kind="primary"] p {{
    color:#fff !important;
}}

div[data-testid="stHorizontalBlock"]:has(.nav-logo) button:hover {{
    background: rgba(99, 102, 241, 0.14) !important;
}}

div[data-testid="stHorizontalBlock"]:has(.nav-logo) button[data-testid="stBaseButton-primary"],
div[data-testid="stHorizontalBlock"]:has(.nav-logo) button[kind="primary"] {{
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.30) !important;
}}

div[data-testid="stHorizontalBlock"]:has(.nav-logo) button[data-testid="stBaseButton-primary"] p,
div[data-testid="stHorizontalBlock"]:has(.nav-logo) button[kind="primary"] p {{
    color: #ffffff !important;
}}

/* Hero Section + Animated AI Orb */
.hero-section {{
    text-align: left;
    padding: 0.55rem 0.4rem 0.65rem;
}}
.hero-layout {{
    display:grid; grid-template-columns:minmax(150px, .78fr) minmax(0, 1.3fr);
    gap:clamp(.65rem, 2vw, 1.6rem); align-items:center;
    max-width:930px; margin:0 auto;
}}
.mascot-stage {{
    min-height:260px; position:relative; display:flex; align-items:center; justify-content:center;
    isolation:isolate;
}}
.mascot-stage::before {{
    content:""; position:absolute; width:clamp(150px, 20vw, 225px); aspect-ratio:1;
    border-radius:50%; z-index:-1;
    background:radial-gradient(circle, rgba(35,199,255,.23), rgba(94,47,255,.16) 47%, transparent 72%);
    filter:blur(5px); animation:mascotGlow 3.8s ease-in-out infinite;
}}
.mascot-orbit {{
    position:absolute; width:clamp(260px, 32vw, 370px); height:98px; border:2px solid rgba(34,211,238,.88);
    border-radius:50%; transform:rotate(-19deg); box-shadow:0 0 14px #22d3ee, inset 0 0 12px #4338ca;
    animation:orbOrbit 12s linear infinite;
}}
.mascot-orbit::after {{
    content:""; position:absolute; inset:9px -8px; border:1px solid rgba(192,132,252,.7);
    border-radius:50%; transform:rotate(22deg);
}}
.mascot-emoji {{
    font-size:clamp(10rem, 21vw, 17rem); line-height:1; filter:drop-shadow(0 0 12px #22d3ee) drop-shadow(0 0 26px #6d28d9);
    animation:mascotBob 3.2s ease-in-out infinite;
}}
.mascot-spark {{ position:absolute; color:#67e8f9; text-shadow:0 0 10px #22d3ee; font-size:1.4rem; animation:sparkle 2.4s ease-in-out infinite; }}
.mascot-spark.one {{ top:15%; left:8%; }} .mascot-spark.two {{ top:20%; right:8%; color:#c084fc; }}
.mascot-spark.two {{ animation-delay:1.1s; }}
.hero-copy {{ text-align:center; }}
.hero-badges {{ display:flex; justify-content:center; flex-wrap:wrap; gap:.45rem; margin-top:.9rem; }}
.hero-badge {{
    border:1px solid rgba(91,103,238,.42); color:#e9eaff !important;
    background:rgba(17,24,74,.78); border-radius:999px; padding:.32rem .68rem;
    font-size:.68rem; box-shadow:0 0 12px rgba(54,97,255,.14);
}}

.ai-orb {{
    position: relative;
    width: 92px;
    height: 92px;
    margin: 0 auto 1.15rem auto;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2.15rem;
    background: radial-gradient(circle at 34% 28%, #e0f2fe 0%, #22d3ee 12%, #4f46e5 48%, #7e22ce 76%, #111827 100%);
    color: #ffffff !important;
    animation: floatOrb 3.4s ease-in-out infinite;
    border: 1px solid rgba(165, 243, 252, 0.68);
    box-shadow: 0 0 28px rgba(34, 211, 238, 0.48), 0 0 58px rgba(124, 58, 237, 0.34);
}}
.ai-orb::before, .ai-orb::after {{
    content: ""; position: absolute; inset: -13px;
    border: 1px solid rgba(103, 232, 249, 0.42); border-radius: 50%;
    animation: orbHalo 3s ease-in-out infinite; pointer-events: none;
}}
.ai-orb::after {{
    inset: -21px; border-color: rgba(192, 132, 252, 0.30); border-style: dashed;
    animation: orbOrbit 16s linear infinite;
}}

.hero-title {{
    font-size: clamp(2.05rem, 4.1vw, 3.6rem);
    font-style:italic; font-weight: 900;
    line-height: 1.12;
    letter-spacing: -0.025em;
    margin: 0 auto 0.55rem;
    background: {hero_grad};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.hero-title span {{
    background: linear-gradient(90deg, #22d3ee 4%, #818cf8 48%, #e879f9 94%);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 16px rgba(139,92,246,.36));
}}

.hero-subtitle {{
    max-width: 620px;
    margin: 0 auto;
    font-size: clamp(0.88rem, 1.25vw, 1rem);
    color: {text_muted} !important;
    line-height: 1.55;
}}
.conversation-shell {{ max-width:1040px; margin:0 auto; }}
.conversation-heading {{ display:flex; align-items:center; gap:1rem; margin:.5rem 0 1.2rem; }}
.conversation-avatar {{
    width:68px; height:68px; border-radius:22px; display:grid; place-items:center;
    font-size:2.2rem; background:radial-gradient(circle at 34% 25%,#e0faff,#38bdf8 25%,#3945c5 62%,#1d1248);
    box-shadow:0 0 24px rgba(34,211,238,.52),inset 0 0 18px rgba(255,255,255,.42);
    animation:floatOrb 3s ease-in-out infinite;
}}
.robot-avatar-scene {{ width:clamp(190px,26vw,300px); height:250px; position:relative; display:grid; place-items:center; perspective:700px; animation:mascotBob 3.4s ease-in-out infinite; }}
.robot-avatar-scene::before {{ content:""; position:absolute; inset:18% 8%; border-radius:50%; background:radial-gradient(circle,rgba(32,191,255,.43),rgba(96,51,255,.2) 50%,transparent 74%); filter:blur(16px); animation:mascotGlow 3s ease-in-out infinite; }}
.robot-head {{ width:190px; height:154px; position:relative; z-index:1; border-radius:46% 46% 42% 42%; background:linear-gradient(145deg,#f8ffff 0%,#a8ddff 26%,#596bf1 57%,#202a83 100%); border:3px solid #81e8ff; box-shadow:inset 8px 8px 18px #ffffffa8,inset -12px -12px 20px #121d77,0 0 25px #25ceffb0; transform:rotateY(-8deg); }}
.robot-visor {{ position:absolute; inset:27px 17px 25px; border-radius:42%; background:radial-gradient(ellipse at 50% 35%,#15296c,#030822 75%); border:2px solid #87eaff; box-shadow:0 0 16px #37dfff; display:flex; align-items:center; justify-content:center; gap:36px; }}
.robot-eye {{ width:17px; height:28px; border-radius:50%; background:#21eaff; box-shadow:0 0 15px #22d3ee; animation:eyeBlink 4.6s infinite; }}
.robot-mouth {{ position:absolute; left:50%; bottom:17px; transform:translateX(-50%); width:35px; height:12px; border:3px solid #31e9ff; border-top:0; border-radius:0 0 24px 24px; filter:drop-shadow(0 0 5px #22d3ee); }}
.robot-headset {{ position:absolute; z-index:2; width:222px; height:175px; border:9px solid #5cddff; border-bottom-color:transparent; border-radius:50% 50% 35% 35%; filter:drop-shadow(0 0 9px #378cff); }}
.robot-ear {{ position:absolute; z-index:3; width:24px; height:55px; top:90px; border-radius:12px; background:linear-gradient(90deg,#a4f7ff,#2873ff 70%,#552eff); box-shadow:0 0 12px #27ceff; }}
.robot-ear.left {{ left:calc(50% - 118px); }} .robot-ear.right {{ right:calc(50% - 118px); }}
.robot-antenna {{ position:absolute; width:4px; height:27px; top:21px; left:50%; background:#45dfff; box-shadow:0 0 8px #22d3ee; }}
.robot-antenna::before {{ content:""; position:absolute; width:11px; height:11px; border-radius:50%; background:#d5ffff; box-shadow:0 0 12px #22d3ee; top:-7px; left:-4px; }}
.robot-avatar-scene.is-speaking .robot-mouth {{ animation:robotTalk .22s ease-in-out infinite alternate; }}
.robot-avatar-scene.is-speaking .robot-eye {{ animation:robotLook .8s ease-in-out infinite alternate; }}
@keyframes eyeBlink {{ 0%,46%,50%,100% {{ transform:scaleY(1); }} 48% {{ transform:scaleY(.12); }} }}
@keyframes robotTalk {{ from {{ width:20px; height:7px; }} to {{ width:34px; height:23px; }} }}
@keyframes robotLook {{ from {{ transform:translateY(-3px); }} to {{ transform:translateY(3px); }} }}
.conversation-bubble-user {{
    margin:.8rem 0 .4rem auto; max-width:82%; padding:.75rem 1rem; border-radius:18px 18px 4px 18px;
    color:#f6f8ff; background:linear-gradient(120deg,#2456c9,#7138cc); box-shadow:0 8px 24px #291b8738;
}}
.conversation-bubble-ai {{
    margin:.4rem auto .9rem 0; max-width:90%; padding:1rem 1.15rem; border-radius:18px 18px 18px 4px;
    color:#eef4ff; background:linear-gradient(140deg,rgba(15,28,76,.92),rgba(24,19,66,.92));
    border:1px solid rgba(80,142,255,.38); box-shadow:0 8px 25px rgba(22,61,180,.17);
}}
.conversation-source {{ color:#9eafff !important; font-size:.8rem; margin-top:.7rem; }}
.chat-history-row button {{ text-align:left !important; }}
@media (max-width:760px) {{
    .conversation-bubble-user,.conversation-bubble-ai {{ max-width:100%; }}
    .conversation-avatar {{ width:54px; height:54px; font-size:1.8rem; }}
}}

.voice-capture-wave {{
    display: flex; align-items: center; justify-content: center; gap: 5px;
    height: 34px; margin: 0.15rem 0 0.55rem;
}}
.voice-capture-wave span {{
    width: 4px; height: 25px; border-radius: 8px;
    background: linear-gradient(180deg, #67e8f9, #818cf8 55%, #c084fc);
    box-shadow: 0 0 9px rgba(34, 211, 238, 0.55);
    animation: micWave 0.72s ease-in-out infinite;
}}
.voice-capture-wave span:nth-child(2n) {{ animation-delay: 0.13s; height: 18px; }}
.voice-capture-wave span:nth-child(3n) {{ animation-delay: 0.25s; height: 28px; }}
.voice-capture-wave span:nth-child(4n) {{ animation-delay: 0.37s; height: 13px; }}

/* Rounded Chat Bar */
.chat-shell-hook {{
    display: none;
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) {{
    width: 100% !important;
    max-width: 980px !important;
    background: {glass_strong};
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1.5px solid {border_col};
    border-radius: 999px;
    padding: 0.45rem 0.65rem;
    box-shadow: 0 14px 38px rgba(79, 70, 229, 0.14), 0 0 28px rgba(168, 85, 247, 0.12);
    margin: 0.9rem auto 1rem auto !important;
    align-items: center;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
    animation:borderShimmer 4.5s ease-in-out infinite;
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook):focus-within {{
    border-color: #6366f1;
    box-shadow: 0 16px 42px rgba(79, 70, 229, 0.22), 0 0 36px rgba(139, 92, 246, 0.24);
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) [data-baseweb="input"],
div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) [data-baseweb="base-input"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) input {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 1.02rem !important;
    color: {text_primary} !important;
    -webkit-text-fill-color: {text_primary} !important;
    caret-color: #6366f1 !important;
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) input::placeholder {{
    color: {text_muted} !important;
    -webkit-text-fill-color: {text_muted} !important;
    opacity: 0.72 !important;
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) [data-testid="stPopover"] button {{
    border-radius: 999px !important;
    background: rgba(99, 102, 241, 0.14) !important;
    color: {text_muted} !important;
    border: 1px solid {border_col} !important;
    min-height: 44px !important;
    min-width: 48px !important;
    padding: 0 0.75rem !important;
    font-size: 1.1rem !important;
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) button[data-testid="stBaseButton-primary"],
div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) button[kind="primary"] {{
    border-radius: 999px !important;
    background: linear-gradient(115deg, #2563eb, #7c3aed 55%, #c026d3) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    min-height: 44px !important;
    white-space: nowrap !important;
    padding: 0.45rem 1.25rem !important;
    animation: sendGlow 3s ease-in-out infinite;
    transition: transform 0.18s ease, filter 0.18s ease !important;
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) button[data-testid="stBaseButton-primary"]:hover,
div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) button[kind="primary"]:hover {{
    transform: translateY(-2px) scale(1.025);
    filter: brightness(1.12);
}}

div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) button[data-testid="stBaseButton-primary"] p,
div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) button[kind="primary"] p {{
    color: #ffffff !important;
}}

/* Suggestion Cards */
.suggestion-card-hook {{
    display: none;
}}

div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) button {{
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background: {glass_bg} !important;
    backdrop-filter: blur(12px);
    border: 1px solid {border_col} !important;
    border-radius: 18px !important;
    padding: 0.95rem 1rem !important;
    min-height: 124px !important;
    box-shadow: 0 8px 24px rgba(79, 70, 229, 0.08) !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease !important;
    white-space: normal !important;
    color: {text_primary} !important;
}}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div {{ animation:cardFloat 4s ease-in-out infinite; }}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(2) {{ animation-delay:.35s; }}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(3) {{ animation-delay:.7s; }}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(4) {{ animation-delay:1.05s; }}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(5) {{ animation-delay:1.4s; }}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(1) button {{
    background:linear-gradient(145deg,rgba(18,39,143,.95),rgba(12,13,49,.95)) !important;
    border-color:rgba(56,115,255,.72) !important; box-shadow:0 0 22px rgba(37,99,235,.23) !important;
}}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(2) button {{
    background:linear-gradient(145deg,rgba(91,35,87,.82),rgba(27,17,57,.96)) !important;
    border-color:rgba(232,121,249,.65) !important; box-shadow:0 0 22px rgba(217,70,239,.17) !important;
}}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(3) button {{
    background:linear-gradient(145deg,rgba(8,81,84,.72),rgba(10,24,58,.96)) !important;
    border-color:rgba(45,212,191,.62) !important; box-shadow:0 0 22px rgba(20,184,166,.15) !important;
}}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(4) button {{
    background:linear-gradient(145deg,rgba(15,54,144,.78),rgba(10,20,63,.96)) !important;
    border-color:rgba(56,189,248,.72) !important; box-shadow:0 0 22px rgba(14,165,233,.18) !important;
}}
div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div:nth-child(5) button {{
    background:linear-gradient(145deg,rgba(79,50,11,.76),rgba(27,23,61,.96)) !important;
    border-color:rgba(250,204,21,.68) !important; box-shadow:0 0 22px rgba(250,204,21,.16) !important;
}}

div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) button:hover {{
    animation-play-state:paused;
    transform: translateY(-4px);
    border-color: #6366f1 !important;
    box-shadow: 0 14px 30px rgba(79, 70, 229, 0.18) !important;
}}

/* Glass Cards, Answer Cards & Passages */
.glass-card {{
    background: {glass_bg};
    backdrop-filter: blur(14px);
    border: 1px solid {border_col};
    border-radius: 18px;
    padding: 1.15rem 1.3rem;
    box-shadow: 0 10px 28px rgba(79, 70, 229, 0.08);
    margin-bottom: 1rem;
}}

.answer-card {{
    background: {glass_strong};
    backdrop-filter: blur(16px);
    border: 1px solid {border_col};
    border-left: 5px solid #4f46e5;
    border-radius: 18px;
    padding: 1.2rem 1.4rem;
    box-shadow: 0 12px 32px rgba(79, 70, 229, 0.12);
    margin: 0.75rem 0 1rem 0;
}}

.answer-card.not-found {{
    border-left-color: #ea580c;
}}

.answer-label {{
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-weight: 700;
    color: {text_muted};
    margin-bottom: 0.35rem;
}}

.answer-text {{
    font-size: 1.28rem;
    font-weight: 700;
    color: {text_primary};
    line-height: 1.4;
}}

.passage-box {{
    background: {passage_bg};
    border: 1px solid {border_col};
    border-left: 4px solid #7c3aed;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    line-height: 1.65;
    font-size: 0.96rem;
    color: {text_primary};
}}

.qa-mark {{
    background: linear-gradient(120deg, #fde68a, #fcd34d);
    color: #111827 !important;
    padding: 2px 5px;
    border-radius: 5px;
    font-weight: 700;
}}

.qa-badge {{
    display: inline-block;
    padding: 0.16rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    margin-left: 0.45rem;
}}

.qa-badge-high {{ background: rgba(22, 163, 74, 0.18); color: #16a34a !important; }}
.qa-badge-mid  {{ background: rgba(234, 88, 12, 0.18); color: #ea580c !important; }}
.qa-badge-low  {{ background: rgba(220, 38, 38, 0.18); color: #dc2626 !important; }}

.doc-chip {{
    display: inline-block;
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: {glass_bg};
    border: 1px solid {border_col};
    margin: 0.15rem 0.35rem 0.15rem 0;
}}
.upload-shell-hook {{ display:none; }}
[data-testid="stExpander"]:has(.upload-shell-hook) {{
    max-width:900px; margin-left:auto; margin-right:auto;
}}

[data-testid="stMetric"] {{
    background: {glass_bg};
    border: 1px solid {border_col};
    border-radius: 14px;
    padding: 0.72rem 0.95rem;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.06);
}}

[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{
    color: {text_muted} !important;
    font-weight: 600 !important;
}}

[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{
    color: {text_primary} !important;
    font-weight: 800 !important;
}}

[data-testid="stExpander"] {{
    background: {glass_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 14px !important;
}}

[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
    color: {text_primary} !important;
}}

/* Responsive layout for tablet & mobile */
@media (max-width: 992px) {{
    .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
    div[data-testid="stHorizontalBlock"]:has(.mascot-stage) {{ align-items:center; }}
    div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) {{ flex-wrap: wrap !important; }}
    div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div {{
        flex: 1 1 calc(33.333% - 0.6rem) !important;
        min-width: calc(33.333% - 0.6rem) !important;
    }}
}}

@media (max-width: 640px) {{
    section[data-testid="stSidebar"] {{ width: min(84vw, 300px) !important; min-width: min(84vw, 300px) !important; }}
    .block-container {{ padding-top: 1.25rem !important; padding-left: 0.8rem; padding-right: 0.8rem; }}
    .hero-section {{ padding: 0.35rem 0.15rem 0.65rem; }}
    .hero-layout {{ grid-template-columns:1fr; gap:.15rem; }}
    .mascot-stage {{ min-height:170px; }}
    .mascot-emoji {{ font-size:8rem; }}
    .mascot-orbit {{ width:230px; height:68px; }}
    .hero-copy {{ text-align:center; }}
    div[data-testid="stHorizontalBlock"]:has(.mascot-stage) {{ flex-direction:column !important; gap:0 !important; }}
    div[data-testid="stHorizontalBlock"]:has(.mascot-stage) > div {{ width:100% !important; flex:1 1 100% !important; }}
    .ai-orb {{ width: 76px; height: 76px; font-size: 1.8rem; }}
    div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook) {{ border-radius: 22px; padding: 0.55rem; gap: 0.25rem; }}
    div[data-testid="stHorizontalBlock"]:has(.nav-logo) {{
        border-radius: 20px;
        padding: 0.5rem;
        flex-wrap: wrap !important;
        gap: 0.25rem;
    }}
    .nav-logo {{ margin-left:0; }}
    div[data-testid="stHorizontalBlock"]:has(.nav-menu-hook):not(:has(.nav-logo)) {{ max-width:100%; flex-wrap:wrap !important; }}
    div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div {{
        flex: 1 1 calc(50% - 0.5rem) !important;
        min-width: calc(50% - 0.5rem) !important;
    }}
}}
@media (prefers-reduced-motion: reduce) {{
    .stApp, .mascot-stage::before, .mascot-orbit, .mascot-emoji, .mascot-spark,
    .robot-avatar-scene, .robot-avatar-scene::before, .robot-mouth, .robot-eye,
    .ai-orb, .ai-orb::before, .ai-orb::after, .voice-capture-wave span,
    div[data-testid="stHorizontalBlock"]:has(.chat-shell-hook),
    div[data-testid="stHorizontalBlock"]:has(.suggestion-card-hook) > div {{ animation:none !important; }}
}}
</style>
"""


@st.cache_resource(show_spinner="Loading fine-tuned QA reader...")
def load_qa_reader(quantize_cpu: bool = False) -> QAReader:
    """Load and cache the QA reader once across Streamlit reruns."""
    return QAReader(
        model_path=DEFAULT_CONFIG.finetuned_model_dir,
        quantize_cpu=quantize_cpu,
    )


@st.cache_resource(show_spinner="Loading dense embedding model on CPU...")
def load_dense_encoder(model_name: str) -> Any:
    """Load and cache the CPU SentenceTransformer model across reruns."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


@st.cache_resource(show_spinner="Loading cross-encoder reranker on CPU...")
def load_reranker() -> CrossEncoderReranker:
    """Load and cache the lightweight CPU cross-encoder reranker."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(DEFAULT_CONFIG.reranker_model_name, device="cpu")
    return CrossEncoderReranker(model=model)


@st.cache_resource(show_spinner="Loading local Hindi/English speech recognition…")
def load_speech_recognizer() -> Any:
    """Load a compact multilingual Whisper model for local speech recognition."""
    from transformers import pipeline

    return pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device=-1)


@st.cache_resource(show_spinner="Loading local Hindi/English translation…")
def load_translator(source_language: str, target_language: str) -> Any:
    """Load a local Marian translation model only when that language direction is needed."""
    from transformers import pipeline

    model_name = f"Helsinki-NLP/opus-mt-{source_language}-{target_language}"
    return pipeline("translation", model=model_name, device=-1)


def _translate_text(text: str, source_language: str, target_language: str) -> str:
    translated = load_translator(source_language, target_language)(text, max_length=256)
    return str(translated[0]["translation_text"]).strip()


def _transcribe_voice(audio_bytes: bytes, language: str) -> str:
    """Transcribe a browser-recorded WAV; Hindi speech is translated to English for QA."""
    import numpy as np
    from scipy.signal import resample_poly
    from math import gcd

    with wave.open(BytesIO(audio_bytes), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        frames = wav_file.readframes(wav_file.getnframes())
    if sample_width != 2:
        raise ValueError("Please record audio using the browser's standard microphone format.")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if sample_rate != 16000:
        divisor = gcd(sample_rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, sample_rate // divisor).astype(np.float32)
    lang = "hindi" if language == "हिन्दी" else "english"
    task = "transcribe"
    generate_kwargs = {"task": task}
    if language != "Auto detect":
        generate_kwargs["language"] = lang
    transcript = load_speech_recognizer()(
        {"raw": samples, "sampling_rate": 16000},
        generate_kwargs=generate_kwargs,
        chunk_length_s=30,
        max_new_tokens=128,
    )
    return str(transcript.get("text", "")).strip()


def _render_speech_button(text: str, key_suffix: str) -> None:
    """Render a browser-native speech reply control without a cloud TTS service."""
    safe_text = json.dumps(text, ensure_ascii=False).replace("<", "\\u003c")
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", key_suffix)
    components.html(
        f"""
        <style>
          .speak-row {{ display:flex; align-items:center; gap:12px; font:600 14px system-ui; }}
          .speak-button {{ border:1px solid #6572ef; border-radius:999px; padding:10px 17px;
            color:#eef2ff; background:linear-gradient(110deg,#1d4ed8,#6d28d9 58%,#a21caf);
            box-shadow:0 0 18px #6d28d955; cursor:pointer; }}
          .speak-button:hover {{ filter:brightness(1.15); transform:translateY(-1px); }}
          .voice-bars {{ display:flex; align-items:center; gap:3px; height:24px; }}
          .voice-bars i {{ display:block; width:3px; height:5px; border-radius:4px;
            background:#67e8f9; animation:voiceWave .8s ease-in-out infinite alternate; }}
          .voice-bars i:nth-child(2) {{ animation-delay:.12s }} .voice-bars i:nth-child(3) {{ animation-delay:.24s }}
          .voice-bars i:nth-child(4) {{ animation-delay:.36s }} .voice-bars i:nth-child(5) {{ animation-delay:.48s }}
          @keyframes voiceWave {{ to {{ height:22px; box-shadow:0 0 8px #22d3ee; }} }}
          @media (prefers-reduced-motion: reduce) {{ .voice-bars i {{ animation:none; height:8px; }} }}
        </style>
        <div class="speak-row">
          <button id="speak-{safe_id}" class="speak-button" onclick="speakReply{safe_id}()">🔊 Listen to answer</button>
          <span class="voice-bars" aria-label="Voice waveform"><i></i><i></i><i></i><i></i><i></i></span>
        </div>
        <script>
          function speakReply{safe_id}() {{
            if (!('speechSynthesis' in window)) {{ alert('Speech playback is not supported by this browser.'); return; }}
            window.speechSynthesis.cancel();
            const message = new SpeechSynthesisUtterance({safe_text});
            message.lang = /[\\u0900-\\u097F]/.test(message.text) ? 'hi-IN' : 'en-US';
            message.rate = 0.96;
            window.speechSynthesis.speak(message);
          }}
        </script>
        """,
        height=58,
        scrolling=False,
    )


@st.cache_data(show_spinner=False)
def process_documents(
    file_payloads: tuple[tuple[str, bytes], ...],
    chunk_size: int,
    overlap: int,
    sentence_aware: bool,
) -> tuple[list[dict[str, Any]], list[str], dict[str, int], dict[str, str]]:
    """Extract, clean, and chunk PDF/TXT byte payloads with caching."""
    all_pages: list[DocumentPage] = []
    warnings: list[str] = []
    file_page_counts: dict[str, int] = {}
    file_previews: dict[str, str] = {}

    for filename, raw_bytes in file_payloads:
        try:
            pages = load_document(BytesIO(raw_bytes), filename=filename)
            if not pages:
                warnings.append(
                    f"'{filename}' yielded no extractable text. "
                    "If it is a scanned/image-only PDF, OCR (Tesseract) is required."
                )
                file_page_counts[filename] = 0
                continue
            file_page_counts[filename] = len(pages)
            file_previews[filename] = "\n\n".join(
                (f"[Page {p.page}] " if p.page is not None else "") + p.text
                for p in pages[:3]
            )[:2500]
            all_pages.extend(pages)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Could not read '{filename}': {exc}")
            file_page_counts[filename] = 0

    chunks = chunk_documents(
        all_pages,
        chunk_size=chunk_size,
        overlap=overlap,
        sentence_aware=sentence_aware,
    )
    return [c.to_dict() for c in chunks], warnings, file_page_counts, file_previews


def _deserialize_chunks(raw_chunks: list[dict[str, Any]]) -> list[TextChunk]:
    return [
        TextChunk(
            chunk_id=str(item["chunk_id"]),
            text=str(item["text"]),
            source_file=str(item["source_file"]),
            page=item.get("page"),
        )
        for item in raw_chunks
    ]


def _build_retriever(
    retriever_key: str,
    dense_model_name: str,
) -> HybridRetriever | BM25Retriever | TFIDFRetriever | DenseRetriever:
    if retriever_key == "tfidf":
        return TFIDFRetriever()
    if retriever_key == "bm25":
        return BM25Retriever()
    if retriever_key == "dense":
        encoder = load_dense_encoder(dense_model_name)
        return DenseRetriever(model_name=dense_model_name, model=encoder)
    encoder = load_dense_encoder(dense_model_name)
    return HybridRetriever(dense_model_name=dense_model_name, dense_model=encoder)


def _generate_suggested_questions(chunks: list[TextChunk]) -> list[dict[str, str]]:
    """Generate 5 contextual suggestion cards grounded in the currently loaded docs."""
    defaults = [
        {
            "icon": "💬",
            "title": "Ask Anything",
            "subtitle": "Query exact facts and numbers from your documents.",
            "prompt": "How many parameters does DistilBERT have?",
        },
        {
            "icon": "✍️",
            "title": "Write Better",
            "subtitle": "Extract structured explanations to draft notes.",
            "prompt": "Why is a fast retriever needed before the neural reader on a CPU?",
        },
        {
            "icon": "💻",
            "title": "Code Helper",
            "subtitle": "Inspect technical dimensions, parameters, and formulas.",
            "prompt": "What is the embedding dimension of the all-MiniLM-L6-v2 bi-encoder?",
        },
        {
            "icon": "🎓",
            "title": "Learn Smarter",
            "subtitle": "Understand core concepts and terminology in your files.",
            "prompt": "How does dense retrieval solve vocabulary mismatch between synonyms like cost and price?",
        },
        {
            "icon": "⚡",
            "title": "Be More Productive",
            "subtitle": "Save time with quick answers from your files.",
            "prompt": "What are the most useful practical takeaways from these documents?",
        },
    ]
    if not chunks:
        return defaults

    # If built-in sample docs are active, keep the tailored sample prompts; otherwise
    # derive dynamic prompts from sentences in the user's uploaded documents.
    sample_names = {"retrieval_notes.txt", "sample_qa_overview.pdf", "transformer_notes.txt"}
    if {c.source_file for c in chunks}.issubset(sample_names):
        return defaults

    factual_candidates: list[str] = []
    for chunk in chunks[:12]:
        for sent in re.split(r"(?<=[.!?])\s+", chunk.text):
            words = sent.split()
            if 7 <= len(words) <= 28:
                factual_candidates.append(sent.strip())

    topics: list[str] = []
    for sent in factual_candidates:
        # Extract meaningful noun-like terms (capitalized or numeric) to build questions.
        terms = re.findall(r"\b[A-Z][a-zA-Z0-9-]{2,}\b", sent)
        if terms and terms[0] not in topics:
            topics.append(terms[0])
        if len(topics) >= 4:
            break

    if not topics:
        return defaults

    icons_titles = [
        ("💬", "Ask Anything", "Query key facts from your uploaded files."),
        ("✍️", "Write Better", "Pull clear explanations from your documents."),
        ("💻", "Code Helper", "Inspect technical details in your documents."),
        ("🎓", "Learn Smarter", "Explore concepts and terminology in your docs."),
        ("⚡", "Be More Productive", "Get quick practical takeaways from your files."),
    ]
    templates = [
        "What is {topic} according to the document?",
        "How is {topic} explained in the uploaded text?",
        "What details or specifications are given about {topic}?",
        "Why is {topic} important in these documents?",
        "What practical takeaway is given for {topic}?",
    ]
    cards: list[dict[str, str]] = []
    for idx, (icon, title, subtitle) in enumerate(icons_titles):
        topic = topics[idx % len(topics)]
        cards.append(
            {
                "icon": icon,
                "title": title,
                "subtitle": f"{subtitle} ({topic})",
                "prompt": templates[idx].format(topic=topic),
            }
        )
    return cards


def _render_highlighted_passage(text: str, start_char: int, end_char: int) -> str:
    """Safely HTML-escape passage text and highlight the extracted answer span."""
    if 0 <= start_char < end_char <= len(text):
        before = html.escape(text[:start_char])
        span = html.escape(text[start_char:end_char])
        after = html.escape(text[end_char:])
        highlighted = f'{before}<mark class="qa-mark">{span}</mark>{after}'
    else:
        highlighted = html.escape(text)
    return f'<div class="passage-box">{highlighted}</div>'


def _format_source_label(source_file: str, page: int | None) -> str:
    return f"{source_file} — Page {page}" if page is not None else source_file


def _confidence_badge_html(confidence: float) -> str:
    if confidence >= 0.50:
        return '<span class="qa-badge qa-badge-high">High Confidence</span>'
    if confidence >= 0.25:
        return '<span class="qa-badge qa-badge-mid">Moderate Confidence</span>'
    return '<span class="qa-badge qa-badge-low">Low Confidence</span>'


def _load_sample_payloads() -> tuple[tuple[str, bytes], ...]:
    """Load built-in sample documents from data/raw/ for quick demo testing."""
    raw_dir = DEFAULT_CONFIG.raw_data_dir
    if not raw_dir.exists():
        return ()
    payloads: list[tuple[str, bytes]] = []
    for path in sorted(raw_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in DEFAULT_CONFIG.supported_extensions:
            payloads.append((path.name, path.read_bytes()))
    return tuple(payloads)


def _render_copy_button(text_to_copy: str, key_suffix: str) -> None:
    """Render a lightweight client-side Copy to Clipboard button."""
    escaped_js = (
        text_to_copy.replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("$", "\\$")
    )
    btn_html = f"""
    <button onclick="navigator.clipboard.writeText(`{escaped_js}`).then(() => {{
        const el = document.getElementById('cp_{key_suffix}');
        if (el) {{ el.innerText = '✅ Copied!'; setTimeout(() => el.innerText = '📋 Copy Answer', 1600); }}
    }})" id="cp_{key_suffix}" style="
        width:100%; padding:0.46rem 0.85rem; border-radius:10px;
        border:1px solid rgba(99,102,241,0.35); background:rgba(99,102,241,0.12);
        color:#4f46e5; font-weight:600; font-size:0.86rem; cursor:pointer;
        font-family:sans-serif;">
        📋 Copy Answer
    </button>
    """
    components.html(btn_html, height=44)


def _render_top_navbar() -> str:
    """Render the brand header and primary page navigation."""
    active_page = st.session_state["active_page"]
    user_label = st.session_state.get("logged_in_user") or "Login"

    c_logo, c_nav = st.columns([3.0, 5.0], gap="small")

    with c_logo:
        st.markdown(
            '<div class="nav-logo">'
            '<span class="nav-logo-badge">🤖</span>'
            '<div><div class="nav-brand-name">My Chatbot</div>'
            '<div class="nav-brand-sub">Automatic Question Answering</div>'
            '<div class="nav-brand-online">● Online</div></div></div>',
            unsafe_allow_html=True,
        )

    with c_nav:
        nav_cols = st.columns([0.85, 0.8, 1.0, 1.1, 0.9, 0.9], gap="small")
        nav_items = [
            ("Home", "⌂  Home"),
            ("Chat", "✦  Chat"),
            ("Features", "✦  Features"),
            ("Analytics", "▥  Analytics"),
            ("Pricing", "◇  Pricing"),
            ("Login", f"♙  {user_label}"),
        ]
        for col, (page_key, btn_text) in zip(nav_cols, nav_items):
            with col:
                if page_key == "Home":
                    st.markdown('<span class="nav-menu-hook"></span>', unsafe_allow_html=True)
                btn_type = "primary" if active_page == page_key else "secondary"
                if st.button(btn_text, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
                    st.session_state["active_page"] = page_key
                    st.rerun()

    return st.session_state["active_page"]


def _robot_avatar_html(speaking: bool = False) -> str:
    """Small CSS 3D-style assistant avatar with idle and speaking expressions."""
    state = " is-speaking" if speaking else ""
    return (
        f'<div class="robot-avatar-scene{state}" aria-label="Animated AI assistant">'
        '<div class="robot-antenna"></div><div class="robot-headset"></div>'
        '<div class="robot-ear left"></div><div class="robot-ear right"></div>'
        '<div class="robot-head"><div class="robot-visor"><i class="robot-eye"></i>'
        '<i class="robot-eye"></i><i class="robot-mouth"></i></div></div></div>'
    )


def _execute_query(
    question_text: str,
    chunks: list[TextChunk],
    retriever_key: str,
    dense_model_name: str,
    use_reranker: bool,
    reader: QAReader,
    top_k: int,
    confidence_threshold: float,
    null_threshold: float | None,
) -> None:
    """Run the QA pipeline, count real tokens, and persist result + history."""
    try:
        search_question = (
            _translate_text(question_text, "hi", "en")
            if re.search(r"[\u0900-\u097F]", question_text)
            else question_text
        )
    except Exception as exc:
        st.error(f"Hindi translation model could not load: {exc}")
        return
    # Resolve short follow-ups from the active conversation using its prior turn.
    active_chat_id = st.session_state.get("active_conversation_id")
    active_chat = st.session_state.get("conversations", {}).get(active_chat_id, {})
    previous_turns = active_chat.get("messages", [])
    if previous_turns and re.search(
        r"\b(it|this|that|they|them|those|these|more|explain|why|how|iska|uska|ye|woh|aur)\b",
        search_question.lower(),
    ):
        prior_user = next(
            (m["content"] for m in reversed(previous_turns) if m["role"] == "user"), ""
        )
        prior_answer = next(
            (m["content"] for m in reversed(previous_turns) if m["role"] == "assistant"), ""
        )
        search_question = (
            f"Context: previous question was '{prior_user}'. "
            f"The answer was '{prior_answer[:700]}'. Follow-up: {search_question}"
        )
    with st.spinner(f"Searching with {retriever_key.upper()} and extracting answer..."):
        t0 = time.perf_counter()
        retriever = _build_retriever(retriever_key, dense_model_name)
        reranker = load_reranker() if use_reranker else None
        pipeline = QAPipeline(
            retriever=retriever,
            reader=reader,
            confidence_threshold=confidence_threshold,
            reranker=reranker,
            null_threshold=null_threshold,
        )
        pipeline.index_chunks(chunks)
        result = pipeline.ask(
            question=search_question,
            top_k=top_k,
            confidence_threshold=confidence_threshold,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Exact subword token count processed across question + retrieved candidates.
        all_candidates = (
            [result.best_candidate] + result.alternatives
            if result.best_candidate is not None
            else []
        )
        token_count = sum(
            len(reader.tokenizer.encode(search_question, c.chunk.text, truncation=True))
            for c in all_candidates
        )
        if st.session_state.get("assistant_language") == "हिन्दी":
            try:
                result.answer = _translate_text(result.answer, "en", "hi")
            except Exception as exc:
                st.warning(f"Hindi reply translation is unavailable; showing the English answer. ({exc})")
        result.question = question_text

    st.session_state["last_result"] = {
        "result": result,
        "latency_ms": latency_ms,
        "token_count": token_count,
        "retrieved_count": len(all_candidates),
    }

    if not active_chat_id or active_chat_id not in st.session_state.get("conversations", {}):
        active_chat_id = uuid4().hex
        st.session_state.setdefault("conversations", {})[active_chat_id] = {
            "title": question_text[:52], "messages": [],
        }
        st.session_state["active_conversation_id"] = active_chat_id
    conversation = st.session_state["conversations"][active_chat_id]
    if not conversation["messages"]:
        conversation["title"] = question_text[:52]
    conversation["messages"].extend([
        {"role": "user", "content": question_text},
        {
            "role": "assistant", "content": result.answer,
            "payload": st.session_state["last_result"], "streamed": False,
        },
    ])

    source_str = (
        _format_source_label(
            result.best_candidate.chunk.source_file,
            result.best_candidate.chunk.page,
        )
        if result.best_candidate
        else "N/A"
    )
    st.session_state["history"].insert(
        0,
        {
            "question": result.question,
            "answer": result.answer,
            "found": result.found,
            "confidence": result.confidence,
            "retriever_score": (
                result.best_candidate.retriever_score if result.best_candidate else 0.0
            ),
            "source": source_str,
            "retriever": result.retriever_name.upper(),
            "latency_ms": latency_ms,
            "tokens": token_count,
        },
    )


def _render_conversation_page(
    chunks: list[TextChunk],
    retriever_key: str,
    dense_model_name: str,
    use_reranker: bool,
    reader: QAReader,
    top_k: int,
    confidence_threshold: float,
    null_threshold: float | None,
    doc_count: int,
) -> None:
    """Render searchable, session-memory conversation threads with citations."""
    chats: dict[str, dict[str, Any]] = st.session_state.setdefault("conversations", {})
    active_id = st.session_state.get("active_conversation_id")
    left, main_col = st.columns([1.05, 3.2], gap="large")
    with left:
        st.markdown("### 💬 Chats")
        if st.button("＋ New conversation", use_container_width=True, type="primary"):
            active_id = uuid4().hex
            chats[active_id] = {"title": "New conversation", "messages": []}
            st.session_state["active_conversation_id"] = active_id
            st.rerun()
        chat_search = st.text_input("Search chats", placeholder="Search past questions...").strip().lower()
        for chat_id, chat in reversed(list(chats.items())):
            searchable = " ".join(
                [chat.get("title", "")] + [m.get("content", "") for m in chat.get("messages", [])]
            ).lower()
            if chat_search and chat_search not in searchable:
                continue
            if st.button(
                f"🗨 {chat.get('title', 'Conversation')[:34]}",
                key=f"select_chat_{chat_id}", use_container_width=True,
            ):
                st.session_state["active_conversation_id"] = chat_id
                st.rerun()
    if not active_id or active_id not in chats:
        active_id = uuid4().hex
        chats[active_id] = {"title": "New conversation", "messages": []}
        st.session_state["active_conversation_id"] = active_id
    chat = chats[active_id]
    with main_col:
        st.markdown('<div class="conversation-shell">', unsafe_allow_html=True)
        speaking_now = bool(chat["messages"] and chat["messages"][-1].get("role") == "assistant" and not chat["messages"][-1].get("streamed"))
        st.markdown(
            '<div class="conversation-heading">' + _robot_avatar_html(speaking_now) +
            '<div><h2 style="margin:0">My Chatbot</h2><span>Ask follow-ups and keep the context in this chat.</span></div></div>',
            unsafe_allow_html=True,
        )
        if not chunks:
            st.info("Upload one or more PDF/TXT files on Home to start a document conversation.")
        for idx, message in enumerate(chat["messages"]):
            if message["role"] == "user":
                with st.chat_message("user", avatar="🧑‍💻"):
                    st.markdown(message["content"])
                continue
            with st.chat_message("assistant", avatar="🤖"):
                payload = message.get("payload")
                if not message.get("streamed") and idx == len(chat["messages"]) - 1:
                    def token_stream():
                        for word in message["content"].split():
                            time.sleep(0.025)
                            yield word + " "
                    st.write_stream(token_stream())
                    message["streamed"] = True
                else:
                    st.markdown(message["content"])
                if payload:
                    result = payload["result"]
                    if result.best_candidate:
                        chunk = result.best_candidate.chunk
                        source = _format_source_label(chunk.source_file, chunk.page)
                        st.caption(f"📄 Source: {source} · Confidence: {result.confidence:.1%}")
                        with st.expander("View cited passage"):
                            st.markdown(_render_highlighted_passage(
                                chunk.text, result.best_candidate.start_char, result.best_candidate.end_char
                            ), unsafe_allow_html=True)
                    _render_speech_button(result.answer, key_suffix=f"chat-{active_id}-{idx}")
        with st.popover("🎙 Ask by voice"):
            chat_voice_language = st.selectbox(
                "Spoken language", ["Auto detect", "English", "हिन्दी"], key="chat_voice_language"
            )
            try:
                from streamlit_mic_recorder import mic_recorder
                chat_audio = mic_recorder(
                    start_prompt="🎙 Start recording", stop_prompt="⏹ Stop recording",
                    just_once=True, use_container_width=True, key="chat_voice_audio",
                )
                if chat_audio and st.button("Transcribe & send", key="chat_transcribe_send", type="primary"):
                    transcript = _transcribe_voice(chat_audio.get("bytes", b""), chat_voice_language)
                    if transcript.strip():
                        _execute_query(
                            question_text=transcript.strip(), chunks=chunks, retriever_key=retriever_key,
                            dense_model_name=dense_model_name, use_reranker=use_reranker, reader=reader,
                            top_k=top_k, confidence_threshold=confidence_threshold, null_threshold=null_threshold,
                        )
                        st.rerun()
                    else:
                        st.warning("I couldn't hear a clear question. Please record again.")
            except ImportError:
                st.info("Install microphone support with `python -m pip install -r requirements.txt`.")
        with st.form(f"chat_form_{active_id}", clear_on_submit=True):
            qcol, sendcol = st.columns([5.5, 1.4])
            with qcol:
                prompt = st.text_input("Your message", placeholder="Ask a follow-up about your documents…", label_visibility="collapsed")
            with sendcol:
                submitted = st.form_submit_button("Send", type="primary", use_container_width=True)
        if submitted:
            if not chunks:
                st.warning("Upload at least one readable PDF/TXT document before asking a question.")
            elif prompt.strip():
                _execute_query(
                    question_text=prompt.strip(), chunks=chunks, retriever_key=retriever_key,
                    dense_model_name=dense_model_name, use_reranker=use_reranker, reader=reader,
                    top_k=top_k, confidence_threshold=confidence_threshold, null_threshold=null_threshold,
                )
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
def _render_result(
    payload: dict[str, Any],
    doc_count: int,
    total_chunks: int,
) -> bool:
    """Render AI Answer Card, citations, chunk visualization, actions, and Intelligence Panel.

    Returns True if the user clicked 'Regenerate'.
    """
    result: PipelineResult = payload["result"]
    latency_ms: float = payload["latency_ms"]
    token_count: int = payload["token_count"]
    retrieved_count: int = payload["retrieved_count"]

    card_cls = "answer-card" if result.found else "answer-card not-found"
    label = "Extracted Answer" if result.found else "No Reliable Answer Found"
    safe_answer = html.escape(result.answer)

    st.markdown(
        f'<div class="{card_cls}">'
        f'<div class="answer-label">{label} {_confidence_badge_html(result.confidence)}</div>'
        f'<div class="answer-text">{safe_answer}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    _render_speech_button(result.answer, key_suffix=str(abs(hash(result.question))))

    # Action buttons: Copy, Download, Regenerate
    a1, a2, a3 = st.columns(3)
    with a1:
        _render_copy_button(result.answer, key_suffix=str(abs(hash(result.question))))
    with a2:
        src_citation = (
            _format_source_label(
                result.best_candidate.chunk.source_file,
                result.best_candidate.chunk.page,
            )
            if result.best_candidate
            else "N/A"
        )
        export_md = (
            f"# Question\n{result.question}\n\n"
            f"# Answer\n{result.answer}\n\n"
            f"- **Confidence:** {result.confidence:.1%}\n"
            f"- **Source:** {src_citation}\n"
            f"- **Retriever:** {result.retriever_name.upper()}\n"
            f"- **Passage:** {result.best_candidate.chunk.text if result.best_candidate else ''}\n"
        )
        st.download_button(
            "⬇️ Download Answer (.md)",
            data=export_md,
            file_name="qa_answer.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with a3:
        regenerate_clicked = st.button("🔄 Regenerate", use_container_width=True)

    st.progress(min(max(float(result.confidence), 0.0), 1.0))

    # Source citations + passage
    if result.best_candidate is not None:
        bc = result.best_candidate
        chunk_num = bc.chunk.chunk_id.split("::")[-1].replace("c", "Chunk #")
        page_str = f"Page {bc.chunk.page}" if bc.chunk.page is not None else "Full Text"
        st.markdown(
            f"**Source Citation:** `{bc.chunk.source_file}` · `{page_str}` · "
            f"`{chunk_num}` (`{bc.chunk.chunk_id}`)"
        )
        st.markdown(
            _render_highlighted_passage(bc.chunk.text, bc.start_char, bc.end_char),
            unsafe_allow_html=True,
        )

    # AI Intelligence Panel
    with st.expander("🧠 AI Intelligence & Retrieval Telemetry Panel", expanded=True):
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("Confidence", f"{result.confidence:.1%}")
        with m2:
            st.metric("Response Time", f"{latency_ms:.0f} ms")
        with m3:
            st.metric("Token Usage", f"{token_count} tok")
        with m4:
            st.metric("Indexed Docs", f"{doc_count} ({total_chunks} ch)")
        with m5:
            st.metric("Retrieved Chunks", f"{retrieved_count}")

        # Retrieved Chunks Visualization
        all_candidates = (
            [result.best_candidate] + result.alternatives
            if result.best_candidate is not None
            else []
        )
        if all_candidates:
            viz_rows = [
                {
                    "Chunk": c.chunk.chunk_id,
                    "Retriever (Norm)": round(c.normalized_retriever_score, 3),
                    "Reader Conf": round(c.confidence, 3),
                    "Combined": round(c.combined_score, 3),
                    "[CLS] Margin": round(c.score_diff, 2),
                }
                for c in all_candidates
            ]
            viz_df = pd.DataFrame(viz_rows)
            v_left, v_right = st.columns([1.2, 1])
            with v_left:
                fig, ax = plt.subplots(figsize=(5.5, 2.7))
                y = range(len(viz_df))
                ax.barh(
                    [i - 0.15 for i in y],
                    viz_df["Retriever (Norm)"],
                    height=0.28,
                    label="Retriever",
                    color="#6366f1",
                )
                ax.barh(
                    [i + 0.15 for i in y],
                    viz_df["Reader Conf"],
                    height=0.28,
                    label="Reader Conf",
                    color="#a855f7",
                )
                ax.set_yticks(list(y))
                ax.set_yticklabels(viz_df["Chunk"], fontsize=8)
                ax.invert_yaxis()
                ax.set_xlim(0, 1.05)
                ax.set_title("Retrieved Chunks Score Comparison", fontsize=10, fontweight="bold")
                ax.legend(fontsize=8, loc="lower right")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with v_right:
                st.dataframe(viz_df, use_container_width=True, hide_index=True)

    # Expandable Source Passages (Top-3 Alternatives)
    if result.alternatives:
        with st.expander(f"📚 Top-{len(result.alternatives)} Alternative Source Passages", expanded=False):
            for idx, alt in enumerate(result.alternatives, start=1):
                src_label = _format_source_label(alt.chunk.source_file, alt.chunk.page)
                st.markdown(
                    f"**#{idx}: {alt.answer_text or '(empty span)'}**  \n"
                    f"Source: `{src_label}` (`{alt.chunk.chunk_id}`) | "
                    f"Confidence: `{alt.confidence:.1%}` | Combined: `{alt.combined_score:.4f}`"
                )
                st.markdown(
                    _render_highlighted_passage(alt.chunk.text, alt.start_char, alt.end_char),
                    unsafe_allow_html=True,
                )
                if idx < len(result.alternatives):
                    st.divider()

    return regenerate_clicked


def _render_features_page(
    chunks: list[TextChunk],
    page_counts: dict[str, int],
    file_previews: dict[str, str],
) -> None:
    """Render architecture features and searchable document chunk explorer."""
    st.markdown(
        '<div class="glass-card">'
        "<h3>✨ System Features & Architecture</h3>"
        "<p>100% offline two-stage <strong>Retriever + Fine-Tuned DistilBERT Reader</strong> "
        "engineered for CPU-only laptops.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            '<div class="glass-card">'
            "<h4>🔍 Hybrid Retrieval + Reranking</h4>"
            "<p>Fuses <strong>BM25</strong> keywords and <strong>Dense MiniLM/BGE</strong> "
            "semantics via Reciprocal Rank Fusion with optional Cross-Encoder reranking.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="glass-card">'
            "<h4>🧠 Fine-Tuned DistilBERT</h4>"
            "<p>Fine-tuned on SQuAD v1.1 (256 tokens, 128 stride) with INT8 CPU "
            "quantization option and <code>[CLS]</code> margin calibration.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            '<div class="glass-card">'
            "<h4>📄 Smart PDF Ingestion</h4>"
            "<p>Multi-page <code>pdfplumber</code> parsing, table extraction, optional OCR "
            "fallback, hyphen repair, and sentence-aware chunking.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.subheader("📄 Uploaded Document Explorer")
    if not chunks:
        st.info("Upload PDF/TXT files on the Home page (or enable sample docs) to inspect chunks.")
        return

    summary_rows = [
        {
            "Document": fname,
            "Pages": page_counts.get(fname, 0),
            "Chunks": sum(1 for c in chunks if c.source_file == fname),
            "Words": sum(len(c.text.split()) for c in chunks if c.source_file == fname),
        }
        for fname in sorted({c.source_file for c in chunks})
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    if file_previews:
        selected_doc = st.selectbox("Preview extracted text", options=list(file_previews.keys()))
        st.text_area("Extracted Preview", value=file_previews[selected_doc], height=180, disabled=True)

    kw = st.text_input("Filter chunks by keyword", placeholder="Search chunk text...").strip().lower()
    filtered = [c for c in chunks if kw in c.text.lower()] if kw else chunks
    st.caption(f"Showing {min(len(filtered), 25)} of {len(filtered)} matching chunk(s).")
    for chunk in filtered[:25]:
        src = _format_source_label(chunk.source_file, chunk.page)
        with st.expander(f"`{chunk.chunk_id}` | {src} ({len(chunk.text.split())} words)"):
            st.write(chunk.text)


def _render_analytics_page() -> None:
    """Render live session analytics + offline evaluation benchmarks from report/."""
    st.markdown(
        '<div class="glass-card">'
        "<h3>📊 Analytics & Benchmark Dashboard</h3>"
        "<p>Live session query telemetry alongside SQuAD & Retriever evaluation results.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    history: list[dict[str, Any]] = st.session_state["history"]
    total_q = len(history)
    success_rate = (
        100.0 * sum(1 for h in history if h["found"]) / total_q if total_q else 0.0
    )
    avg_lat = sum(h["latency_ms"] for h in history) / total_q if total_q else 0.0
    avg_conf = 100.0 * sum(h["confidence"] for h in history) / total_q if total_q else 0.0

    # Read Recall@3 from report if available
    ret_csv = DEFAULT_CONFIG.report_dir / "retriever_evaluation.csv"
    retrieval_acc = "N/A"
    if ret_csv.exists():
        ret_df = pd.read_csv(ret_csv)
        if "recall@3" in ret_df.columns and not ret_df.empty:
            retrieval_acc = f"{ret_df['recall@3'].max():.1f}% (R@3)"

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.metric("Query Success Rate", f"{success_rate:.1f}%" if total_q else "—")
    with a2:
        st.metric("Avg Response Time", f"{avg_lat:.0f} ms" if total_q else "—")
    with a3:
        st.metric("Retrieval Accuracy", retrieval_acc)
    with a4:
        st.metric("Avg Confidence", f"{avg_conf:.1f}%" if total_q else "—")

    if history:
        st.subheader("Session Confidence Score Distribution")
        confs = [h["confidence"] * 100.0 for h in history]
        fig, ax = plt.subplots(figsize=(7.5, 3.0))
        ax.hist(confs, bins=[0, 20, 40, 60, 80, 100], color="#6366f1", edgecolor="white")
        ax.set_xlabel("Reader Confidence (%)")
        ax.set_ylabel("Query Count")
        ax.set_title("Confidence Distribution Across Session Queries", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Ask a few questions on the Home tab to populate live session confidence charts.")

    st.divider()
    st.subheader("Offline Evaluation Reports (`report/`)")
    report_dir = DEFAULT_CONFIG.report_dir
    artifacts = [
        ("Reader Evaluation (SQuAD)", report_dir / "reader_evaluation.csv", report_dir / "reader_comparison.png"),
        ("Retriever Evaluation (Recall@K)", report_dir / "retriever_evaluation.csv", report_dir / "retriever_comparison.png"),
        ("End-to-End Pipeline", report_dir / "pipeline_evaluation.csv", report_dir / "pipeline_comparison.png"),
    ]
    found_any = False
    for title, csv_path, png_path in artifacts:
        if not csv_path.exists() and not png_path.exists():
            continue
        found_any = True
        st.markdown(f"**{title}**")
        c_left, c_right = st.columns([1, 1.2])
        with c_left:
            if csv_path.exists():
                st.dataframe(pd.read_csv(csv_path), use_container_width=True, hide_index=True)
        with c_right:
            if png_path.exists():
                st.image(str(png_path), use_column_width=True)

    if not found_any:
        st.info("Run `python src/evaluate.py --quick` to generate evaluation tables and PNG charts.")


def _render_pricing_page() -> None:
    """Render transparent local/open-source pricing overview."""
    st.markdown(
        '<div class="hero-section">'
        '<div class="ai-orb">💎</div>'
        '<div class="hero-title">100% Free &amp; Offline Forever.</div>'
        '<p class="hero-subtitle">Zero API keys, zero cloud subscriptions, and full data privacy on your own CPU laptop.</p>'
        "</div>",
        unsafe_allow_html=True,
    )
    p1, p2 = st.columns(2)
    with p1:
        st.markdown(
            '<div class="glass-card">'
            "<h3>🎓 Local Student Edition — $0 / month</h3>"
            "<ul>"
            "<li>Unlimited PDF &amp; TXT uploads</li>"
            "<li>Hybrid BM25 + Dense MiniLM retrieval</li>"
            "<li>Fine-tuned DistilBERT extractive reader</li>"
            "<li>Runs completely offline on CPU</li>"
            "</ul>"
            "</div>",
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            '<div class="glass-card">'
            "<h3>🚫 External Cloud APIs — Not Required</h3>"
            "<ul>"
            "<li>No OpenAI / Gemini / Anthropic tokens</li>"
            "<li>No Pinecone / hosted vector DB fees</li>"
            "<li>Your documents never leave your machine</li>"
            "<li>Reproducible with pinned open-source libraries</li>"
            "</ul>"
            "</div>",
            unsafe_allow_html=True,
        )


def _render_login_page() -> None:
    """Render lightweight local session profile switcher (no external auth)."""
    st.markdown(
        '<div class="glass-card">'
        "<h3>👤 Local Workspace Profile</h3>"
        "<p>No account or cloud sign-in is required. Set a display name for your local demo session.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    with st.form("local_login_form"):
        name = st.text_input("Student / Presenter Name", placeholder="e.g., B.Tech AI/ML Student")
        submitted = st.form_submit_button("Continue Locally", type="primary")
        if submitted:
            st.session_state["logged_in_user"] = name.strip() or "Guest"
            st.session_state["active_page"] = "Home"
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="My Chatbot | Your AI Assistant is Here",
        page_icon="✦",
        layout="wide",
    )

    st.session_state.setdefault("active_page", "Home")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("question_input", "")
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("logged_in_user", None)
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("uploaded_payloads", ())
    st.session_state.setdefault("dark_theme", True)
    st.session_state.setdefault("voice_language", "English")
    st.session_state.setdefault("assistant_language", "English")
    st.session_state.setdefault("conversations", {})
    st.session_state.setdefault("active_conversation_id", None)

    # --- Sidebar Advanced Pipeline Settings ---
    with st.sidebar:
        st.markdown("#### AI Controls")
        status_placeholder = st.empty()
        retriever_label = st.selectbox(
            "Retriever Model",
            options=list(RETRIEVER_LABELS.keys()),
            index=0,
        )
        retriever_key = RETRIEVER_LABELS[retriever_label]

        dense_model_name = DEFAULT_CONFIG.dense_model_name
        if retriever_key in ("hybrid", "dense"):
            dense_model_name = st.selectbox(
                "Embedding Model",
                options=list(DENSE_MODELS),
                index=0,
            )

        use_reranker = st.toggle("Cross-Encoder Reranking", value=False)
        top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=4)

        chunk_size = st.slider(
            "Chunk Size (words)", min_value=100, max_value=350, value=200, step=25
        )
        chunk_overlap = st.slider(
            "Chunk Overlap (words)",
            min_value=0,
            max_value=min(100, chunk_size - 25),
            value=min(50, chunk_size - 25),
            step=10,
        )
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=0.9,
            value=float(DEFAULT_CONFIG.confidence_threshold),
            step=0.05,
        )

        with st.expander("⚙️ Advanced Settings", expanded=False):
            sentence_aware = st.toggle(
                "Sentence-Aware Chunking",
                value=DEFAULT_CONFIG.sentence_aware_chunking,
            )
            quantize_cpu = st.toggle("INT8 Quantized CPU Reader", value=False)
            enable_null_margin = st.toggle("Enforce [CLS] Margin Filter", value=False)
            null_threshold = (
                st.slider("Min [CLS] Margin", min_value=-5.0, max_value=5.0, value=0.0, step=0.5)
                if enable_null_margin
                else None
            )
            dark_theme = st.toggle("Dark Theme", key="dark_theme")

        use_sample_docs = st.checkbox("Use built-in sample docs (data/raw/)", value=True)
        if st.button("Clear Question History", use_container_width=True):
            st.session_state["history"] = []
            st.session_state["last_result"] = None
            st.session_state["conversations"] = {}
            st.session_state["active_conversation_id"] = None
            st.rerun()
        st.markdown(
            '<div class="sidebar-footer">🚀 &nbsp; Smart · Fast · Helpful</div>',
            unsafe_allow_html=True,
        )

    # Apply dynamic Light/Dark CSS after reading theme toggle
    st.markdown(_build_theme_css(dark_theme), unsafe_allow_html=True)
    if st.session_state.get("active_page") == "Home":
        st.markdown(
            """
            <style>
              section[data-testid="stSidebar"],
              [data-testid="stSidebarCollapsedControl"] { display:none !important; }
              .stApp::after { left:0 !important; }
              .block-container {
                max-width:1320px !important;
                padding-top:.8rem !important;
                padding-left:1.1rem !important;
                padding-right:1.1rem !important;
              }
            </style>
            """,
            unsafe_allow_html=True,
        )

    # Load cached reader
    reader = load_qa_reader(quantize_cpu=quantize_cpu)

    # --- Top Navbar ---
    active_page = _render_top_navbar()

    # --- Sync uploaded files across pages ---
    if active_page == "Home":
        drop_files = st.session_state.get("main_file_uploader")
        if drop_files:
            st.session_state["uploaded_payloads"] = tuple(
                (f.name, f.getvalue()) for f in drop_files
            )
        elif "main_file_uploader" in st.session_state and not drop_files:
            st.session_state["uploaded_payloads"] = ()

    payloads: tuple[tuple[str, bytes], ...] = ()
    if st.session_state["uploaded_payloads"]:
        payloads = st.session_state["uploaded_payloads"]
    elif use_sample_docs:
        payloads = _load_sample_payloads()

    chunks: list[TextChunk] = []
    page_counts: dict[str, int] = {}
    file_previews: dict[str, str] = {}
    doc_warnings: list[str] = []

    if payloads:
        with st.spinner("Extracting text and chunking documents..."):
            raw_chunks, doc_warnings, page_counts, file_previews = process_documents(
                payloads,
                chunk_size=chunk_size,
                overlap=chunk_overlap,
                sentence_aware=sentence_aware,
            )
            chunks = _deserialize_chunks(raw_chunks)

    doc_count = sum(1 for cnt in page_counts.values() if cnt > 0)
    status_placeholder.markdown(
        '<div class="status-pill">'
        '<span class="status-dot"></span>'
        f"<span>Live · {html.escape(retriever_key.upper())} "
        f"{'+ Rerank ' if use_reranker else ''}· {doc_count} docs / {len(chunks)} chunks</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    if active_page == "Chat":
        _render_conversation_page(
            chunks, retriever_key, dense_model_name, use_reranker, reader,
            top_k, confidence_threshold, null_threshold, doc_count,
        )
        return
    if active_page == "Features":
        _render_features_page(chunks, page_counts, file_previews)
        return
    if active_page == "Analytics":
        _render_analytics_page()
        return
    if active_page == "Pricing":
        _render_pricing_page()
        return
    if active_page == "Login":
        _render_login_page()
        return

    # --- Home Dashboard: Hero + Rounded Chat Bar + Drag-and-Drop + Suggestions ---
    hero_left, hero_right = st.columns([1.0, 1.08], gap="small")
    with hero_left:
        st.markdown(
            '<div class="mascot-stage">'
            '<span class="mascot-spark one">✦</span><span class="mascot-spark two">✧</span>'
            '<div class="mascot-orbit"></div>' + _robot_avatar_html() +
            '</div>',
            unsafe_allow_html=True,
        )
    with hero_right:
        st.markdown(
            '<div class="hero-copy">'
            '<div class="hero-title">Your AI Assistant<br><span>is Here</span></div>'
            '<p class="hero-subtitle">Ask in English or Hindi by voice or text. Get grounded answers '
            'from your documents, with citations, confidence metrics, and a spoken reply.</p>'
            '<div class="hero-badges"><span class="hero-badge">🎙 Voice Support</span>'
            '<span class="hero-badge">▤ Document Aware</span>'
            '<span class="hero-badge">✓ Highly Accurate</span></div></div>',
            unsafe_allow_html=True,
        )

    if st.session_state["pending_prompt"]:
        st.session_state["question_input"] = st.session_state["pending_prompt"]
        auto_run_prompt = st.session_state["pending_prompt"]
        st.session_state["pending_prompt"] = None
    else:
        auto_run_prompt = None

    # Large Rounded Chat Input Box
    col_mic, col_input, col_send = st.columns([0.9, 7.1, 2.0])
    with col_mic:
        st.markdown('<span class="chat-shell-hook"></span>', unsafe_allow_html=True)
        with st.popover("🎙", help="Record a question in English or Hindi"):
            st.markdown("**Voice Chat · English / हिन्दी**")
            st.selectbox(
                "Assistant reply language",
                options=["English", "हिन्दी"],
                key="assistant_language",
            )
            voice_language = st.selectbox(
                "Spoken question language", ["Auto detect", "English", "हिन्दी"], key="voice_language"
            )
            st.markdown(
                '<div class="voice-capture-wave" aria-label="Voice waveform">'
                + "".join("<span></span>" for _ in range(15)) + "</div>",
                unsafe_allow_html=True,
            )
            recorded_audio = None
            try:
                from streamlit_mic_recorder import mic_recorder
                recorded_audio = mic_recorder(
                    start_prompt="🎙 Start recording",
                    stop_prompt="⏹ Stop recording",
                    just_once=True,
                    use_container_width=True,
                    key="voice_audio",
                )
            except ImportError:
                st.info("Install microphone support with `python -m pip install -r requirements.txt`.")
            if recorded_audio and st.button("Transcribe & Ask ✨", key="transcribe_voice", type="primary"):
                try:
                    audio_bytes = recorded_audio.get("bytes", b"")
                    transcript = _transcribe_voice(audio_bytes, voice_language)
                    if transcript:
                        st.session_state["pending_prompt"] = transcript
                        st.rerun()
                    else:
                        st.warning("I couldn't hear a clear question. Please record again.")
                except Exception as exc:
                    st.error(f"Voice recognition failed: {exc}")
    with col_input:
        question = st.text_input(
            "Ask a question",
            key="question_input",
            placeholder="Ask anything about your documents...",
            label_visibility="collapsed",
        )
    with col_send:
        send_clicked = st.button("Send ➤", type="primary", use_container_width=True)

    # Drag-and-Drop Upload Area & Uploaded Document Preview
    with st.expander("📂 Drag & Drop PDF / TXT Documents & Preview", expanded=False):
        st.markdown('<span class="upload-shell-hook"></span>', unsafe_allow_html=True)
        st.file_uploader(
            "Drop multiple PDF or TXT files here",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="main_file_uploader",
        )
        if file_previews:
            prev_file = st.selectbox(
                "Uploaded Document Preview", options=list(file_previews.keys())
            )
            st.text_area(
                "Extracted Text Preview",
                value=file_previews[prev_file],
                height=140,
                disabled=True,
            )

    for msg in doc_warnings:
        st.warning(msg)

    if chunks:
        active_files = [name for name, cnt in page_counts.items() if cnt > 0]
        chips_html = "".join(f'<span class="doc-chip">📄 {html.escape(fn)}</span>' for fn in active_files)
        st.markdown(
            f'<div style="text-align:center;margin:0.35rem 0 0.45rem 0;">'
            f"{chips_html}"
            f'<span class="doc-chip">🧩 {len(chunks)} chunks indexed</span>'
            "</div>",
            unsafe_allow_html=True,
        )

    # Dynamic Suggestion Cards grounded in uploaded documents
    cards = _generate_suggested_questions(chunks)
    s_cols = st.columns(5)
    for idx, (col, card) in enumerate(zip(s_cols, cards)):
        with col:
            st.markdown('<span class="suggestion-card-hook"></span>', unsafe_allow_html=True)
            card_label = f"{card['icon']}  {card['title']}\n\n{card['subtitle']}"
            if st.button(card_label, key=f"suggestion_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = card["prompt"]
                st.rerun()

    # Execute Query
    active_query = auto_run_prompt or (question.strip() if send_clicked else "")
    if send_clicked or auto_run_prompt:
        if not payloads or not chunks:
            st.warning("Please upload at least one readable PDF or TXT document first.")
        elif not active_query:
            st.warning("Please enter a question before clicking Send.")
        else:
            _execute_query(
                question_text=active_query,
                chunks=chunks,
                retriever_key=retriever_key,
                dense_model_name=dense_model_name,
                use_reranker=use_reranker,
                reader=reader,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
                null_threshold=null_threshold,
            )
            st.session_state["active_page"] = "Chat"
            st.rerun()

    # Render Result + Handle Regenerate
    if st.session_state["last_result"] is not None:
        regen = _render_result(
            st.session_state["last_result"],
            doc_count=doc_count,
            total_chunks=len(chunks),
        )
        if regen and chunks:
            last_q = st.session_state["last_result"]["result"].question
            _execute_query(
                question_text=last_q,
                chunks=chunks,
                retriever_key=retriever_key,
                dense_model_name=dense_model_name,
                use_reranker=use_reranker,
                reader=reader,
                top_k=top_k,
                confidence_threshold=confidence_threshold,
                null_threshold=null_threshold,
            )
            st.rerun()

    # Searchable Chat History
    if st.session_state["history"]:
        st.divider()
        h_col1, h_col2 = st.columns([2, 1])
        with h_col1:
            st.subheader("💬 Chat History")
        with h_col2:
            history_search = st.text_input(
                "Search conversations",
                placeholder="🔍 Search past Q&A...",
                label_visibility="collapsed",
            ).strip().lower()

        filtered_history = [
            item
            for item in st.session_state["history"]
            if not history_search
            or history_search in item["question"].lower()
            or history_search in item["answer"].lower()
            or history_search in item["source"].lower()
        ]
        for idx, item in enumerate(filtered_history, start=1):
            status_icon = "✅" if item["found"] else "⚠️"
            with st.expander(
                f"{status_icon} Q{idx}: {item['question']}  "
                f"({item['confidence']:.1%} | {item['retriever']} | {item['latency_ms']:.0f} ms)",
                expanded=False,
            ):
                st.markdown(f"**Answer:** {item['answer']}")
                st.caption(
                    f"Source: `{item['source']}` | Retriever: `{item['retriever']}` | "
                    f"Confidence: `{item['confidence']:.1%}` | Tokens: `{item['tokens']}`"
                )


if __name__ == "__main__":
    main()


