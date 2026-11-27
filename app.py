import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import base64
import json
import glob
import os
import re
import joblib
from datetime import datetime
from scipy.stats import spearmanr, kruskal, chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF
from database import init_db, simpan_prediksi, ambil_riwayat

# Inisialisasi Database SQLite
init_db()

# 1. Konfigurasi Halaman Full-Width
st.set_page_config(
    page_title="Analitik Medsos — BRIDA Surabaya",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. State Tema & Tab Navigasi
if "is_light" not in st.session_state:
    st.session_state.is_light = False

if "active_tab" not in st.session_state:
    st.session_state.active_tab = "performa"

DARK_THEME = {
    "bg_main": "#070D19",
    "bg_card": "#0F172A",
    "bg_card_alt": "rgba(15, 23, 42, 0.85)",
    "bg_eval": "linear-gradient(135deg, #0E172A 0%, #152238 100%)",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "border": "rgba(255, 255, 255, 0.12)",
    "card_shadow": "none",
    "grid_color": "rgba(255, 255, 255, 0.06)",
    "plotly_template": "plotly_dark",
    "hero_overlay": "linear-gradient(105deg, rgba(7, 13, 25, 0.88) 0%, rgba(15, 23, 42, 0.68) 55%, rgba(230, 57, 70, 0.22) 100%)",
    "hero_fallback_bg": """
        radial-gradient(circle at 18% 50%, rgba(56, 189, 248, 0.16) 0%, transparent 52%),
        radial-gradient(circle at 75% 35%, rgba(99, 102, 241, 0.12) 0%, transparent 50%),
        linear-gradient(135deg, #0F1A2E 0%, #091120 60%, #070D19 100%)
    """,
    "nav_inactive_bg": "rgba(255, 255, 255, 0.06)",
    "nav_inactive_text": "#CBD5E1",
    "nav_inactive_border": "rgba(255, 255, 255, 0.10)",
    "nav_inactive_hover": "rgba(255, 255, 255, 0.12)",
    "nav_active_bg": "linear-gradient(90deg, #E63946 0%, #DC2626 100%)",
    "nav_active_text": "#FFFFFF",
    "nav_active_border": "#E63946",
    "nav_active_shadow": "0 4px 16px rgba(230, 57, 70, 0.38)",
    "clock_bg": "rgba(15, 23, 42, 0.85)",
    "clock_text": "#E2E8F0",
    "input_bg": "#FFFFFF",
    "input_text": "#0F172A",
    "input_border": "#CBD5E1"
}

LIGHT_THEME = {
    "bg_main": "#F8FAFC",
    "bg_card": "#FFFFFF",
    "bg_card_alt": "#FFFFFF",
    "bg_eval": "linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%)",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "border": "#E2E8F0",
    "card_shadow": "0 4px 12px rgba(15, 23, 42, 0.06)",
    "grid_color": "rgba(15, 23, 42, 0.08)",
    "plotly_template": "plotly_white",
    "hero_overlay": "linear-gradient(105deg, rgba(7, 13, 25, 0.88) 0%, rgba(15, 23, 42, 0.72) 55%, rgba(230, 57, 70, 0.26) 100%)",
    "hero_fallback_bg": """
        radial-gradient(circle at 18% 50%, rgba(56, 189, 248, 0.22) 0%, transparent 52%),
        radial-gradient(circle at 75% 35%, rgba(230, 57, 70, 0.20) 0%, transparent 50%),
        linear-gradient(135deg, #0F1A2E 0%, #1E293B 60%, #0F172A 100%)
    """,
    "nav_inactive_bg": "rgba(15, 23, 42, 0.05)",
    "nav_inactive_text": "#475569",
    "nav_inactive_border": "rgba(15, 23, 42, 0.08)",
    "nav_inactive_hover": "rgba(15, 23, 42, 0.10)",
    "nav_active_bg": "linear-gradient(90deg, #E63946 0%, #DC2626 100%)",
    "nav_active_text": "#FFFFFF",
    "nav_active_border": "#E63946",
    "nav_active_shadow": "0 4px 14px rgba(230, 57, 70, 0.30)",
    "clock_bg": "#FFFFFF",
    "clock_text": "#0F172A",
    "input_bg": "#FFFFFF",
    "input_text": "#0F172A",
    "input_border": "#CBD5E1"
}

# Gunakan state sebelum render widget agar sinkron pada siklus rerun
theme = LIGHT_THEME if st.session_state.is_light else DARK_THEME

# 3. TOP NAVBAR 1 BARIS (GAYA LUMIO): BRAND | MENU NAVIGASI | THEME SWITCHER & JAM WIB
nav_left, nav_mid, nav_right = st.columns([2.4, 4.6, 2.2], vertical_alignment="center")

with nav_left:
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:11px; white-space:nowrap;">
            <div style="width:38px; height:38px; background:linear-gradient(135deg, #E63946 0%, #991B1B 100%);
                        border-radius:50%; display:flex; align-items:center; justify-content:center;
                        font-weight:800; font-size:1.1rem; color:#FFFFFF; flex-shrink:0;
                        box-shadow:0 0 14px rgba(230, 57, 70, 0.42);">
                📊
            </div>
            <div>
                <div style="font-weight:700; font-size:1.02rem; letter-spacing:0.5px; line-height:1.18;">ANALITIK MEDSOS</div>
                <div style="font-size:0.68rem; opacity:0.72; letter-spacing:1.1px;">BRIDA KOTA SURABAYA</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with nav_mid:
    m1, m2, m3 = st.columns(3, gap="small")
    with m1:
        if st.button(
            "Eksplorasi Performa",
            type="primary" if st.session_state.active_tab == "performa" else "secondary",
            use_container_width=True
        ):
            st.session_state.active_tab = "performa"
            st.rerun()
    with m2:
        if st.button(
            "Topik NMF & Hashtag",
            type="primary" if st.session_state.active_tab == "topik" else "secondary",
            use_container_width=True
        ):
            st.session_state.active_tab = "topik"
            st.rerun()
    with m3:
        if st.button(
            "Sentimen & Aspirasi",
            type="primary" if st.session_state.active_tab == "sentimen" else "secondary",
            use_container_width=True
        ):
            st.session_state.active_tab = "sentimen"
            st.rerun()

with nav_right:
    r_theme, r_clock = st.columns([1.05, 1.35], vertical_alignment="center", gap="small")
    with r_theme:
        t_moon, t_sw, t_sun = st.columns([0.55, 1.0, 0.55], vertical_alignment="center", gap="small")
        with t_moon:
            st.markdown("<div style='text-align:right; font-size:0.95rem; line-height:1;'>🌙</div>", unsafe_allow_html=True)
        with t_sw:
            is_light_val = st.toggle(
                "Theme",
                value=st.session_state.is_light,
                key="theme_toggle",
                label_visibility="collapsed"
            )
            if is_light_val != st.session_state.is_light:
                st.session_state.is_light = is_light_val
                st.rerun()
        with t_sun:
            st.markdown("<div style='text-align:left; font-size:0.95rem; line-height:1;'>☀️</div>", unsafe_allow_html=True)

    with r_clock:
        clock_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@500;600&display=swap" rel="stylesheet">
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; }}
            body {{
                background: transparent;
                font-family: 'Outfit', sans-serif;
                display: flex;
                justify-content: flex-end;
                align-items: center;
                height: 36px;
                overflow: hidden;
            }}
            .clock-pill {{
                display: inline-flex;
                align-items: center;
                gap: 7px;
                font-size: 0.78rem;
                font-weight: 600;
                color: {theme['clock_text']};
                background: {theme['clock_bg']};
                border: 1px solid {theme['border']};
                padding: 6px 13px;
                border-radius: 999px;
                white-space: nowrap;
            }}
            .pulse-dot {{
                width: 7px;
                height: 7px;
                background: #34D399;
                border-radius: 50%;
                animation: pulse 1.8s infinite;
                flex-shrink: 0;
            }}
            @keyframes pulse {{
                0% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.75); }}
                70% {{ box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }}
                100% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }}
            }}
        </style>
        </head>
        <body>
            <div class="clock-pill">
                <span class="pulse-dot"></span>
                <span id="nav-clock">--:--:-- WIB</span>
            </div>
            <script>
                function updateNavClock() {{
                    const now = new Date();
                    const jam = now.toLocaleTimeString('id-ID', {{ hour12: false }});
                    document.getElementById('nav-clock').innerText = jam + ' WIB';
                }}
                setInterval(updateNavClock, 1000);
                updateNavClock();
            </script>
        </body>
        </html>
        """
        components.html(clock_html, height=38, scrolling=False)

# Ubah ke True jika ingin menampilkan foto banner_bg.jpg baru; False = latar gelap mulus tanpa garis tepi
USE_BANNER_IMAGE = False

def get_base64_image():
    if not USE_BANNER_IMAGE:
        return None, None
    kandidat_file = [
        "banner_bg.jpg",
        "banner_bg.png",
        "assetsbanner_bg.jpg",
        "assets/banner_bg.jpg",
        "assets/banner_bg.png"
    ]
    for path in kandidat_file:
        if os.path.exists(path):
            with open(path, "rb") as img_file:
                ext = "png" if path.endswith(".png") else "jpeg"
                return base64.b64encode(img_file.read()).decode(), ext
    return None, None

bg_base64, bg_ext = get_base64_image()

if bg_base64:
    banner_layer_css = f"""
        background-image: 
            {theme['hero_overlay']},
            url("data:image/{bg_ext};base64,{bg_base64}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    """
else:
    banner_layer_css = f"""
        background: {theme['hero_fallback_bg']};
    """

# 4. CSS Dinamis Full-Width, Top Navbar Lumio Style & Dark/Light Mode
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

    header[data-testid="stHeader"] {{ display: none !important; }}
    #MainMenu, footer {{ visibility: hidden !important; }}

    .stApp {{
        background-color: {theme['bg_main']} !important;
        color: {theme['text_primary']} !important;
        font-family: 'Outfit', sans-serif !important;
        transition: background-color 0.25s ease, color 0.25s ease;
    }}
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        background-color: {theme['bg_main']} !important;
    }}
    .block-container {{
        max-width: 100% !important;
        width: 100% !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        padding-top: 1.1rem !important;
        padding-bottom: 2.5rem !important;
    }}

    @keyframes fadeSlideUp {{
        from {{ opacity: 0; transform: translateY(16px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    .kpi-card {{
        background: {theme['bg_card']} !important;
        backdrop-filter: blur(12px);
        border: 1px solid {theme['border']} !important;
        box-shadow: {theme['card_shadow']} !important;
        border-radius: 24px;
        padding: 20px 22px;
        display: flex;
        align-items: center;
        gap: 16px;
        animation: fadeSlideUp 0.6s ease-out forwards;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }}
    .kpi-card:hover {{
        transform: translateY(-5px) scale(1.01);
        border-color: rgba(230, 57, 70, 0.55) !important;
        box-shadow: 0 12px 28px rgba(230, 57, 70, 0.15) !important;
    }}
    .kpi-icon-box {{
        width: 50px;
        height: 50px;
        border-radius: 16px;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.28);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.4rem;
        flex-shrink: 0;
    }}
    .kpi-icon-red {{
        background: rgba(230, 57, 70, 0.14);
        border: 1px solid rgba(230, 57, 70, 0.30);
    }}
    .kpi-val {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: {theme['text_primary']} !important;
        line-height: 1.1;
    }}
    .kpi-label {{
        font-family: 'Outfit', sans-serif;
        font-size: 0.78rem;
        font-weight: 500;
        color: {theme['text_secondary']} !important;
        letter-spacing: 0.6px;
        margin-top: 4px;
        text-transform: uppercase;
    }}

    /* Styling Pill Navbar Gaya Lumio (Glassmorphism halus & anti-wrap di layar 13-15 inci) */
    div[data-testid="stButton"] > button {{
        border-radius: 999px !important;
        padding: 8px 14px !important;
        min-height: 38px !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 0.86rem !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        transition: all 0.22s ease !important;
    }}
    div[data-testid="stButton"] > button[kind="secondary"] {{
        background: {theme['nav_inactive_bg']} !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid {theme['nav_inactive_border']} !important;
        box-shadow: none !important;
    }}
    div[data-testid="stButton"] > button[kind="secondary"] p,
    div[data-testid="stButton"] > button[kind="secondary"] span,
    div[data-testid="stButton"] > button[kind="secondary"] div {{
        color: {theme['nav_inactive_text']} !important;
        white-space: nowrap !important;
    }}
    div[data-testid="stButton"] > button[kind="secondary"]:hover {{
        background: {theme['nav_inactive_hover']} !important;
        border-color: rgba(230, 57, 70, 0.45) !important;
        transform: translateY(-1px);
    }}
    div[data-testid="stButton"] > button[kind="primary"] {{
        background: {theme['nav_active_bg']} !important;
        border: 1px solid {theme['nav_active_border']} !important;
        box-shadow: {theme['nav_active_shadow']} !important;
    }}
    div[data-testid="stButton"] > button[kind="primary"] p,
    div[data-testid="stButton"] > button[kind="primary"] span,
    div[data-testid="stButton"] > button[kind="primary"] div {{
        color: {theme['nav_active_text']} !important;
        white-space: nowrap !important;
    }}
    div[data-testid="stButton"] > button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(230, 57, 70, 0.48) !important;
    }}

    /* Rapatkan st.toggle di Top Navbar agar 🌙 [toggle] ☀️ sejajar vertikal & hemat ruang */
    div[data-testid="stToggle"] {{
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    div[data-testid="stToggle"] label {{
        margin: 0 !important;
        padding: 0 !important;
    }}

    textarea, .stTextArea textarea {{
        background-color: {theme['input_bg']} !important;
        color: {theme['input_text']} !important;
        caret-color: {theme['input_text']} !important;
        border-radius: 16px !important;
        border: 1px solid {theme['input_border']} !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 0.95rem !important;
    }}
    textarea::placeholder, .stTextArea textarea::placeholder {{
        color: #64748B !important;
        opacity: 1 !important;
    }}

    [data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stContainer"] > div {{
        background-color: {theme['bg_card']} !important;
        border-radius: 26px !important;
        border: 1px solid {theme['border']} !important;
        box-shadow: {theme['card_shadow']} !important;
        padding: 18px !important;
        transition: border-color 0.3s ease, background-color 0.25s ease;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:hover {{
        border-color: rgba(96, 165, 250, 0.45) !important;
    }}

    .eval-banner {{
        background: {theme['bg_eval']} !important;
        border: 1px solid {theme['border']} !important;
        box-shadow: {theme['card_shadow']} !important;
        border-radius: 22px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }}
    .eval-title {{
        font-family: 'Outfit', sans-serif;
        font-size: 1.05rem;
        font-weight: 700;
        color: {theme['text_primary']} !important;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .eval-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
    }}
    .eval-box {{
        background: {theme['bg_card']} !important;
        border: 1px solid {theme['border']} !important;
        border-radius: 16px;
        padding: 14px 18px;
    }}
    .eval-box-lbl {{
        font-size: 0.78rem;
        color: {theme['text_secondary']} !important;
        margin-bottom: 4px;
    }}
    .eval-box-val {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.65rem;
        font-weight: 700;
        color: {theme['text_primary']} !important;
    }}

    .stat-pill-box {{
        background: {theme['bg_card_alt']} !important;
        border: 1px solid {theme['border']} !important;
        border-radius: 14px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.85rem;
        color: {theme['text_primary']} !important;
    }}

    h1, h2, h3, h4, li, label, .stMarkdown p, .stCaption,
    [data-testid="stWidgetLabel"] p, [data-testid="stRadio"] label p {{
        font-family: 'Outfit', sans-serif !important;
        color: {theme['text_primary']} !important;
    }}
    .stCaption p {{
        color: {theme['text_secondary']} !important;
    }}
</style>
""", unsafe_allow_html=True)

# 5. Pemuatan & Pemrosesan JSON Nested -> df_posts & df_comments + Ekstraksi Fitur Statistik
def map_account_from_url(url, owner=""):
    u = f"{str(url).lower()} {str(owner).lower()}"
    if "bridasurabaya" in u:
        return "BRIDA Surabaya", "bridasurabaya"
    elif "bridajatim" in u:
        return "BRIDA Jatim", "bridajatim"
    elif "brin_indonesia" in u:
        return "BRIN Indonesia", "brin_indonesia"
    return "Lainnya", str(owner).lower()

def clean_nlp_text(text):
    text = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s?!.,]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def get_time_slot(hour):
    if 6 <= hour < 12:
        return "Pagi (06–11)"
    elif 12 <= hour < 15:
        return "Siang (12–14)"
    elif 15 <= hour < 19:
        return "Sore (15–18)"
    return "Malam (19–05)"

def safe_parse_json_items(filepath: str) -> list:
    with open(filepath, "r", encoding="utf-8-sig", errors="replace") as f:
        content = f.read().strip()
    if not content:
        return []
    try:
        payload = json.loads(content)
        return payload if isinstance(payload, list) else [payload]
    except json.JSONDecodeError:
        pass

    items = []
    decoder = json.JSONDecoder()
    idx = 0
    length = len(content)
    while idx < length and content[idx] in " \r\n\t[,":
        idx += 1
    while idx < length:
        try:
            obj, next_idx = decoder.raw_decode(content, idx)
            if isinstance(obj, dict):
                items.append(obj)
            elif isinstance(obj, list):
                items.extend(obj)
            idx = next_idx
            while idx < length and content[idx] in " \r\n\t,]":
                idx += 1
        except json.JSONDecodeError:
            break
    return items

@st.cache_data
def load_data():
    kandidat_json = [
        "dataset_instagram-scraper_2026-11-27_12-29-09-706.json",
        "dataset_instagram-scraper_2026-11-27_12-32-33-998.json",
        "assets/dataset_instagram-scraper_2026-11-27_12-29-09-706.json",
        "assets/dataset_instagram-scraper_2026-11-27_12-32-33-998.json"
    ]
    found_files = [p for p in kandidat_json if os.path.exists(p) and os.path.getsize(p) > 0]
    if not found_files:
        found_files = sorted([
            p for p in glob.glob("**/dataset_instagram-scraper_*.json", recursive=True)
            if os.path.getsize(p) > 0
        ])

    raw_items = []
    for fp in found_files:
        raw_items.extend(safe_parse_json_items(fp))

    admin_handles = {"bridasurabaya", "bridajatim", "brin_indonesia"}
    posts_list = []
    comments_list = []
    seen_post_ids = set()

    q_regex = re.compile(r"\?|apakah|bagaimana|gimana|kapan|dimana|di mana|berapa|nanya|tanya|info|syarat|cara|link|tautan", re.I)
    r_regex = re.compile(r"mohon|tolong|saran|harap|semoga|minta|usul|sebaiknya|perlu|ditingkatkan", re.I)
    cta_regex = re.compile(r"simak|cek|geser|salindia|slide|klik|daftar|kunjungi|ikuti|yuk|mari|selengkapnya|link|bio|komentar|tulis", re.I)
    info_regex = re.compile(r"\b\d{1,4}\b|januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|wib|http|www\.|bit\.ly|s\.id|linktr\.ee", re.I)

    for item in raw_items:
        pid = str(item.get("id") or item.get("shortCode") or "")
        if pid in seen_post_ids:
            continue
        seen_post_ids.add(pid)

        instansi, handle = map_account_from_url(item.get("inputUrl", ""), item.get("ownerUsername", ""))
        owner_uname = str(item.get("ownerUsername") or "").lower().strip()
        raw_likes = item.get("likesCount")
        likes_clean = np.nan if (raw_likes is None or raw_likes == -1) else float(raw_likes)
        comments_cnt = int(item.get("commentsCount") or 0)

        caption = str(item.get("caption") or "")
        hashtags = item.get("hashtags") or []
        if not isinstance(hashtags, list):
            hashtags = []

        coauthors = item.get("coauthorProducers") or []
        is_collab = "Collab" if (len(coauthors) > 0 or (owner_uname and owner_uname != handle)) else "Milik Sendiri"

        posts_list.append({
            "post_id": pid,
            "account": instansi,
            "handle": handle,
            "type": item.get("type") or "Unknown",
            "timestamp_utc": item.get("timestamp"),
            "likes_clean": likes_clean,
            "commentsCount": comments_cnt,
            "eng_raw": (0.0 if np.isnan(likes_clean) else likes_clean) + comments_cnt,
            "caption": caption,
            "caption_len": len(caption),
            "hashtag_count": len(hashtags),
            "info_score": len(info_regex.findall(caption)),
            "has_cta": "Ada CTA" if cta_regex.search(caption) else "Tanpa CTA",
            "collab_status": is_collab,
            "hashtags": hashtags
        })

        for cm in (item.get("latestComments") or []):
            c_user = str(cm.get("ownerUsername") or "").lower().strip()
            c_text = str(cm.get("text") or "").strip()
            c_likes = int(cm.get("likesCount") or 0)

            if not c_text or c_user in admin_handles or c_user == handle:
                continue

            cleaned = clean_nlp_text(c_text)
            alpha_only = re.sub(r"[^a-zA-Z]", "", cleaned)
            if len(alpha_only) < 3:
                continue

            comments_list.append({
                "post_id": pid,
                "account": instansi,
                "ownerUsername": c_user,
                "likesCount": c_likes,
                "text_raw": c_text,
                "text_clean": cleaned,
                "is_question": bool(q_regex.search(c_text)),
                "is_request": bool(r_regex.search(c_text))
            })

    df_posts = pd.DataFrame(posts_list)
    if not df_posts.empty:
        ts_wib = pd.to_datetime(df_posts["timestamp_utc"], utc=True).dt.tz_convert("Asia/Jakarta")
        df_posts["timestamp_wib"] = ts_wib
        df_posts["bulan"] = ts_wib.dt.strftime("%Y-%m")
        df_posts["jam_wib"] = ts_wib.dt.hour
        df_posts["slot_waktu"] = df_posts["jam_wib"].apply(get_time_slot)
        df_posts["eng_pct"] = df_posts.groupby("account")["eng_raw"].rank(pct=True) * 100

    df_comments = pd.DataFrame(comments_list)
    if not df_comments.empty:
        df_comments = df_comments.drop_duplicates(subset=["post_id", "text_clean"]).reset_index(drop=True)

    return df_posts, df_comments

df_posts, df_comments = load_data()

# 6. Live TF-IDF + NMF Topic Modeling & Dynamic Keyword-Based Topic Labeling
ID_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan", "adalah",
    "sebagai", "dalam", "tidak", "akan", "juga", "atau", "ada", "oleh", "sudah", "saat",
    "bisa", "lebih", "para", "dapat", "telah", "serta", "bagi", "kami", "kita", "anda",
    "mereka", "secara", "agar", "seperti", "karena", "namun", "tetapi", "yakni", "yaitu",
    "bukan", "tapi", "berikut", "jadi", "terus", "hal", "tersebut", "masih", "sangat",
    "semua", "setiap", "antara", "hingga", "sampai", "lewat", "melalui", "tanpa", "pun",
    "apa", "siapa", "kapan", "dimana", "bagaimana", "mengapa", "kenapa", "gimana",
    "salindia", "slide", "geser", "cek", "simak", "selengkapnya", "link", "bio", "sobat",
    "halo", "yuk", "mari", "instagram", "ig", "com", "https", "http", "www", "info",
    "informasi", "bersama", "menjadi", "upaya", "rangka", "menggelar", "melaksanakan",
    "hadir", "ikut", "cp", "wib", "tahun", "hari", "tanggal", "bulan", "waktu", "kegiatan",
    "acara", "program", "the", "of", "and", "in", "to", "for", "with", "on", "at", "by",
    "your", "you", "our", "we", "are", "is", "atas", "sidang", "run", "eco", "trail", "fun",
    "bridasurabaya", "bridajatim", "brin", "brida", "kota", "surabaya", "jawa", "timur",
    "jatim", "indonesia", "riset", "inovasi", "daerah", "badan", "nasional", "provinsi",
    "prov", "pemprov", "pemkot", "kepala", "bapak", "ibu", "dr", "prof", "ir", "drs",
    "andriyanto", "masyarakat", "publik", "pelayanan", "semangat", "nyata", "dukung",
    "mendukung", "tingkatkan", "meningkatkan", "pengembangan", "pembangunan", "kerja"
}

def infer_topic_label(top_keywords):
    kw_set = {str(w).lower().strip() for w in top_keywords}
    keyword_rules = [
        ({"mangrove", "kebun", "konservasi"}, "Kebun Raya Mangrove & Edukasi Lingkungan"),
        ({"kebijakan", "poin", "policy", "kabupaten"}, "Kebijakan Publik & POIN Jawa Timur"),
        ({"selamat", "memperingati", "hari", "mengucapkan"}, "Ucapan Hari Besar & Kelembagaan"),
        ({"profesor", "pengukuhan", "periset", "majelis"}, "Pengukuhan Periset & Akademik"),
        ({"teknologi", "laut", "pangan", "riset"}, "Riset Teknologi, Pangan, & Kelautan"),
        ({"iise", "expo", "pameran", "bsd"}, "IISE 2026 & Pameran Inovasi"),
        ({"inovboyo", "showcase", "finalis", "innovathon"}, "Kompetisi & Showcase Inovasi Surabaya"),
        ({"tanaman", "sansevieria", "budidaya", "proyek"}, "Budidaya Tanaman & Proyek Inovasi")
    ]
    best_label = None
    best_overlap = 0
    for trigger_words, label_name in keyword_rules:
        overlap = len(kw_set.intersection(trigger_words))
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label_name
    if best_label is not None:
        return best_label
    top3_title = ", ".join([str(w).title() for w in top_keywords[:3]])
    return f"Topik: {top3_title}"

def compute_umass_coherence(dtm, components_matrix, top_n=8):
    bin_dtm = (dtm > 0).astype(int)
    doc_freq = np.asarray(bin_dtm.sum(axis=0)).ravel()
    coherences = []
    for topic_weights in components_matrix:
        top_idx = topic_weights.argsort()[::-1][:top_n]
        score = 0.0
        pairs = 0
        for m in range(1, len(top_idx)):
            for l in range(0, m):
                w_m, w_l = top_idx[m], top_idx[l]
                co_doc = int(bin_dtm[:, w_m].multiply(bin_dtm[:, w_l]).sum())
                d_l = max(int(doc_freq[w_l]), 1)
                score += np.log((co_doc + 1.0) / d_l)
                pairs += 1
        coherences.append(score / max(pairs, 1))
    return float(np.mean(coherences))

@st.cache_data
def run_topic_modeling_pipeline(captions_series):
    cleaned_docs = [
        re.sub(r"[^a-zA-Z\s]", " ", clean_nlp_text(c).lower())
        for c in captions_series
    ]
    tfidf_vec = TfidfVectorizer(
        max_features=1500,
        min_df=4,
        max_df=0.70,
        ngram_range=(1, 1),
        stop_words=list(ID_STOPWORDS)
    )
    X_tfidf = tfidf_vec.fit_transform(cleaned_docs)
    feature_names = tfidf_vec.get_feature_names_out()

    count_vec = CountVectorizer(vocabulary=tfidf_vec.vocabulary_)
    X_count = count_vec.fit_transform(cleaned_docs)

    k_candidates = list(range(3, 7))
    coherence_scores = {}
    models_by_k = {}

    for k in k_candidates:
        nmf = NMF(n_components=k, random_state=42, init="nndsvda", max_iter=400)
        W = nmf.fit_transform(X_tfidf)
        H = nmf.components_
        coh = compute_umass_coherence(X_count, H, top_n=8)
        coherence_scores[k] = round(coh, 4)
        models_by_k[k] = (W, H)

    best_k = max(coherence_scores, key=coherence_scores.get)
    return coherence_scores, best_k, models_by_k, feature_names

# 7. Muat Artefak Hybrid ML & Hybrid OOV + Negation Guardrail
@st.cache_resource
def load_ml_model():
    for p in ["sentiment_model.pkl", "assets/sentiment_model.pkl"]:
        if os.path.exists(p):
            return joblib.load(p)
    return None

@st.cache_data
def load_ml_artifacts():
    metrics_data = None
    for p in ["model_metrics.json", "assets/model_metrics.json"]:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)
            break

    labeled_df = None
    for p in ["comments_labeled.csv", "assets/comments_labeled.csv"]:
        if os.path.exists(p):
            labeled_df = pd.read_csv(p)
            break

    return metrics_data, labeled_df

ml_model = load_ml_model()
model_metrics, df_labeled = load_ml_artifacts()

NEGATION_WORDS_PATTERN = r"(?:tidak|tak|bukan|jangan|kurang|belum|tanpa|nggak|gak|ga|gk|tdk)"

STRONG_NEGATIVE_OOV = {
    "menyeramkan", "seram", "takut", "berbahaya", "bahaya", "kotor", "bau", "rusak",
    "buruk", "jelek", "parah", "kecewa", "mengecewakan", "lambat", "lemot", "susah",
    "sulit", "ribet", "mahal", "gagal", "bohong", "hoax", "korupsi", "pecat", "percuma",
    "mubazir", "sampah", "bocor", "bermasalah", "keluhan", "protes", "komplain", "aneh",
    "ngawur", "kacau", "mengecoh"
}

STRONG_POSITIVE_WORDS = {
    "bagus", "keren", "mantap", "hebat", "luar biasa", "bermanfaat", "inspiratif",
    "membantu", "memuaskan", "apresiasi", "sukses", "juara", "bangga", "terbaik",
    "ramah", "bersih", "nyaman"
}

NEGATION_PHRASE_REGEX = re.compile(
    r"\b(?:tidak|tak|gak|ga|nggak|tdk|kurang|belum|bukan)(?:\s+|_)"
    r"(?:sesuai|jelas|bagus|baik|bermanfaat|informatif|ramah|aman|nyaman|profesional|maksimal|optimal|efektif|tepat|relevan|layak|transparan|cepat|tanggap|berempati)\b",
    re.I
)

def preprocess_sentiment_input(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+|#\w+", " ", t)
    t = re.sub(r"[^a-z0-9\s?!]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(rf"\b({NEGATION_WORDS_PATTERN})\s+([a-z0-9]+)\b", r"\1_\2", t)
    return t

def predict_sentiment_hybrid(text: str, model):
    raw_lower = str(text).lower().strip()
    proc_text = preprocess_sentiment_input(text)

    is_question = "?" in raw_lower or bool(
        re.match(r"^(apakah|bagaimana|gimana|kapan|dimana|di mana|berapa|nanya|tanya|info|syarat|cara)\b", raw_lower)
    )

    ml_label = "Netral"
    ml_conf = 0.55
    if model is not None and proc_text:
        ml_label = str(model.predict([proc_text])[0])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([proc_text])[0]
            ml_conf = float(np.max(probs))
        elif hasattr(model, "decision_function"):
            df_scores = model.decision_function([proc_text])[0]
            exp_scores = np.exp(df_scores - np.max(df_scores))
            ml_conf = float(np.max(exp_scores / np.sum(exp_scores)))

    has_negation_phrase = bool(NEGATION_PHRASE_REGEX.search(raw_lower)) or bool(NEGATION_PHRASE_REGEX.search(proc_text))
    tokens = set(re.findall(r"[a-z_]+", proc_text))
    neg_hits = len(tokens.intersection(STRONG_NEGATIVE_OOV))
    pos_hits = sum(1 for kw in STRONG_POSITIVE_WORDS if re.search(rf"\b{re.escape(kw)}\b", raw_lower))

    if has_negation_phrase and not is_question:
        cal_conf = max(0.84, round(1.0 - ml_conf, 4) if ml_label != "Negatif" else ml_conf)
        return "Negatif", cal_conf, "Hybrid Guardrail: Deteksi Frasa Negasi"

    if is_question and neg_hits == 0 and pos_hits == 0:
        return "Netral", max(0.75, ml_conf if ml_label == "Netral" else 0.78), "Hybrid Guardrail: Pertanyaan Informasional"

    if neg_hits > pos_hits and (
        (ml_label != "Negatif" and ml_conf < 0.80) or any(w in tokens for w in STRONG_NEGATIVE_OOV)
    ):
        cal_conf = max(0.78, round(1.0 - ml_conf, 4) if ml_label != "Negatif" else ml_conf)
        return "Negatif", cal_conf, "Hybrid ML + Guardrail (OOV Negatif)"

    if pos_hits > neg_hits and neg_hits == 0 and (ml_conf < 0.65 or ml_label != "Positif"):
        cal_conf = max(0.76, ml_conf if ml_label == "Positif" else 0.80)
        return "Positif", cal_conf, "Hybrid ML + Guardrail (Leksikon Positif)"

    return ml_label, ml_conf, "Model ML: TF-IDF + Calibrated LinearSVC"

# Helper Perhitungan Uji Statistik Non-Parametrik Tab 1
def compute_nonparametric_tests(df_subset):
    spearman_rows = []
    fitur_spearman = [
        ("Panjang Caption (karakter)", "caption_len"),
        ("Jumlah Hashtag", "hashtag_count"),
        ("Skor Informasi (angka/tanggal/tautan)", "info_score"),
        ("Jam Unggah (WIB)", "jam_wib")
    ]
    for label_fitur, col_name in fitur_spearman:
        valid = df_subset[[col_name, "eng_pct"]].dropna()
        if len(valid) >= 5 and valid[col_name].nunique() > 1:
            rho, p_val = spearmanr(valid[col_name], valid["eng_pct"])
            spearman_rows.append({
                "Fitur": label_fitur,
                "Spearman rho": round(float(rho), 4),
                "p-value": f"{p_val:.4e}" if p_val < 0.001 else f"{p_val:.4f}",
                "Signifikan (α=0.05)": "Ya" if p_val < 0.05 else "Tidak"
            })
        else:
            spearman_rows.append({
                "Fitur": label_fitur,
                "Spearman rho": 0.0,
                "p-value": "N/A",
                "Signifikan (α=0.05)": "Tidak"
            })

    kruskal_rows = []
    faktor_kruskal = [
        ("Format Konten (Sidecar/Video/Image)", "type"),
        ("Slot Waktu Unggah", "slot_waktu"),
        ("Keberadaan CTA", "has_cta"),
        ("Status Kolaborasi (Milik Sendiri vs Collab)", "collab_status")
    ]
    for label_faktor, col_name in faktor_kruskal:
        valid = df_subset[[col_name, "eng_pct"]].dropna()
        groups = [grp["eng_pct"].values for _, grp in valid.groupby(col_name) if len(grp) >= 2]
        if len(groups) >= 2:
            h_stat, p_val = kruskal(*groups)
            kruskal_rows.append({
                "Faktor": label_faktor,
                "Statistik H": round(float(h_stat), 4),
                "p-value": f"{p_val:.4e}" if p_val < 0.001 else f"{p_val:.4f}",
                "Signifikan (α=0.05)": "Ya" if p_val < 0.05 else "Tidak"
            })
        else:
            kruskal_rows.append({
                "Faktor": label_faktor,
                "Statistik H": 0.0,
                "p-value": "N/A",
                "Signifikan (α=0.05)": "Tidak"
            })

    return pd.DataFrame(spearman_rows), pd.DataFrame(kruskal_rows)

# Hitung metrik KPI utama
total_post = len(df_posts)
total_clean_comments = len(df_comments)
total_likes_audiens = int(df_posts["likes_clean"].sum()) if not df_posts.empty else 0
total_akun = df_posts["account"].nunique() if not df_posts.empty else 3

# 8. Hero Banner (Kontras Tetap Terjaga di Dark & Light Mode)
hero_html = f"""
<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
<style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
        background-color: {theme['bg_main']};
        font-family: 'Outfit', sans-serif;
        color: #FFFFFF;
        overflow: hidden;
    }}
    .hero-card {{
        border-radius: 28px;
        border: none;
        padding: 44px 44px;
        position: relative;
        overflow: hidden;
        background-color: #0F172A;
        box-shadow: {theme['card_shadow']};
    }}
    .hero-card::before {{
        content: "";
        position: absolute;
        inset: -3px;
        {banner_layer_css}
        z-index: 0;
        pointer-events: none;
    }}
    .hero-content {{
        position: relative;
        z-index: 1;
    }}
    .pill-instansi {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.16);
        padding: 6px 16px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
        color: #F8FAFC;
        letter-spacing: 0.8px;
        margin-bottom: 18px;
    }}
    .dot-red {{
        width: 8px;
        height: 8px;
        background: #E63946;
        border-radius: 50%;
    }}
    .hero-title {{
        font-size: 2.85rem;
        font-weight: 700;
        line-height: 1.18;
        letter-spacing: -0.4px;
        color: #FFFFFF;
    }}
    .scramble-word {{
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        background: linear-gradient(90deg, #60A5FA 0%, #C084FC 50%, #F43F5E 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        border-right: 3px solid #E63946;
        padding-right: 6px;
        animation: blinkCursor 0.8s step-end infinite;
    }}
    @keyframes blinkCursor {{
        50% {{ border-color: transparent; }}
    }}
</style>
</head>
<body>
    <div class="hero-card">
        <div class="hero-content">
            <div class="pill-instansi">
                <span class="dot-red"></span> ANALITIK MEDIA SOSIAL • BRIDA SURABAYA
            </div>
            <div class="hero-title">
                Membangun masa depan<br>Surabaya lewat <span id="scramble-text" class="scramble-word">inovasi</span>
            </div>
        </div>
    </div>

    <script>
        class TextScramble {{
            constructor(el) {{
                this.el = el;
                this.chars = '!<>-_\\\\/[]{{}}—=+*^?#_0123456789';
                this.update = this.update.bind(this);
            }}
            setText(newText) {{
                const oldText = this.el.innerText;
                const length = Math.max(oldText.length, newText.length);
                const promise = new Promise((resolve) => this.resolve = resolve);
                this.queue = [];
                for (let i = 0; i < length; i++) {{
                    const from = oldText[i] || '';
                    const to = newText[i] || '';
                    const start = Math.floor(Math.random() * 25);
                    const end = start + Math.floor(Math.random() * 25);
                    this.queue.push({{ from, to, start, end }});
                }}
                cancelAnimationFrame(this.frameRequest);
                this.frame = 0;
                this.update();
                return promise;
            }}
            update() {{
                let output = '';
                let complete = 0;
                for (let i = 0, n = this.queue.length; i < n; i++) {{
                    let {{ from, to, start, end, char }} = this.queue[i];
                    if (this.frame >= end) {{
                        complete++;
                        output += to;
                    }} else if (this.frame >= start) {{
                        if (!char || Math.random() < 0.28) {{
                            char = this.chars[Math.floor(Math.random() * this.chars.length)];
                            this.queue[i].char = char;
                        }}
                        output += `<span style="opacity:0.75">${{char}}</span>`;
                    }} else {{
                        output += from;
                    }}
                }}
                this.el.innerHTML = output;
                if (complete === this.queue.length) {{
                    this.resolve();
                }} else {{
                    this.frameRequest = requestAnimationFrame(this.update);
                    this.frame++;
                }}
            }}
        }}

        const phrases = ['inovasi', 'brida', 'riset', 'data', 'analitik'];
        const el = document.getElementById('scramble-text');
        const fx = new TextScramble(el);
        let counter = 0;
        const next = () => {{
            fx.setText(phrases[counter]).then(() => {{
                setTimeout(next, 2400);
            }});
            counter = (counter + 1) % phrases.length;
        }};
        next();
    </script>
</body>
</html>
"""
components.html(hero_html, height=245, scrolling=False)

# 9. Bar 4 Kartu KPI Utama (Langsung diikuti konten tab tanpa barisan tombol kedua)
k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box">📊</div>
        <div>
            <div class="kpi-val">{total_post:,}</div>
            <div class="kpi-label">Total Postingan</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box kpi-icon-red">💬</div>
        <div>
            <div class="kpi-val">{total_clean_comments:,}</div>
            <div class="kpi-label">Komentar Audiens</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box">❤️</div>
        <div>
            <div class="kpi-val">{total_likes_audiens:,}</div>
            <div class="kpi-label">Likes Audiens</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box kpi-icon-red">🏛️</div>
        <div>
            <div class="kpi-val">{total_akun}</div>
            <div class="kpi-label">Instansi Pembanding</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div style="height: 22px;"></div>', unsafe_allow_html=True)

# ==============================================================================
# MODUL 1: EKSPLORASI PERFORMA
# ==============================================================================
if st.session_state.active_tab == "performa":
    if df_posts.empty:
        st.error("Data dataset belum terbaca. Pastikan file JSON sudah terunggah di repository.")
        st.stop()

    f_col1, f_col2 = st.columns([1.5, 4.5])
    with f_col1:
        pilih_instansi = st.selectbox(
            "Filter Akun Instansi:",
            options=["Semua Akun", "BRIDA Surabaya", "BRIDA Jatim", "BRIN Indonesia"]
        )

    if pilih_instansi == "Semua Akun":
        df_view = df_posts.copy()
    else:
        df_view = df_posts[df_posts["account"] == pilih_instansi].copy()

    c_chart1, c_chart2 = st.columns([1.8, 1], gap="medium")
    with c_chart1:
        with st.container(border=True):
            st.subheader("Tren Performa Bulanan Antarinstansi (WIB)")
            mode_tren = st.radio(
                "Pilih Metrik & Skala Sumbu Y:",
                options=[
                    "Median Persentil Engagement (%)",
                    "Median Likes (Skala Logaritmik)",
                    "Median Likes (Skala Linear)"
                ],
                horizontal=True
            )

            color_map_akun = {
                "BRIDA Surabaya": "#F43F5E",
                "BRIDA Jatim": "#0284C7" if st.session_state.is_light else "#38BDF8",
                "BRIN Indonesia": "#059669" if st.session_state.is_light else "#34D399"
            }

            if mode_tren == "Median Persentil Engagement (%)":
                df_tren = (
                    df_view.groupby(["bulan", "account"], as_index=False)["eng_pct"]
                    .median()
                    .sort_values("bulan")
                )
                fig_line = px.line(
                    df_tren, x="bulan", y="eng_pct", color="account", markers=True,
                    color_discrete_map=color_map_akun,
                    labels={"bulan": "Bulan (WIB)", "eng_pct": "Median Persentil Eng (%)", "account": "Instansi"}
                )
            else:
                df_tren = (
                    df_view.dropna(subset=["likes_clean"])
                    .groupby(["bulan", "account"], as_index=False)["likes_clean"]
                    .median()
                    .sort_values("bulan")
                )
                if mode_tren == "Median Likes (Skala Logaritmik)":
                    df_tren = df_tren[df_tren["likes_clean"] > 0]
                fig_line = px.line(
                    df_tren, x="bulan", y="likes_clean", color="account", markers=True,
                    color_discrete_map=color_map_akun,
                    labels={"bulan": "Bulan (WIB)", "likes_clean": "Median Likes", "account": "Instansi"}
                )
                if mode_tren == "Median Likes (Skala Logaritmik)":
                    fig_line.update_yaxes(type="log")

            fig_line.update_layout(
                template=theme["plotly_template"],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=theme["text_primary"], family="Outfit"),
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor=theme["grid_color"]),
                margin=dict(t=15, b=10, l=0, r=10),
                height=310,
                legend=dict(orientation="h", y=1.12, x=0, font=dict(color=theme["text_primary"]))
            )
            st.plotly_chart(fig_line, use_container_width=True)
            st.caption("Catatan: Pengambilan data menggunakan metode equal sample size (400 postingan terbaru per instansi), sehingga rentang waktu antarinstansi berbeda sesuai frekuensi unggah masing-masing.")

    with c_chart2:
        with st.container(border=True):
            st.subheader("Proporsi Format Konten")
            df_tipe = df_view["type"].value_counts().reset_index()
            df_tipe.columns = ["Format", "Jumlah"]
            fig_donut = px.pie(
                df_tipe, values="Jumlah", names="Format", hole=0.55,
                color_discrete_sequence=["#0284C7", "#6366F1", "#EC4899"] if st.session_state.is_light else ["#38BDF8", "#818CF8", "#F472B6"]
            )
            fig_donut.update_traces(textfont=dict(color="#FFFFFF", size=14, family="Outfit"))
            fig_donut.update_layout(
                template=theme["plotly_template"],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=theme["text_primary"], family="Outfit"),
                margin=dict(t=15, b=10, l=0, r=0),
                height=395,
                legend=dict(
                    orientation="h", y=-0.12, x=0.5, xanchor="center",
                    font=dict(color=theme["text_primary"], size=13, family="Outfit")
                )
            )
            st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("🏆 Top 10 Postingan dengan Interaksi Tertinggi")
        top_posts = df_view.sort_values(by=["eng_pct", "eng_raw"], ascending=False)[
            ["account", "type", "likes_clean", "commentsCount", "eng_pct", "bulan", "caption"]
        ].head(10).copy()
        top_posts["likes_clean"] = top_posts["likes_clean"].fillna(0).astype(int)
        top_posts["eng_pct"] = top_posts["eng_pct"].round(1)
        top_posts.columns = ["Instansi", "Format", "Likes", "Komentar", "Persentil Eng (%)", "Bulan", "Ringkasan Caption"]
        st.dataframe(top_posts, use_container_width=True, hide_index=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("📊 Uji Statistik Non-Parametrik (Signifikansi Faktor Konten)")
        df_spearman, df_kruskal = compute_nonparametric_tests(df_view)
        stat_col1, stat_col2 = st.columns(2, gap="medium")
        with stat_col1:
            st.markdown("**1. Korelasi Spearman (Fitur Caption vs Persentil Engagement)**")
            st.dataframe(df_spearman, use_container_width=True, hide_index=True)
        with stat_col2:
            st.markdown("**2. Uji Kruskal-Wallis (Beda Performa Antarkelompok)**")
            st.dataframe(df_kruskal, use_container_width=True, hide_index=True)

# ==============================================================================
# MODUL 2: TOPIK & HASHTAG (LIVE TF-IDF + NMF, DYNAMIC KEYWORD LABELING)
# ==============================================================================
elif st.session_state.active_tab == "topik":
    if df_posts.empty:
        st.error("Data dataset belum terbaca.")
        st.stop()

    coherence_scores, best_k, models_by_k, feature_names = run_topic_modeling_pipeline(df_posts["caption"])

    ctrl_col1, ctrl_col2 = st.columns([1.2, 2.3], gap="medium")
    with ctrl_col1:
        with st.container(border=True):
            st.subheader("⚙️ Parameter Pemodelan Topik")
            selected_k = st.slider(
                "Jumlah Klaster Topik (k):",
                min_value=3,
                max_value=6,
                value=int(best_k),
                help="Memilih jumlah klaster topik antara 3 hingga 6."
            )
            st.success(f"Rekomendasi Optimal: **k = {best_k}** (UMass Coherence: `{coherence_scores[best_k]}`)")

    with ctrl_col2:
        with st.container(border=True):
            st.subheader("Kurva Evaluasi UMass Coherence (k = 3 s.d. 6)")
            df_coh = pd.DataFrame({
                "Jumlah Topik (k)": list(coherence_scores.keys()),
                "UMass Coherence": list(coherence_scores.values())
            })
            fig_coh = px.line(df_coh, x="Jumlah Topik (k)", y="UMass Coherence", markers=True)
            fig_coh.update_traces(
                line=dict(color="#0284C7" if st.session_state.is_light else "#38BDF8", width=3),
                marker=dict(size=9, color="#F43F5E")
            )
            fig_coh.update_layout(
                template=theme["plotly_template"],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=theme["text_primary"], family="Outfit"),
                xaxis=dict(dtick=1, showgrid=False),
                yaxis=dict(gridcolor=theme["grid_color"]),
                margin=dict(t=10, b=10, l=0, r=10),
                height=165
            )
            st.plotly_chart(fig_coh, use_container_width=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    W_mat, H_mat = models_by_k[selected_k]
    df_topic_assign = df_posts[["account", "bulan", "eng_pct"]].copy()
    df_topic_assign["topic_idx"] = W_mat.argmax(axis=1)

    topic_labels = {}
    topic_summary_rows = []
    used_label_counts = {}

    for t_idx in range(selected_k):
        top_word_indices = H_mat[t_idx].argsort()[::-1][:7]
        top_words = [feature_names[i] for i in top_word_indices]
        inferred_name = infer_topic_label(top_words)

        if inferred_name in used_label_counts:
            used_label_counts[inferred_name] += 1
            semantic_name = f"{inferred_name} ({top_words[0].title()})"
        else:
            used_label_counts[inferred_name] = 1
            semantic_name = inferred_name

        label_str = f"T{t_idx + 1} • {semantic_name}"
        topic_labels[t_idx] = label_str

        sub_t = df_topic_assign[df_topic_assign["topic_idx"] == t_idx]
        topic_summary_rows.append({
            "Kode": f"T{t_idx + 1}",
            "Label Topik Strategis": semantic_name,
            "Kata Kunci Utama": ", ".join(top_words),
            "Jumlah Post": int(len(sub_t)),
            "Median Persentil Eng (%)": round(float(sub_t["eng_pct"].median()), 1) if not sub_t.empty else 0.0
        })

    df_topic_assign["Topik"] = df_topic_assign["topic_idx"].map(topic_labels)

    t_left, t_right = st.columns([1.0, 1.5], gap="medium")
    with t_left:
        with st.container(border=True):
            st.subheader("🏷️ Top 10 Hashtag Paling Populer")
            exploded_tags = df_posts["hashtags"].explode().dropna()
            exploded_tags = exploded_tags[exploded_tags.astype(str).str.strip() != ""]
            top_tags = exploded_tags.value_counts().head(10).reset_index()
            top_tags.columns = ["Hashtag", "Frekuensi"]

            fig_tag = px.bar(
                top_tags.sort_values("Frekuensi"),
                x="Frekuensi", y="Hashtag", orientation="h",
                color_discrete_sequence=["#0284C7" if st.session_state.is_light else "#38BDF8"]
            )
            fig_tag.update_layout(
                template=theme["plotly_template"],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=theme["text_primary"], family="Outfit"),
                xaxis=dict(gridcolor=theme["grid_color"]),
                yaxis=dict(showgrid=False),
                margin=dict(t=10, b=10, l=0, r=10),
                height=340
            )
            st.plotly_chart(fig_tag, use_container_width=True)

    with t_right:
        with st.container(border=True):
            st.subheader("📌 Klaster Topik Strategis & Performa Engagement")
            st.dataframe(pd.DataFrame(topic_summary_rows), use_container_width=True, hide_index=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("🗓️ Lini Masa Pangsa Topik per Bulan per Akun (%)")
        hm_akun = st.selectbox(
            "Pilih Instansi untuk Heatmap Pergeseran Topik:",
            options=["Semua Akun", "BRIDA Surabaya", "BRIDA Jatim", "BRIN Indonesia"],
            key="hm_akun_select"
        )
        df_hm = df_topic_assign if hm_akun == "Semua Akun" else df_topic_assign[df_topic_assign["account"] == hm_akun]
        ct_bulan_topik = pd.crosstab(df_hm["Topik"], df_hm["bulan"], normalize="columns") * 100
        ct_bulan_topik = ct_bulan_topik.reindex(sorted(ct_bulan_topik.columns), axis=1).round(1)

        fig_hm = px.imshow(
            ct_bulan_topik,
            labels=dict(x="Bulan Publikasi", y="Klaster Topik", color="Pangsa (%)"),
            color_continuous_scale="Blues" if st.session_state.is_light else "RdBu_r",
            aspect="auto",
            text_auto=".0f"
        )
        fig_hm.update_layout(
            template=theme["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=theme["text_primary"], family="Outfit"),
            margin=dict(t=15, b=10, l=0, r=10),
            height=340
        )
        st.plotly_chart(fig_hm, use_container_width=True)

# ==============================================================================
# MODUL 3: SIMULASI SENTIMEN & KEBUTUHAN PUBLIK
# ==============================================================================
elif st.session_state.active_tab == "sentimen":
    if model_metrics:
        st.markdown(f"""
        <div class="eval-banner">
            <div class="eval-title">📋 Evaluasi Performa Model Klasifikasi Sentimen</div>
            <div class="eval-grid">
                <div class="eval-box">
                    <div class="eval-box-lbl">Akurasi (5-Fold CV)</div>
                    <div class="eval-box-val">{model_metrics['accuracy']*100:.2f}%</div>
                </div>
                <div class="eval-box">
                    <div class="eval-box-lbl">Macro F1-Score</div>
                    <div class="eval-box-val">{model_metrics['macro_f1']:.4f}</div>
                </div>
                <div class="eval-box">
                    <div class="eval-box-lbl">Cohen's Kappa</div>
                    <div class="eval-box-val">{model_metrics['cohen_kappa']:.4f}</div>
                </div>
                <div class="eval-box">
                    <div class="eval-box-lbl">Total Korpus Latih</div>
                    <div class="eval-box-val">{model_metrics['total_samples']:,}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    s_col1, s_col2 = st.columns([1.2, 1], gap="medium")
    with s_col1:
        with st.container(border=True, height=565):
            st.subheader("📊 Distribusi Sentimen Komentar per Instansi (%)")
            if df_labeled is not None and "sentimen" in df_labeled.columns and "account" in df_labeled.columns:
                df_sent_src = df_labeled.copy()
            else:
                df_sent_src = df_comments.copy()
                neg_kw = ("kurang|jarang|tidak|gak|nggak|buruk|jelek|lambat|susah|sulit|kecewa|parah|minim|sepi|telat|ribet")
                pos_kw = ("bagus|membantu|keren|mantap|bermanfaat|inovatif|informatif|hebat|sukses|inspiratif|terbaik|apresiasi|dukung|bangga|selamat")
                df_sent_src["sentimen"] = np.where(
                    df_sent_src["text_raw"].str.lower().str.contains(neg_kw, regex=True), "Negatif",
                    np.where(df_sent_src["text_raw"].str.lower().str.contains(pos_kw, regex=True), "Positif", "Netral")
                )

            if not df_sent_src.empty:
                ct_sent_raw = pd.crosstab(df_sent_src["account"], df_sent_src["sentimen"])
                ct_sent_pct = pd.crosstab(df_sent_src["account"], df_sent_src["sentimen"], normalize="index") * 100
                df_sent_melt = ct_sent_pct.reset_index().melt(id_vars="account", var_name="Sentimen", value_name="Persentase")

                fig_sent = px.bar(
                    df_sent_melt, x="account", y="Persentase", color="Sentimen", barmode="stack",
                    text=df_sent_melt["Persentase"].round(1).astype(str) + "%",
                    color_discrete_map={
                        "Positif": "#10B981" if st.session_state.is_light else "#34D399",
                        "Netral": "#94A3B8" if st.session_state.is_light else "#64748B",
                        "Negatif": "#E11D48" if st.session_state.is_light else "#F43F5E"
                    },
                    labels={"account": "Instansi", "Persentase": "Proporsi (%)"}
                )
                fig_sent.update_traces(textfont=dict(color="#FFFFFF", size=12, family="Outfit"))
                fig_sent.update_layout(
                    template=theme["plotly_template"],
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=theme["text_primary"], family="Outfit"),
                    yaxis=dict(range=[0, 105], gridcolor=theme["grid_color"]),
                    margin=dict(t=45, b=10, l=0, r=10),
                    height=370,
                    legend=dict(
                        orientation="h",
                        y=1.13,
                        x=0.5,
                        xanchor="center",
                        title_text="",
                        font=dict(color=theme["text_primary"], size=13, family="Outfit")
                    )
                )
                st.plotly_chart(fig_sent, use_container_width=True)

                chi2_stat, p_val_chi2, dof_chi2, _ = chi2_contingency(ct_sent_raw)
                n_obs = ct_sent_raw.to_numpy().sum()
                min_dim = min(ct_sent_raw.shape) - 1
                cramers_v = np.sqrt(chi2_stat / (n_obs * max(min_dim, 1)))
                p_str = f"{p_val_chi2:.4e}" if p_val_chi2 < 0.001 else f"{p_val_chi2:.4f}"
                ket_sig = "signifikan secara statistik (α = 0.05)" if p_val_chi2 < 0.05 else "tidak signifikan secara statistik"

                st.markdown(
                    f"""
                    <div class="stat-pill-box">
                        📐 <b>Uji Chi-Square & Cramér's V:</b> 
                        &chi;&sup2; = <b>{chi2_stat:.2f}</b> (df = {dof_chi2}, p-value = <b>{p_str}</b>) | 
                        Cramér's V = <b>{cramers_v:.4f}</b> — Proporsi sentimen antarinstansi <b>{ket_sig}</b>.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    with s_col2:
        with st.container(border=True, height=565):
            st.subheader("🙋 Kebutuhan Informasi & Aspirasi Publik")
            if not df_comments.empty:
                needs_summary = df_comments.groupby("account", as_index=False).agg(
                    Total_Komentar=("text_raw", "count"),
                    Pertanyaan_Pct=("is_question", lambda s: round(s.mean() * 100, 1)),
                    Saran_Pct=("is_request", lambda s: round(s.mean() * 100, 1))
                )
                needs_summary.columns = ["Instansi", "Komentar", "Pertanyaan (%)", "Saran (%)"]
                st.dataframe(needs_summary, use_container_width=True, hide_index=True)

                st.markdown("**Contoh Pertanyaan Audiens Teratas (3 per Instansi):**")
                top_q = (
                    df_comments[df_comments["is_question"]]
                    .sort_values(by=["account", "likesCount"], ascending=[True, False])
                    .groupby("account", as_index=False)
                    .head(3)[["account", "text_raw", "likesCount"]]
                )
                top_q.columns = ["Instansi", "Komentar Pertanyaan", "Likes"]
                st.dataframe(top_q, use_container_width=True, hide_index=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    col_in, col_db = st.columns([1, 1.5], gap="medium")
    with col_in:
        with st.container(border=True):
            st.subheader("⚡ Uji Klasifikasi Sentimen Real-Time")
            input_teks = st.text_area(
                "Masukkan komentar warga:",
                placeholder="Contoh: Kapan pendaftaran lomba inovasi daerah BRIDA Surabaya dibuka kembali?",
                height=130
            )
            if st.button("⚡ Analisis & Simpan ke SQLite", type="primary", use_container_width=True):
                if input_teks.strip():
                    hasil, conf_val, sumber_keputusan = predict_sentiment_hybrid(input_teks, ml_model)
                    conf_str = f"{conf_val * 100:.1f}%"
                    pesan_hasil = f"Hasil Prediksi: **{hasil}** (Confidence: **{conf_str}** | {sumber_keputusan})"

                    if hasil == "Negatif":
                        st.error(pesan_hasil)
                    elif hasil == "Positif":
                        st.success(pesan_hasil)
                    else:
                        st.info(pesan_hasil)

                    simpan_prediksi(input_teks, hasil, conf_str)
                    st.toast(f"Tersimpan: {hasil} ({conf_str})", icon="✅")
                else:
                    st.warning("Silakan ketik komentar terlebih dahulu.")

    with col_db:
        with st.container(border=True):
            st.subheader("🗄️ Riwayat Analisis (Database SQLite)")
            df_riwayat = ambil_riwayat()
            if not df_riwayat.empty:
                kolom_tersedia = [c for c in ["komentar", "sentimen", "confidence"] if c in df_riwayat.columns]
                df_riwayat_clean = df_riwayat[kolom_tersedia].copy()
                rename_map = {
                    "komentar": "Komentar",
                    "sentimen": "Sentimen",
                    "confidence": "Confidence"
                }
                df_riwayat_clean.rename(columns=rename_map, inplace=True)
                st.dataframe(df_riwayat_clean, use_container_width=True, hide_index=True)
            else:
                st.dataframe(pd.DataFrame(columns=["Komentar", "Sentimen", "Confidence"]), use_container_width=True, hide_index=True)
