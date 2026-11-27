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
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF
from database import init_db, simpan_prediksi, ambil_riwayat

# Inisialisasi Database SQLite
init_db()

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Analitik Medsos — BRIDA Surabaya",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Helper Gambar Background Banner
def get_base64_image():
    kandidat_file = [
        "assetsbanner_bg.jpg",
        "banner_bg.jpg",
        "assets/assetsbanner_bg.jpg",
        "assets/banner_bg.jpg"
    ]
    for path in kandidat_file:
        if os.path.exists(path):
            with open(path, "rb") as img_file:
                ext = "png" if path.endswith(".png") else "jpeg"
                return base64.b64encode(img_file.read()).decode(), ext
    return None, None

bg_base64, bg_ext = get_base64_image()

if bg_base64:
    banner_bg_css = f"""
        background-image: 
            linear-gradient(105deg, rgba(7, 13, 25, 0.88) 0%, rgba(15, 23, 42, 0.72) 55%, rgba(230, 57, 70, 0.22) 100%),
            url("data:image/{bg_ext};base64,{bg_base64}");
        background-size: cover;
        background-position: center;
    """
else:
    banner_bg_css = """
        background: 
            radial-gradient(circle at 80% 30%, rgba(59, 130, 246, 0.25) 0%, transparent 45%),
            radial-gradient(circle at 90% 70%, rgba(230, 57, 70, 0.22) 0%, transparent 45%),
            linear-gradient(135deg, #070D19 0%, #0F172A 100%);
    """

# 3. CSS Tema Modern Dark Navy + Pill Navigation
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

    header[data-testid="stHeader"] { display: none !important; }
    #MainMenu, footer { visibility: hidden !important; }

    .stApp {
        background-color: #070D19;
        color: #F8FAFC;
        font-family: 'Outfit', sans-serif !important;
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1320px;
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(16px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .kpi-card {
        background: rgba(15, 23, 42, 0.78);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 24px;
        padding: 20px 22px;
        display: flex;
        align-items: center;
        gap: 16px;
        animation: fadeSlideUp 0.6s ease-out forwards;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    .kpi-card:hover {
        transform: translateY(-5px) scale(1.01);
        border-color: rgba(230, 57, 70, 0.55);
        box-shadow: 0 12px 28px rgba(230, 57, 70, 0.15);
    }
    .kpi-icon-box {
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
    }
    .kpi-icon-red {
        background: rgba(230, 57, 70, 0.14);
        border: 1px solid rgba(230, 57, 70, 0.30);
    }
    .kpi-val {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.1;
    }
    .kpi-label {
        font-family: 'Outfit', sans-serif;
        font-size: 0.78rem;
        font-weight: 500;
        color: #94A3B8;
        letter-spacing: 0.6px;
        margin-top: 4px;
        text-transform: uppercase;
    }

    .nav-spacer { height: 24px; width: 100%; }

    div[data-testid="stButton"] > button {
        border-radius: 999px !important;
        padding: 10px 26px !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        transition: all 0.25s ease !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15) !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"] p,
    div[data-testid="stButton"] > button[kind="secondary"] span,
    div[data-testid="stButton"] > button[kind="secondary"] div {
        color: #0F172A !important;
    }
    div[data-testid="stButton"] > button[kind="secondary"]:hover {
        background-color: #F1F5F9 !important;
        border-color: #E63946 !important;
        transform: translateY(-2px);
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(90deg, #E63946 0%, #DC2626 100%) !important;
        border: 1px solid #E63946 !important;
        box-shadow: 0 4px 16px rgba(230, 57, 70, 0.45) !important;
    }
    div[data-testid="stButton"] > button[kind="primary"] p,
    div[data-testid="stButton"] > button[kind="primary"] span,
    div[data-testid="stButton"] > button[kind="primary"] div {
        color: #FFFFFF !important;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(230, 57, 70, 0.55) !important;
    }

    textarea, .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        caret-color: #0F172A !important;
        border-radius: 16px !important;
        border: 1px solid #CBD5E1 !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 0.95rem !important;
    }
    textarea::placeholder, .stTextArea textarea::placeholder {
        color: #64748B !important;
        opacity: 1 !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stContainer"] > div {
        background-color: #0E172A !important;
        border-radius: 26px !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        padding: 18px !important;
        transition: border-color 0.3s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(96, 165, 250, 0.3) !important;
    }
    h1, h2, h3, h4, li, label, .stMarkdown p {
        font-family: 'Outfit', sans-serif !important;
        color: #F8FAFC !important;
    }
    .note-box {
        background: rgba(59, 130, 246, 0.1);
        border-left: 3px solid #3B82F6;
        padding: 10px 14px;
        border-radius: 0 12px 12px 0;
        font-size: 0.83rem;
        color: #CBD5E1;
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)

# 4. Pemuatan & Pemrosesan JSON Nested -> df_posts & df_comments
def map_account_from_url(url, owner=""):
    u = f"{str(url).lower()} {str(owner).lower()}"
    if "bridasurabaya" in u:
        return "BRIDA Surabaya", "bridasurabaya"
    elif "bridajatim" in u:
        return "BRIDA Jatim", "bridajatim"
    elif "brin_indonesia" in u:
        return "BRIN Indonesia", "brin_indonesia"
    return "Lainnya", str(owner).lower()

def get_time_slot(hour):
    if 0 <= hour < 6:
        return "Dini Hari (00-05)"
    elif 6 <= hour < 11:
        return "Pagi (06-10)"
    elif 11 <= hour < 15:
        return "Siang (11-14)"
    elif 15 <= hour < 19:
        return "Sore (15-18)"
    return "Malam (19-23)"

def clean_nlp_text(text):
    text = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s?!.,]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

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
        with open(fp, "r", encoding="utf-8-sig") as f:
            content = f.read().strip()
            if not content:
                continue
            try:
                payload = json.loads(content)
                if isinstance(payload, list):
                    raw_items.extend(payload)
                elif isinstance(payload, dict):
                    raw_items.append(payload)
            except json.JSONDecodeError:
                for line in content.splitlines():
                    line = line.strip()
                    if line:
                        try:
                            raw_items.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

    admin_handles = {"bridasurabaya", "bridajatim", "brin_indonesia"}
    posts_list = []
    comments_list = []
    seen_post_ids = set()

    q_regex = re.compile(r"\?|apakah|bagaimana|gimana|kapan|dimana|di mana|berapa|nanya|tanya|info|syarat|cara|link|tautan", re.I)
    r_regex = re.compile(r"mohon|tolong|saran|harap|semoga|minta|usul|sebaiknya|perlu|ditingkatkan", re.I)
    cta_regex = re.compile(r"klik|daftar|simak|cek|kunjungi|ikuti|gabung|saksikan|tonton|baca|selengkapnya|link di bio|comment|komen", re.I)
    info_regex = re.compile(r"(\d{1,2}\s*(jan|feb|mar|apr|mei|jun|jul|agu|sep|okt|nov|des)|\d{4}|http|www\.|bit\.ly|s\.id|\d+%|\d+\s*wib)", re.I)

    for item in raw_items:
        pid = str(item.get("id") or item.get("shortCode") or "")
        if pid in seen_post_ids:
            continue
        seen_post_ids.add(pid)

        instansi, handle = map_account_from_url(item.get("inputUrl", ""), item.get("ownerUsername", ""))
        raw_likes = item.get("likesCount")
        likes_clean = np.nan if (raw_likes is None or raw_likes == -1) else float(raw_likes)
        comments_cnt = int(item.get("commentsCount") or 0)
        views_raw = item.get("videoPlayCount") if item.get("videoPlayCount") is not None else item.get("videoViewCount")
        views_clean = float(views_raw) if (views_raw is not None and views_raw >= 0) else np.nan

        caption = str(item.get("caption") or "")
        hashtags = item.get("hashtags") or []
        if not isinstance(hashtags, list):
            hashtags = []

        posts_list.append({
            "post_id": pid,
            "account": instansi,
            "handle": handle,
            "type": item.get("type") or "Unknown",
            "timestamp_utc": item.get("timestamp"),
            "likes_clean": likes_clean,
            "commentsCount": comments_cnt,
            "views_clean": views_clean,
            "eng_raw": (0.0 if np.isnan(likes_clean) else likes_clean) + comments_cnt,
            "caption": caption,
            "hashtags": hashtags,
            "cap_chars": len(caption),
            "n_hashtag": len(hashtags),
            "has_cta": 1 if cta_regex.search(caption) else 0,
            "info_score": len(info_regex.findall(caption))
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
        df_posts["hari"] = ts_wib.dt.day_name()
        df_posts["hour"] = ts_wib.dt.hour
        df_posts["is_weekend"] = ts_wib.dt.dayofweek.isin([5, 6]).astype(int)
        df_posts["slot"] = df_posts["hour"].apply(get_time_slot)

        df_posts["eng_pct"] = df_posts.groupby("account")["eng_raw"].rank(pct=True) * 100
        df_posts["view_pct"] = df_posts.groupby("account")["views_clean"].rank(pct=True) * 100

    df_comments = pd.DataFrame(comments_list)
    if not df_comments.empty:
        df_comments = df_comments.drop_duplicates(subset=["post_id", "text_clean"]).reset_index(drop=True)

    return df_posts, df_comments

df_posts, df_comments = load_data()

# 5. Live TF-IDF + NMF Topic Modeling & UMass Coherence
ID_STOPWORDS = {
    # Kata tugas & penghubung umum
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan", "adalah",
    "sebagai", "dalam", "tidak", "akan", "juga", "atau", "ada", "oleh", "sudah", "saat",
    "bisa", "lebih", "para", "dapat", "telah", "serta", "bagi", "kami", "kita", "anda",
    "mereka", "secara", "agar", "seperti", "karena", "namun", "tetapi", "yakni", "yaitu",
    "bukan", "tapi", "berikut", "jadi", "terus", "hal", "tersebut", "masih", "sangat",
    "semua", "setiap", "antara", "hingga", "sampai", "lewat", "melalui", "tanpa", "pun",
    "apa", "siapa", "kapan", "dimana", "bagaimana", "mengapa", "kenapa", "gimana",
    # Kata pengisi caption Instagram & bahasa Inggris umum
    "salindia", "slide", "geser", "cek", "simak", "selengkapnya", "link", "bio", "sobat",
    "halo", "yuk", "mari", "instagram", "ig", "com", "https", "http", "www", "info",
    "informasi", "bersama", "menjadi", "upaya", "rangka", "menggelar", "melaksanakan",
    "hadir", "ikut", "cp", "wib", "tahun", "hari", "tanggal", "bulan", "waktu", "kegiatan",
    "acara", "program", "the", "of", "and", "in", "to", "for", "with", "on", "at", "by",
    # Nama instansi, gelar, & kata generik birokrasi agar topik spesifik ke substansi
    "bridasurabaya", "bridajatim", "brin", "brida", "kota", "surabaya", "jawa", "timur",
    "jatim", "indonesia", "riset", "inovasi", "daerah", "badan", "nasional", "provinsi",
    "prov", "pemprov", "pemkot", "kepala", "bapak", "ibu", "dr", "prof", "ir", "drs",
    "andriyanto", "masyarakat", "publik", "pelayanan", "semangat", "nyata", "dukung",
    "mendukung", "tingkatkan", "meningkatkan", "pengembangan", "pembangunan", "kerja"
}

def assign_semantic_topic_label(top_words, t_idx):
    words_set = set(top_words)
    joined = " ".join(top_words)
    if any(k in words_set for k in ["mangrove", "kebun", "raya", "konservasi", "tanam", "eko", "eco", "run"]):
        return "Kebun Raya Mangrove & Edukasi"
    if any(k in words_set for k in ["inovboyo", "kompetisi", "lomba", "inotek", "penghargaan", "karya", "finalis"]):
        return "INOVBOYO & Kompetisi Inovasi"
    if any(k in words_set for k in ["iise", "pameran", "expo", "exhibition", "booth", "showcase", "teknologi"]):
        return "IISE 2026 & Pameran Inovasi"
    if any(k in words_set for k in ["kebijakan", "policy", "brief", "kajian", "regulasi", "rekomendasi", "perda", "forum"]):
        return "Kebijakan & Policy Brief Jatim"
    if any(k in words_set for k in ["selamat", "memperingati", "merayakan", "hari", "nasional", "hut", "dirgahayu", "ramadan", "idul"]):
        return "Ucapan Hari Besar & Kelembagaan"
    if any(k in words_set for k in ["peneliti", "sains", "nuklir", "antariksa", "hayati", "energi", "pangan", "kesehatan"]):
        return "Riset, Sains & Isu Nasional"
    return f"Klaster Tematik {t_idx + 1} ({', '.join(top_words[:2]).title()})"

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

    k_candidates = list(range(3, 9))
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

# 6. Muat Artefak Hybrid ML (sentiment_model.pkl, model_metrics.json, comments_labeled.csv)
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

# Hitung metrik KPI utama
total_post = len(df_posts)
total_clean_comments = len(df_comments)
median_eng_pct = df_posts["eng_pct"].median() if not df_posts.empty else 0.0
total_akun = df_posts["account"].nunique() if not df_posts.empty else 3

# 7. Hero Banner Interaktif dengan Text Scramble
hero_html = f"""
<!DOCTYPE html>
<html>
<head>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
<style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
        background-color: transparent;
        font-family: 'Outfit', sans-serif;
        color: #FFFFFF;
        overflow: hidden;
    }}
    .top-bar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
        padding: 2px 4px;
    }}
    .brand-box {{
        display: flex;
        align-items: center;
        gap: 12px;
    }}
    .logo-circle {{
        width: 40px;
        height: 40px;
        background: linear-gradient(135deg, #E63946 0%, #991B1B 100%);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1.15rem;
        box-shadow: 0 0 18px rgba(230, 57, 70, 0.55);
    }}
    .brand-title {{
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 0.6px;
    }}
    .brand-sub {{
        font-size: 0.72rem;
        color: #94A3B8;
        letter-spacing: 1.2px;
    }}
    .status-badge {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        font-size: 0.78rem;
        color: #34D399;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 7px 16px;
        border-radius: 999px;
    }}
    .pulse-green {{
        width: 8px;
        height: 8px;
        background: #34D399;
        border-radius: 50%;
        animation: pulse 1.8s infinite;
    }}
    @keyframes pulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.75); }}
        70% {{ box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }}
    }}
    .hero-card {{
        {banner_bg_css}
        border-radius: 28px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 38px 42px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 14px 35px rgba(0, 0, 0, 0.4);
    }}
    .pill-instansi {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(255, 255, 255, 0.09);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.16);
        padding: 6px 16px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
        color: #E2E8F0;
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
        font-size: 2.7rem;
        font-weight: 700;
        line-height: 1.18;
        margin-bottom: 14px;
        letter-spacing: -0.4px;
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
    .hero-desc {{
        font-size: 1rem;
        font-weight: 300;
        color: #CBD5E1;
        max-width: 720px;
        line-height: 1.6;
    }}
</style>
</head>
<body>
    <div class="top-bar">
        <div class="brand-box">
            <div class="logo-circle">📊</div>
            <div>
                <div class="brand-title">ANALITIK MEDSOS</div>
                <div class="brand-sub">BRIDA KOTA SURABAYA • DATA SCIENCE SUITE</div>
            </div>
        </div>
        <div class="status-badge">
            <span class="pulse-green"></span>
            NLP &amp; STATISTIKA AKTIF &nbsp;|&nbsp; <span id="live-clock">--:--:-- WIB</span>
        </div>
    </div>

    <div class="hero-card">
        <div class="pill-instansi">
            <span class="dot-red"></span> SOCIAL MEDIA INTELLIGENCE • BRIDA SURABAYA
        </div>
        <div class="hero-title">
            Membangun masa depan<br>Surabaya lewat <span id="scramble-text" class="scramble-word">brida</span>
        </div>
        <p class="hero-desc">
            Platform analitik media sosial berbasis <b>Statistika Non-Parametrik</b>, <b>Pemodelan Topik NMF</b>, dan <b>Hybrid NLP (IndoRoBERTa &amp; LinearSVC)</b> untuk evaluasi komunikasi publik.
        </p>
    </div>

    <script>
        function updateClock() {{
            const now = new Date();
            const jam = now.toLocaleTimeString('id-ID', {{ hour12: false }});
            document.getElementById('live-clock').innerText = jam + ' WIB';
        }}
        setInterval(updateClock, 1000);
        updateClock();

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

        const phrases = ['brida', 'riset', 'inovasi', 'data', 'analitik'];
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
components.html(hero_html, height=345, scrolling=False)

# 8. Bar 4 Kartu KPI Utama
k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box">📊</div>
        <div>
            <div class="kpi-val">{total_post:,}</div>
            <div class="kpi-label">Total Postingan (JSON)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box kpi-icon-red">💬</div>
        <div>
            <div class="kpi-val">{total_clean_comments:,}</div>
            <div class="kpi-label">Komentar Bersih Audiens</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box">📈</div>
        <div>
            <div class="kpi-val">{median_eng_pct:.1f}%</div>
            <div class="kpi-label">Median Persentil Engagement</div>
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

# 9. Navigasi Pill Menu
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "performa"

st.markdown('<div class="nav-spacer"></div>', unsafe_allow_html=True)

nav1, nav2, nav3, nav_empty = st.columns([1.55, 1.45, 1.5, 3.0])
with nav1:
    if st.button(
        "⚡ Performa & Uji Statistik",
        type="primary" if st.session_state.active_tab == "performa" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_tab = "performa"
        st.rerun()
with nav2:
    if st.button(
        "🏷️ Topik NMF & Hashtag",
        type="primary" if st.session_state.active_tab == "topik" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_tab = "topik"
        st.rerun()
with nav3:
    if st.button(
        "🧠 Sentimen & Aspirasi",
        type="primary" if st.session_state.active_tab == "sentimen" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_tab = "sentimen"
        st.rerun()

st.markdown('<div class="nav-spacer"></div>', unsafe_allow_html=True)

# ==============================================================================
# MODUL 1: EKSPLORASI PERFORMA & UJI STATISTIK NON-PARAMETRIK
# ==============================================================================
if st.session_state.active_tab == "performa":
    if df_posts.empty:
        st.error("Data JSON tidak terbaca atau kosong. Pastikan file JSON dataset sudah terunggah di repository.")
        st.stop()

    f_col1, f_col2 = st.columns([1.5, 3.5])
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
            st.subheader("Tren Median Likes Bulanan (WIB)")
            df_tren = (
                df_view.dropna(subset=["likes_clean"])
                .groupby(["bulan", "account"], as_index=False)["likes_clean"]
                .median()
                .sort_values("bulan")
            )
            fig_line = px.line(
                df_tren, x="bulan", y="likes_clean", color="account", markers=True,
                color_discrete_map={
                    "BRIDA Surabaya": "#E63946",
                    "BRIDA Jatim": "#3B82F6",
                    "BRIN Indonesia": "#10B981"
                },
                labels={"bulan": "Bulan (WIB)", "likes_clean": "Median Likes", "account": "Instansi"}
            )
            fig_line.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Outfit"),
                xaxis=dict(showgrid=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
                margin=dict(t=15, b=10, l=0, r=10),
                height=310,
                legend=dict(orientation="h", y=1.12, x=0)
            )
            st.plotly_chart(fig_line, use_container_width=True)
            st.markdown("""
            <div class="note-box">
                ℹ️ <b>Catatan Metodologi Sampel:</b> Pengambilan data menggunakan metode <i>equal sample size</i> (±400 postingan terbaru per akun) sehingga cakupan rentang waktu berbeda antar instansi (<code>bridajatim</code> mulai Des 2022, <code>brin_indonesia</code> Nov 2025, <code>bridasurabaya</code> Feb 2026).
            </div>
            """, unsafe_allow_html=True)

    with c_chart2:
        with st.container(border=True):
            st.subheader("Proporsi Format Konten")
            df_tipe = df_view["type"].value_counts().reset_index()
            df_tipe.columns = ["Format", "Jumlah"]
            fig_donut = px.pie(
                df_tipe, values="Jumlah", names="Format", hole=0.55,
                color_discrete_sequence=["#E63946", "#3B82F6", "#8B5CF6"]
            )
            fig_donut.update_traces(textfont=dict(color="#FFFFFF", size=14, family="Outfit"))
            fig_donut.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Outfit"),
                margin=dict(t=15, b=10, l=0, r=0),
                height=355,
                legend=dict(
                    orientation="h", y=-0.12, x=0.5, xanchor="center",
                    font=dict(color="#F8FAFC", size=13, family="Outfit")
                )
            )
            st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("📐 Ringkasan Uji Statistik Non-Parametrik (Target: Persentil Engagement Intra-Akun)")
        st.caption("Karena distribusi interaksi media sosial miring tajam (skewed) dan skala pengikut antar instansi berbeda, evaluasi dilakukan menggunakan uji non-parametrik terhadap skor persentil engagement (`eng_pct`).")

        stat_col1, stat_col2 = st.columns(2, gap="medium")

        with stat_col1:
            st.markdown("**1. Uji Korelasi Rank Spearman (`scipy.stats.spearmanr`)**")
            fitur_num = [
                ("cap_chars", "Panjang Karakter Caption"),
                ("n_hashtag", "Jumlah Hashtag"),
                ("info_score", "Skor Kelengkapan Info (Angka/Tautan)"),
                ("hour", "Jam Publikasi (WIB)")
            ]
            spearman_rows = []
            for col_name, label_fitur in fitur_num:
                sub = df_view[[col_name, "eng_pct"]].dropna()
                if len(sub) > 5 and sub[col_name].nunique() > 1:
                    rho, pval = stats.spearmanr(sub[col_name], sub["eng_pct"])
                    sig = "Signifikan (p < 0.05)" if pval < 0.05 else "Tidak Signifikan"
                    spearman_rows.append({
                        "Fitur Konten": label_fitur,
                        "Koefisien (rho)": round(float(rho), 4),
                        "p-value": f"{pval:.4e}" if pval < 0.001 else f"{pval:.4f}",
                        "Status (α = 5%)": sig
                    })
            st.dataframe(pd.DataFrame(spearman_rows), use_container_width=True, hide_index=True)

        with stat_col2:
            st.markdown("**2. Uji Beda Kelompok Kruskal-Wallis (`scipy.stats.kruskal`)**")
            faktor_kat = [
                ("type", "Format Konten (Sidecar/Video/Image)"),
                ("slot", "Slot Waktu Unggah (WIB)"),
                ("has_cta", "Keberadaan Call-to-Action (CTA)"),
                ("is_weekend", "Hari Kerja vs Akhir Pekan")
            ]
            kw_rows = []
            for col_name, label_faktor in faktor_kat:
                groups = [
                    grp["eng_pct"].dropna().values
                    for _, grp in df_view.groupby(col_name)
                    if len(grp["eng_pct"].dropna()) > 0
                ]
                if len(groups) >= 2:
                    h_stat, pval = stats.kruskal(*groups)
                    sig = "Signifikan (p < 0.05)" if pval < 0.05 else "Tidak Signifikan"
                    kw_rows.append({
                        "Faktor Kategorikal": label_faktor,
                        "H-Statistic": round(float(h_stat), 4),
                        "p-value": f"{pval:.4e}" if pval < 0.001 else f"{pval:.4f}",
                        "Status (α = 5%)": sig
                    })
            st.dataframe(pd.DataFrame(kw_rows), use_container_width=True, hide_index=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("🏆 Top 10 Postingan dengan Persentil Engagement Tertinggi")
        top_posts = df_view.sort_values(by=["eng_pct", "eng_raw"], ascending=False)[
            ["account", "type", "likes_clean", "commentsCount", "eng_pct", "bulan", "caption"]
        ].head(10).copy()
        top_posts["eng_pct"] = top_posts["eng_pct"].round(1)
        top_posts.columns = ["Instansi", "Format", "Likes", "Komentar", "Persentil Eng (%)", "Bulan", "Ringkasan Caption"]
        st.dataframe(top_posts, use_container_width=True, hide_index=True)

# ==============================================================================
# MODUL 2: TOPIK & HASHTAG (LIVE TF-IDF + NMF + UMASS COHERENCE)
# ==============================================================================
elif st.session_state.active_tab == "topik":
    if df_posts.empty:
        st.error("Data JSON tidak terbaca atau kosong.")
        st.stop()

    coherence_scores, best_k, models_by_k, feature_names = run_topic_modeling_pipeline(df_posts["caption"])

    ctrl_col1, ctrl_col2 = st.columns([1.2, 2.3], gap="medium")
    with ctrl_col1:
        with st.container(border=True):
            st.subheader("⚙️ Parameter Pemodelan Topik")
            selected_k = st.slider(
                "Jumlah Klaster Topik (k):",
                min_value=3,
                max_value=8,
                value=int(best_k),
                help="Default otomatis memilih jumlah topik k dengan skor UMass Coherence tertinggi."
            )
            st.success(f"Rekomendasi Optimal: **k = {best_k}** (UMass Coherence: `{coherence_scores[best_k]}`)")

    with ctrl_col2:
        with st.container(border=True):
            st.subheader("Kurva Evaluasi UMass Coherence (k = 3 s.d. 8)")
            df_coh = pd.DataFrame({
                "Jumlah Topik (k)": list(coherence_scores.keys()),
                "UMass Coherence": list(coherence_scores.values())
            })
            fig_coh = px.line(df_coh, x="Jumlah Topik (k)", y="UMass Coherence", markers=True)
            fig_coh.update_traces(line=dict(color="#60A5FA", width=3), marker=dict(size=9, color="#E63946"))
            fig_coh.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Outfit"),
                xaxis=dict(dtick=1, showgrid=False),
                yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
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
    used_names = {}
    for t_idx in range(selected_k):
        top_word_indices = H_mat[t_idx].argsort()[::-1][:7]
        top_words = [feature_names[i] for i in top_word_indices]
        base_label = assign_semantic_topic_label(top_words, t_idx)

        # Pastikan tidak ada dua klaster dengan nama persis sama
        if base_label in used_names:
            used_names[base_label] += 1
            semantic_name = f"{base_label} ({used_names[base_label]})"
        else:
            used_names[base_label] = 1
            semantic_name = base_label

        label_str = f"T{t_idx + 1} • {semantic_name}"
        topic_labels[t_idx] = label_str

        sub_t = df_topic_assign[df_topic_assign["topic_idx"] == t_idx]
        topic_summary_rows.append({
            "Kode": f"T{t_idx + 1}",
            "Label Topik Strategis": semantic_name,
            "Kata Kunci Utama (TF-IDF NMF)": ", ".join(top_words),
            "Jumlah Post": len(sub_t),
            "Median Persentil Eng (%)": round(float(sub_t["eng_pct"].median()), 1) if not sub_t.empty else 0.0
        })

    df_topic_assign["Topik"] = df_topic_assign["topic_idx"].map(topic_labels)

    t_left, t_right = st.columns([1.1, 1.4], gap="medium")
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
                color_discrete_sequence=["#3B82F6"]
            )
            fig_tag.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Outfit"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
                yaxis=dict(showgrid=False),
                margin=dict(t=10, b=10, l=0, r=10),
                height=350
            )
            st.plotly_chart(fig_tag, use_container_width=True)

    with t_right:
        with st.container(border=True):
            st.subheader("📌 Kata Kunci & Performa Engagement Tiap Topik NMF")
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
            labels=dict(x="Bulan Publikasi", y="Klaster Topik NMF", color="Pangsa (%)"),
            color_continuous_scale="RdBu_r",
            aspect="auto",
            text_auto=".0f"
        )
        fig_hm.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC", family="Outfit"),
            margin=dict(t=15, b=10, l=0, r=10),
            height=340
        )
        st.plotly_chart(fig_hm, use_container_width=True)

# ==============================================================================
# MODUL 3: SIMULASI SENTIMEN & KEBUTUHAN PUBLIK (HYBRID ML)
# ==============================================================================
elif st.session_state.active_tab == "sentimen":
    with st.expander("📋 Evaluasi Arsitektur Hybrid NLP (IndoRoBERTa Teacher → TF-IDF + LinearSVC Student)", expanded=True):
        if model_metrics:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Akurasi (5-Fold CV)", f"{model_metrics['accuracy']*100:.2f}%")
            m2.metric("Macro F1-Score", f"{model_metrics['macro_f1']:.4f}")
            m3.metric("Cohen's Kappa", f"{model_metrics['cohen_kappa']:.4f}")
            m4.metric("Total Korpus Latih", f"{model_metrics['total_samples']:,} Komentar")
            st.caption(f"Teacher Model: `{model_metrics['teacher_model']}` | Student Model: `{model_metrics['student_model']}`")
        else:
            st.info("Artefak `model_metrics.json` dan `sentiment_model.pkl` belum ditemukan. Saat ini simulasi menggunakan mode cadangan otomatis.")

    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

    s_col1, s_col2 = st.columns([1.4, 1], gap="medium")
    with s_col1:
        with st.container(border=True):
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
                ct_sent = pd.crosstab(df_sent_src["account"], df_sent_src["sentimen"])
                ct_sent_pct = pd.crosstab(df_sent_src["account"], df_sent_src["sentimen"], normalize="index") * 100
                df_sent_melt = ct_sent_pct.reset_index().melt(id_vars="account", var_name="Sentimen", value_name="Persentase")

                fig_sent = px.bar(
                    df_sent_melt, x="account", y="Persentase", color="Sentimen", barmode="stack",
                    text=df_sent_melt["Persentase"].round(1).astype(str) + "%",
                    color_discrete_map={"Positif": "#10B981", "Netral": "#64748B", "Negatif": "#E63946"},
                    labels={"account": "Instansi", "Persentase": "Proporsi (%)"}
                )
                fig_sent.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#F8FAFC", family="Outfit"),
                    yaxis=dict(range=[0, 100], gridcolor="rgba(255,255,255,0.06)"),
                    margin=dict(t=15, b=10, l=0, r=10),
                    height=310
                )
                st.plotly_chart(fig_sent, use_container_width=True)

                if ct_sent.shape[0] >= 2 and ct_sent.shape[1] >= 2:
                    chi2, p_chi, dof, _ = stats.chi2_contingency(ct_sent)
                    n_obs = ct_sent.values.sum()
                    min_dim = min(ct_sent.shape[0] - 1, ct_sent.shape[1] - 1)
                    cramers_v = np.sqrt(chi2 / (n_obs * max(min_dim, 1)))
                    st.markdown(f"""
                    <div class="note-box">
                        📐 <b>Uji Asosiasi Chi-Square:</b> &chi;&sup2; = <b>{chi2:.2f}</b> (df = {dof}, p = <b>{p_chi:.4e}</b>) | <b>Cramér's V = {cramers_v:.4f}</b> — Menunjukkan perbedaan proporsi sentimen antar instansi {"signifikan secara statistik" if p_chi < 0.05 else "tidak signifikan"}.
                    </div>
                    """, unsafe_allow_html=True)

    with s_col2:
        with st.container(border=True):
            st.subheader("🙋 Kebutuhan Informasi & Aspirasi Publik")
            if not df_comments.empty:
                needs_summary = df_comments.groupby("account", as_index=False).agg(
                    Total_Komentar=("text_raw", "count"),
                    Pertanyaan_Pct=("is_question", lambda s: round(s.mean() * 100, 1)),
                    Saran_Pct=("is_request", lambda s: round(s.mean() * 100, 1))
                )
                needs_summary.columns = ["Instansi", "Komentar", "Pertanyaan (%)", "Saran/Usul (%)"]
                st.dataframe(needs_summary, use_container_width=True, hide_index=True)

                st.markdown("**Contoh Pertanyaan Audiens Teratas:**")
                top_q = (
                    df_comments[df_comments["is_question"]]
                    .sort_values(by="likesCount", ascending=False)[["account", "text_raw", "likesCount"]]
                    .head(5)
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
                    cleaned_input = clean_nlp_text(input_teks)
                    if ml_model is not None and cleaned_input:
                        hasil = str(ml_model.predict([cleaned_input])[0])
                        if hasattr(ml_model, "predict_proba"):
                            proba = float(np.max(ml_model.predict_proba([cleaned_input])))
                            conf_str = f"{proba*100:.1f}% (LinearSVC)"
                        else:
                            conf_str = "LinearSVC"
                    else:
                        teks_lower = input_teks.lower()
                        kata_negatif = ["kurang", "jarang", "tidak", "gak", "nggak", "buruk", "jelek", "lambat", "susah", "sulit", "kecewa", "parah", "minim", "sepi", "telat", "ribet"]
                        kata_positif = ["bagus", "membantu", "keren", "mantap", "bermanfaat", "inovatif", "informatif", "hebat", "sukses", "inspiratif", "cepat", "jelas", "terbaik", "apresiasi", "dukung", "bangga"]
                        if any(k in teks_lower for k in kata_negatif):
                            hasil = "Negatif"
                        elif any(k in teks_lower for k in kata_positif):
                            hasil = "Positif"
                        else:
                            hasil = "Netral"
                        conf_str = "Fallback Rule"

                    if hasil == "Negatif":
                        st.error(f"Hasil Prediksi: **{hasil}** ({conf_str})")
                    elif hasil == "Positif":
                        st.success(f"Hasil Prediksi: **{hasil}** ({conf_str})")
                    else:
                        st.info(f"Hasil Prediksi: **{hasil}** ({conf_str})")

                    simpan_prediksi(input_teks, hasil, conf_str)
                    st.toast(f"Tersimpan: {hasil} ({conf_str})", icon="✅")
                else:
                    st.warning("Silakan ketik komentar terlebih dahulu.")

    with col_db:
        with st.container(border=True):
            st.subheader("🗄️ Riwayat Analisis (Database SQLite)")
            df_riwayat = ambil_riwayat()
            st.dataframe(df_riwayat, use_container_width=True, hide_index=True)
