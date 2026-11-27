import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import base64
import os
from datetime import datetime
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

# 2. Fungsi Helper Mengubah Gambar Lokal Menjadi Base64
def get_base64_image():
    kandidat_file = [
        "assets/assetsbanner_bg.jpg",
        "assets/banner_bg.jpg",
        "assets/banner_bg.png",
        "assets/assetsbanner_bg.png"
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
            linear-gradient(105deg, rgba(7, 13, 25, 0.88) 0%, rgba(15, 23, 42, 0.68) 55%, rgba(230, 57, 70, 0.22) 100%),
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

# 3. Injeksi Google Fonts (Outfit & Space Grotesk) + CSS Lengkap
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

    /* Sembunyikan header/toolbar putih bawaan Streamlit agar bagian atas tidak terpotong */
    header[data-testid="stHeader"] {
        display: none !important;
    }
    #MainMenu, footer {
        visibility: hidden !important;
    }

    /* Latar belakang utama Dark Navy modern */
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

    /* 4 Kartu KPI Bawah */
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

    /* Jarak Pembatas Navigasi */
    .nav-spacer {
        height: 26px;
        width: 100%;
    }

    /* SEMUA TOMBOL: Rounded Penuh Sejak Awal (Baik Putih Maupun Merah) */
    div[data-testid="stButton"] > button {
        border-radius: 999px !important;
        padding: 10px 26px !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        transition: all 0.25s ease !important;
    }

    /* Tombol Background Putih (Tidak Aktif) -> Teks Hitam Gelap Kontras */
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

    /* Tombol Background Merah (Aktif / Submit) -> Teks Putih Bersih */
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

    /* Kotak Input Komentar (Textarea) -> Latar Putih, Teks & Placeholder Hitam Gelap */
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

    /* Kartu Kontainer Grafik & Tabel Dark Glass */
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
    
    /* Warna Teks Heading & Label di Luar Tombol/Input Putih */
    h1, h2, h3, h4, li, label, .stMarkdown p {
        font-family: 'Outfit', sans-serif !important;
        color: #F8FAFC !important;
    }
</style>
""", unsafe_allow_html=True)

# 4. Memuat & Membersihkan Dataset Asli
@st.cache_data
def load_data():
    df = pd.read_csv("assets/dataset_analitiksainsdata_2026-11-19_10-15-03-828.csv")
    df["likes_clean"] = df["likesCount"].apply(lambda x: x if x >= 0 else None)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["bulan"] = df["timestamp"].dt.to_period("M").astype(str)
    return df

df = load_data()

# Hitung metrik utama
total_post = len(df)
mean_likes = df["likes_clean"].mean()
total_comments = int(df["commentsCount"].sum())
total_akun = df["ownerUsername"].nunique()

# 5. Hero Section Bersih dengan Teks Scramble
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
        max-width: 680px;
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
                <div class="brand-sub">BRIDA KOTA SURABAYA</div>
            </div>
        </div>
        <div class="status-badge">
            <span class="pulse-green"></span>
            DASHBOARD AKTIF &nbsp;|&nbsp; <span id="live-clock">--:--:-- WIB</span>
        </div>
    </div>

    <div class="hero-card">
        <div class="pill-instansi">
            <span class="dot-red"></span> SOCIAL MEDIA ANALYTICS • BRIDA SURABAYA
        </div>
        <div class="hero-title">
            Membangun masa depan<br>Surabaya lewat <span id="scramble-text" class="scramble-word">brida</span>
        </div>
        <p class="hero-desc">
            Dashboard pemantauan performa konten media sosial, pemodelan topik strategis, dan analisis sentimen publik secara interaktif.
        </p>
    </div>

    <script>
        // Jam WIB Real-time
        function updateClock() {{
            const now = new Date();
            const jam = now.toLocaleTimeString('id-ID', {{ hour12: false }});
            document.getElementById('live-clock').innerText = jam + ' WIB';
        }}
        setInterval(updateClock, 1000);
        updateClock();

        // Animasi Text Scramble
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

        const phrases = ['brida', 'riset', 'inovasi', 'data', 'kolaborasi'];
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

# 6. Bar 4 Kartu Statistik Sejajar
k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box">📊</div>
        <div>
            <div class="kpi-val">{total_post}</div>
            <div class="kpi-label">Postingan Dianalisis</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box kpi-icon-red">❤️</div>
        <div>
            <div class="kpi-val">{mean_likes:,.1f}</div>
            <div class="kpi-label">Rata-rata Likes</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box">💬</div>
        <div>
            <div class="kpi-val">{total_comments:,}</div>
            <div class="kpi-label">Total Komentar</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon-box kpi-icon-red">🏛️</div>
        <div>
            <div class="kpi-val">{total_akun}</div>
            <div class="kpi-label">Akun Ekosistem Riset</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# 7. Navigasi Pill Menu (Rounded Sejak Awal + Teks Kontras)
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "performa"

st.markdown('<div class="nav-spacer"></div>', unsafe_allow_html=True)

nav1, nav2, nav3, nav_empty = st.columns([1.4, 1.3, 1.35, 3.4])
with nav1:
    if st.button(
        "⚡ Eksplorasi Performa",
        type="primary" if st.session_state.active_tab == "performa" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_tab = "performa"
        st.rerun()
with nav2:
    if st.button(
        "🏷️ Topik & Hashtag",
        type="primary" if st.session_state.active_tab == "topik" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_tab = "topik"
        st.rerun()
with nav3:
    if st.button(
        "🧠 Simulasi Sentimen",
        type="primary" if st.session_state.active_tab == "sentimen" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_tab = "sentimen"
        st.rerun()

st.markdown('<div class="nav-spacer"></div>', unsafe_allow_html=True)

# ==========================================
# KONTEN 1: EKSPLORASI PERFORMA
# ==========================================
if st.session_state.active_tab == "performa":
    c_chart1, c_chart2 = st.columns([1.8, 1], gap="medium")
    
    with c_chart1:
        with st.container(border=True):
            st.subheader("Tren Rata-rata Likes Bulanan")
            df_tren = df.groupby("bulan", as_index=False)["likes_clean"].mean().dropna()
            fig_line = px.area(df_tren, x="bulan", y="likes_clean", markers=True)
            fig_line.update_traces(
                line=dict(color="#E63946", width=3),
                marker=dict(size=8, color="#60A5FA"),
                fillcolor="rgba(230, 57, 70, 0.15)"
            )
            fig_line.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Outfit"),
                xaxis=dict(showgrid=False, title="Periode Bulan"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.06)", title="Rata-rata Likes"),
                margin=dict(t=15, b=10, l=0, r=10),
                height=320
            )
            st.plotly_chart(fig_line, use_container_width=True)

    with c_chart2:
        with st.container(border=True):
            st.subheader("Proporsi Format Konten")
            df_tipe = df["type"].value_counts().reset_index()
            df_tipe.columns = ["Format", "Jumlah"]
            fig_donut = px.pie(
                df_tipe, values="Jumlah", names="Format", hole=0.55,
                color_discrete_sequence=["#E63946", "#3B82F6", "#8B5CF6"]
            )
            fig_donut.update_traces(
                textfont=dict(color="#FFFFFF", size=14, family="Outfit")
            )
            fig_donut.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Outfit"),
                margin=dict(t=15, b=10, l=0, r=0),
                height=320,
                legend=dict(
                    orientation="h",
                    y=-0.12,
                    x=0.5,
                    xanchor="center",
                    font=dict(color="#F8FAFC", size=13, family="Outfit")
                )
            )
            st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("Top 10 Postingan dengan Interaksi Tertinggi")
        top_posts = df.dropna(subset=["likes_clean"]).sort_values(by="likes_clean", ascending=False)[
            ["ownerUsername", "type", "likes_clean", "commentsCount", "bulan", "caption"]
        ].head(10)
        top_posts.columns = ["Akun Instagram", "Format", "Likes", "Komentar", "Periode", "Ringkasan Caption"]
        st.dataframe(top_posts, use_container_width=True, hide_index=True)

# ==========================================
# KONTEN 2: TOPIK & HASHTAG
# ==========================================
elif st.session_state.active_tab == "topik":
    c_left, c_right = st.columns([1.2, 1], gap="medium")
    with c_left:
        with st.container(border=True):
            st.subheader("Top 10 Hashtag Paling Populer")
            hashtag_cols = [c for c in df.columns if c.startswith("hashtags/")]
            all_tags = pd.Series(df[hashtag_cols].values.ravel()).dropna()
            top_tags = all_tags.value_counts().head(10).reset_index()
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
                height=360
            )
            st.plotly_chart(fig_tag, use_container_width=True)

    with c_right:
        with st.container(border=True):
            st.subheader("Klaster Topik Utama (NMF)")
            st.markdown("""
            Pemodelan topik mengelompokkan narasi komunikasi publik ke dalam 3 fokus utama:
            
            * **01 — Riset & Inovasi Teknologi:** Dominasi tagar `#BRIN`, `#RisetInovasi`, dan diseminasi hasil penelitian terapan yang meraih interaksi tertinggi.
            * **02 — Ekosistem Inovasi Surabaya & Jatim:** Publikasi kompetisi inovasi daerah, diseminasi kebijakan, serta kolaborasi oleh `@bridajatim` dan `@bridasurabaya`.
            * **03 — Edukasi Lingkungan & Agenda Publik:** Informasi konservasi Kebun Raya Mangrove Surabaya dan agenda pameran inovasi (`#IISE2026`).
            """)

# ==========================================
# KONTEN 3: SIMULASI SENTIMEN LIVE (SQLITE)
# ==========================================
elif st.session_state.active_tab == "sentimen":
    col_in, col_db = st.columns([1, 1.5], gap="medium")
    with col_in:
        with st.container(border=True):
            st.subheader("Uji Klasifikasi Sentimen")
            input_teks = st.text_area(
                "Masukkan komentar warga:",
                placeholder="Contoh: Program riset dan inovasi BRIDA Surabaya sangat bermanfaat bagi masyarakat!",
                height=130
            )
            if st.button("⚡ Analisis & Simpan", type="primary", use_container_width=True):
                if input_teks.strip():
                    teks_lower = input_teks.lower()

                    kata_negatif = [
                        "kurang", "jarang", "tidak", "gak", "nggak", "buruk", "jelek",
                        "lambat", "susah", "sulit", "membingungkan", "kecewa", "parah",
                        "minim", "sepi", "basi", "telat", "ribet", "membosankan"
                    ]
                    kata_positif = [
                        "bagus", "membantu", "keren", "mantap", "bermanfaat", "inovatif",
                        "informatif", "hebat", "sukses", "inspiratif", "cepat", "jelas",
                        "terbaik", "apresiasi", "dukung", "bangga", "edukatif"
                    ]

                    if any(k in teks_lower for k in kata_negatif):
                        hasil = "Negatif"
                        st.toast(f"Tersimpan dengan sentimen: {hasil}", icon="⚠️")
                        st.error(f"Hasil Prediksi: **{hasil}**")
                    elif any(k in teks_lower for k in kata_positif):
                        hasil = "Positif"
                        st.toast(f"Tersimpan dengan sentimen: {hasil}", icon="✅")
                        st.success(f"Hasil Prediksi: **{hasil}**")
                    else:
                        hasil = "Netral"
                        st.toast(f"Tersimpan dengan sentimen: {hasil}", icon="ℹ️")
                        st.info(f"Hasil Prediksi: **{hasil}**")

                    simpan_prediksi(input_teks, hasil)
                else:
                    st.warning("Silakan ketik komentar terlebih dahulu.")

    with col_db:
        with st.container(border=True):
            st.subheader("Riwayat Analisis (Database SQLite)")
            df_riwayat = ambil_riwayat()
            st.dataframe(df_riwayat, use_container_width=True, hide_index=True)