import sqlite3
import os
import tempfile
import pandas as pd
from datetime import datetime

# Gunakan folder sementara sistem (/tmp) saat di Streamlit Cloud agar memiliki izin tulis (read-write)
if os.path.exists("/mount/src"):
    DB_NAME = os.path.join(tempfile.gettempdir(), "brida_social.db")
else:
    DB_NAME = "brida_social.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS riwayat_sentimen (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            komentar TEXT NOT NULL,
            sentimen TEXT NOT NULL,
            confidence TEXT,
            waktu_input TEXT NOT NULL
        )
    """)
    try:
        c.execute("PRAGMA table_info(riwayat_sentimen)")
        cols = [row[1] for row in c.fetchall()]
        if "confidence" not in cols:
            c.execute("ALTER TABLE riwayat_sentimen ADD COLUMN confidence TEXT DEFAULT '-'")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()

def simpan_prediksi(komentar, sentimen, confidence="-"):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT INTO riwayat_sentimen (komentar, sentimen, confidence, waktu_input) VALUES (?, ?, ?, ?)",
        (komentar, sentimen, confidence, waktu)
    )
    conn.commit()
    conn.close()

def ambil_riwayat():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query(
        "SELECT id, komentar, sentimen, confidence, waktu_input FROM riwayat_sentimen ORDER BY id DESC",
        conn
    )
    conn.close()
    return df
