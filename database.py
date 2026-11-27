import sqlite3
import pandas as pd
from datetime import datetime

DB_NAME = "brida_social.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS riwayat_sentimen (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            komentar TEXT NOT NULL,
            sentimen TEXT NOT NULL,
            waktu_input TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def simpan_prediksi(komentar, sentimen):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT INTO riwayat_sentimen (komentar, sentimen, waktu_input) VALUES (?, ?, ?)",
        (komentar, sentimen, waktu)
    )
    conn.commit()
    conn.close()

def ambil_riwayat():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM riwayat_sentimen ORDER BY id DESC", conn)
    conn.close()
    return df