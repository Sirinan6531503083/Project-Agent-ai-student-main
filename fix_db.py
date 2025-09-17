# fix_db.py — เพิ่มคอลัมน์ที่หายไปให้ตาราง interactions ถ้ายังไม่มี
import sqlite3

conn = sqlite3.connect("mfu.db")
cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='interactions'")
has_table = cur.fetchone() is not None

if not has_table:
    conn.execute("""
    CREATE TABLE IF NOT EXISTS interactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        user_agent TEXT,
        question  TEXT,
        answer    TEXT,
        ctx_json  TEXT,
        ts        TEXT
    )
    """)
else:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(interactions)").fetchall()}
    for missing in {"session_id", "ctx_json"} - cols:
        conn.execute(f"ALTER TABLE interactions ADD COLUMN {missing} TEXT;")

conn.commit(); conn.close()
print("✅ DB schema OK")
