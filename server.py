# server.py
import os, json, uuid, sqlite3
from datetime import datetime
from typing import List, Dict, Any

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from google import genai

# ========= ENV / CONFIG =========
load_dotenv()

FAISS_INDEX_FILE = os.getenv("FAISS_INDEX_FILE", "faiss.index")
META_FILE        = os.getenv("META_FILE", "metadatas.json")
DB_FILE          = os.getenv("DB_FILE", "mfu.db")

EMBED_MODEL      = os.getenv("EMBED_MODEL", "gemini-embedding-001")
LLM_MODEL        = os.getenv("LLM_MODEL", "gemini-1.5-flash")
TOP_K            = int(os.getenv("TOP_K", 4))
STRICT_MODE      = os.getenv("STRICT_MODE", "1") == "1"  # ตอบเฉพาะจากเอกสาร
CORS_ORIGINS     = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]

COOKIE_NAME      = os.getenv("COOKIE_NAME", "mfu_session")
COOKIE_SECURE    = os.getenv("COOKIE_SECURE", "0") == "1"

GOOGLE_API_KEY   = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY not set in environment (.env)")

client = genai.Client(api_key=GOOGLE_API_KEY)

# ========= APP / STATIC / CORS =========
app = FastAPI(title="MFU GPT API", version="1.0")

if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    index_html = os.path.join("static", "index.html")
    if os.path.exists(index_html):
        return FileResponse(index_html)
    return PlainTextResponse("MFU GPT API is running.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if CORS_ORIGINS == ["*"] else CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========= SQLITE (ทนสคีมา) =========
conn = sqlite3.connect(DB_FILE, check_same_thread=False)
conn.execute("""
CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    user_agent TEXT,
    question   TEXT,
    answer     TEXT,
    ctx_json   TEXT,
    ts         TEXT
)
""")
# กันกรณีตารางเก่าสร้างแล้ว แต่ยังไม่มีบางคอลัมน์
cols = {r[1] for r in conn.execute("PRAGMA table_info(interactions)").fetchall()}
for missing in {"session_id", "user_agent", "ctx_json"} - cols:
    conn.execute(f"ALTER TABLE interactions ADD COLUMN {missing} TEXT")
conn.commit()

# ========= LOAD INDEX + METADATA (รองรับทั้งฟอร์แมตเก่า/ใหม่) =========
if not (os.path.exists(FAISS_INDEX_FILE) and os.path.exists(META_FILE)):
    raise RuntimeError("Index/meta not found. Run `python ingest.py` first.")

index = faiss.read_index(FAISS_INDEX_FILE)

with open(META_FILE, "r", encoding="utf-8") as f:
    raw = json.load(f)

if isinstance(raw, dict) and "metadatas" in raw and "texts" in raw:
    metadatas: List[Dict[str, Any]] = raw["metadatas"]
    texts: List[str] = raw["texts"]
elif isinstance(raw, list):  # ฟอร์แมตเก่า หรือเผลอเขียนทับเป็น list
    metadatas = [{"source": it.get("source", ""), "chunk_index": i} for i, it in enumerate(raw)]
    texts     = [it.get("text", "") for it in raw]
else:
    raise RuntimeError("metadatas.json format not recognized. Please run `python ingest.py` again.")

# ========= HELPERS: session / embed / search / prompt =========
def ensure_session_id(request: Request, set_on: JSONResponse) -> str:
    sid = request.cookies.get(COOKIE_NAME)
    if not sid:
        sid = uuid.uuid4().hex
        set_on.set_cookie(
            COOKIE_NAME, sid,
            httponly=True, samesite="lax",
            secure=COOKIE_SECURE, max_age=60*60*24*365
        )
    return sid

def embed_query(q: str) -> np.ndarray:
    """
    ใช้ Gemini Embedding API → คืนเวกเตอร์ shape (1, d) และ normalize L2
    """
    resp = client.models.embed_content(model=EMBED_MODEL, contents=[q])
    # google-genai response: .embeddings[0].values
    vec = np.array(resp.embeddings[0].values, dtype="float32").reshape(1, -1)
    faiss.normalize_L2(vec)
    return vec

def search(q: str, top_k: int = TOP_K):
    qv = embed_query(q)
    D, I = index.search(qv, top_k)
    out = []
    for score, idx in zip(D[0], I[0]):
        if 0 <= idx < len(texts):
            out.append({
                "score": float(score),
                "text": texts[idx],
                "source": metadatas[idx]["source"],
                "chunk_index": metadatas[idx].get("chunk_index", idx)
            })
    return out

def build_prompt(context_items, question: str) -> str:
    # ตอบจาก context เท่านั้น + บังคับอ้างอิงไฟล์
    ctx_lines = []
    for it in context_items:
        ctx_lines.append(
            f"[source: {it['source']} | chunk {it['chunk_index']} | score={it['score']:.3f}]\n{it['text']}"
        )
    ctx_str = "\n\n".join(ctx_lines) if ctx_lines else "(no context found)"

    rules = (
        "บทบาท: คุณเป็นผู้ช่วย MFU RAG ที่ตอบได้เฉพาะจากเอกสารใน Context เท่านั้น\n"
        "- ถ้าไม่พบคำตอบใน Context ให้ตอบสั้นๆ ว่า 'ไม่พบในเอกสารที่มีอยู่'\n"
        "- ทุกประโยคที่เป็นข้อเท็จจริงต้องใส่ 'อ้างอิง:' ตามด้วย path ไฟล์จาก Context\n"
        "- ห้ามเดา, ห้ามเติมความเห็นส่วนตัว, ห้ามอ้างอิงเว็บภายนอก\n"
        "- ใช้ภาษาไทย กระชับ ชัดเจน\n"
    )
    prompt = (
        f"{rules}\n"
        f"Context:\n{ctx_str}\n\n"
        f"คำถาม: {question}\n"
        "รูปแบบคำตอบ: ตอบเป็นย่อหน้าสั้นๆ และลงท้ายด้วยบรรทัด 'อ้างอิง: <path1>; <path2>'\n"
    )
    return prompt

def llm_answer(prompt: str) -> str:
    resp = client.models.generate_content(model=LLM_MODEL, contents=prompt)
    return (resp.text or "").strip()

def enforce_citations(answer: str, ctx) -> str:
    # ถ้ายังไม่มี 'อ้างอิง:' ให้เติมจาก context เพื่อกันหลุด
    if "อ้างอิง:" not in answer:
        paths = sorted({it["source"] for it in ctx})[:5]
        answer = f"{answer}\nอ้างอิง: " + "; ".join(paths) if paths else f"{answer}\nอ้างอิง: -"
    return answer

# ========= ENDPOINTS =========
@app.get("/api/health")
def api_health():
    return {"ok": True, "index": os.path.getsize(FAISS_INDEX_FILE) if os.path.exists(FAISS_INDEX_FILE) else 0}

@app.get("/api/ask")
def api_ask(request: Request, q: str, debug: int = Query(default=0, ge=0, le=1)):
    """
    แก้ปัญหา Content-Length: สร้าง JSONResponse ทีเดียว ‘หลัง’ ประกอบ payload เสร็จ
    และค่อย set_cookie ใส่ response นั้น → ไม่แก้ resp.body ภายหลังอีก
    """
    if not q or not q.strip():
        raise HTTPException(400, "q is empty")

    ctx = search(q)

    prompt = None
    if STRICT_MODE and not ctx:
        ans = "ไม่พบในเอกสารที่มีอยู่\nอ้างอิง: -"
    else:
        prompt = build_prompt(ctx, q)
        ans = llm_answer(prompt)
        ans = enforce_citations(ans, ctx)

    payload = {"answer": ans}
    if debug == 1:
        payload["context"] = ctx
        if prompt:
            payload["prompt_preview"] = prompt[:2000]

    resp = JSONResponse(payload)                # ← สร้างทีเดียว
    session_id = ensure_session_id(request, resp)  # ← แล้วค่อย set-cookie

    # log ลงฐานข้อมูล
    conn.execute(
        "INSERT INTO interactions(session_id,user_agent,question,answer,ctx_json,ts) VALUES (?,?,?,?,?,?)",
        (session_id, request.headers.get("user-agent", ""),
         q, ans, json.dumps(ctx, ensure_ascii=False), datetime.utcnow().isoformat())
    )
    conn.commit()

    return resp

@app.get("/api/history")
def api_history(request: Request, limit: int = 50):
    sid = request.cookies.get(COOKIE_NAME)
    if not sid:
        return {"items": []}
    cur = conn.execute(
        "SELECT question, answer, ts FROM interactions WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (sid, limit),
    )
    rows = [{"question": r[0], "answer": r[1], "ts": r[2]} for r in cur.fetchall()]
    return {"items": rows}

@app.get("/api/stats")
def api_stats():
    cur = conn.execute(
        "SELECT question, COUNT(*) c FROM interactions GROUP BY question ORDER BY c DESC LIMIT 20"
    )
    return {"popular": [{"question": r[0], "count": r[1]} for r in cur.fetchall()]}
