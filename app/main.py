# MIT License
# Copyright (c) 2026 LocalMind

import io
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import fitz
import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _load_env_file() -> None:
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


_load_env_file()

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL: str = "nomic-embed-text"
CHAT_MODEL: str = "llama3.1:8b-instruct-q4_K_M"
MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10 MB
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50
TOP_K: int = 3
MAX_QUESTION_LENGTH: int = 1000
MAX_TOKENS: int = 1024
EMBED_TIMEOUT: float = 30.0
CHAT_TIMEOUT: float = 120.0
HEALTH_TIMEOUT: float = 5.0


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[
        logging.FileHandler("localmind.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("localmind")


# ---------------------------------------------------------------------------
# In-memory vector store
# ---------------------------------------------------------------------------

document_store: list[dict] = []


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

limiter = Limiter(key_func=get_remote_address)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    await _check_ollama()
    yield


async def _check_ollama() -> None:
    try:
        async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if response.status_code == 200:
                logger.info("Ollama connection verified at %s", OLLAMA_BASE_URL)
            else:
                logger.error(
                    "Ollama returned status %d on startup check", response.status_code
                )
    except Exception as exc:
        logger.error("Ollama not reachable on startup: %s", exc)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# ---------------------------------------------------------------------------
# Middleware: security headers
# ---------------------------------------------------------------------------

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'"
        )
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )
        response.headers["Cache-Control"] = "no-store"
        if "server" in response.headers:
            del response.headers["server"]
        if "x-powered-by" in response.headers:
            del response.headers["x-powered-by"]
        return response


app.add_middleware(SecurityHeadersMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8006", "http://127.0.0.1:8006"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------------
# Input sanitisation helpers
# ---------------------------------------------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]{0,200}>")
_CRLF_RE = re.compile(r"[\r\n]")

PROMPT_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(r"ignore\s+(previous|all)\s+instructions", re.IGNORECASE),
    re.compile(r"forget\s+everything", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"disregard\s+(all|previous)", re.IGNORECASE),
    re.compile(r"new\s+instructions?\s*:", re.IGNORECASE),
    re.compile(r"override\s+instructions?", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"act\s+as\s+(if\s+you\s+are|a\b)", re.IGNORECASE),
]


def sanitize_log_value(value: str) -> str:
    return _CRLF_RE.sub(" ", value)


def sanitize_text_input(text: str) -> str:
    text = _HTML_TAG_RE.sub("", text)
    text = re.sub(r"(?i)javascript\s*:", "", text)
    text = re.sub(r"(?i)data\s*:", "", text)
    return text.strip()


def has_prompt_injection(text: str) -> bool:
    return any(p.search(text) for p in PROMPT_INJECTION_PATTERNS)


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += size - overlap
    return chunks


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------

async def get_embedding(text: str) -> list[float]:
    async with httpx.AsyncClient(timeout=EMBED_TIMEOUT) as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
        )
        response.raise_for_status()
        return response.json()["embedding"]


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def retrieve_top_chunks(query_embedding: list[float], top_k: int = TOP_K) -> list[dict]:
    if not document_store:
        return []
    scored = sorted(
        document_store,
        key=lambda item: cosine_similarity(query_embedding, item["embedding"]),
        reverse=True,
    )
    return scored[:top_k]


# ---------------------------------------------------------------------------
# File validation
# ---------------------------------------------------------------------------

def is_valid_pdf(content: bytes) -> bool:
    return content[:4] == b"%PDF"


def is_valid_txt(content: bytes) -> bool:
    try:
        content.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def clean_question(cls, v: str) -> str:
        cleaned = sanitize_text_input(v)
        if not cleaned:
            raise ValueError("Question is empty after sanitisation")
        if len(cleaned) > MAX_QUESTION_LENGTH:
            raise ValueError(f"Question exceeds {MAX_QUESTION_LENGTH} characters")
        return cleaned


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html_path = Path(__file__).parent.parent / "frontend" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT) as client:
            r = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception as exc:
        logger.debug("Health check: Ollama unreachable: %s", exc)
    return JSONResponse({
        "status": "ok" if ollama_ok else "degraded",
        "ollama": "connected" if ollama_ok else "unreachable",
        "documents_loaded": len(document_store),
    })


@app.post("/upload")
@limiter.limit("5/minute")
async def upload_document(request: Request, file: UploadFile = File(...)):
    original_name = file.filename or ""

    if not re.fullmatch(r"[A-Za-z0-9_\-\. ]{1,200}", original_name):
        logger.warning("Rejected filename: %s", sanitize_log_value(original_name))
        raise HTTPException(status_code=400, detail="Invalid filename characters")

    ext = Path(original_name).suffix.lower()
    if ext not in {".pdf", ".txt"}:
        logger.warning("Rejected file extension: %s", sanitize_log_value(ext))
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are accepted")

    content = await file.read()

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="File is empty")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit")

    if ext == ".pdf":
        if not is_valid_pdf(content):
            logger.warning("File failed PDF magic byte check")
            raise HTTPException(status_code=400, detail="Invalid PDF content")
        try:
            doc = fitz.open(stream=io.BytesIO(content), filetype="pdf")
            pages = [page.get_text() for page in doc]
            doc.close()
            raw_text = "\n".join(pages)
        except Exception:
            logger.exception("PDF parsing error")
            raise HTTPException(status_code=400, detail="Could not parse PDF")
    else:
        if not is_valid_txt(content):
            raise HTTPException(status_code=400, detail="File is not valid UTF-8 text")
        raw_text = content.decode("utf-8")

    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="No readable text found in file")

    safe_name = re.sub(r"[^A-Za-z0-9_\-\.]", "_", original_name)[:100]
    chunks = chunk_text(raw_text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Could not extract any chunks")

    embedded: list[dict] = []
    for idx, chunk in enumerate(chunks):
        try:
            embedding = await get_embedding(chunk)
        except Exception:
            logger.exception("Embedding failed for chunk %d of %s", idx, safe_name)
            raise HTTPException(status_code=500, detail="Embedding generation failed")
        embedded.append({
            "doc_name": safe_name,
            "chunk_index": idx,
            "text": chunk,
            "embedding": embedding,
        })

    document_store.extend(embedded)
    logger.info(
        "Document stored: %s, chunks: %d",
        sanitize_log_value(safe_name),
        len(chunks),
    )
    return JSONResponse({
        "doc_name": safe_name,
        "chunk_count": len(chunks),
        "message": f"Processed {len(chunks)} chunks from {safe_name}",
    })


@app.post("/chat")
@limiter.limit("10/minute")
async def chat(request: Request, body: ChatRequest):
    question = body.question

    if has_prompt_injection(question):
        logger.warning("Prompt injection pattern detected in question")
        raise HTTPException(status_code=400, detail="Invalid input")

    if not document_store:
        raise HTTPException(status_code=400, detail="No documents uploaded yet")

    try:
        query_embedding = await get_embedding(question)
    except Exception:
        logger.exception("Failed to embed question")
        raise HTTPException(status_code=500, detail="Failed to process question")

    top_chunks = retrieve_top_chunks(query_embedding, TOP_K)
    if not top_chunks:
        raise HTTPException(status_code=400, detail="No relevant content found")

    context_blocks = [
        f"[Source: {c['doc_name']}, chunk {c['chunk_index'] + 1}]\n{c['text']}"
        for c in top_chunks
    ]
    context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful assistant that answers questions using only the provided "
        "document context. If the answer is not in the context, say so clearly. "
        "Do not fabricate information. Be concise and accurate."
    )
    user_message = f"Context:\n\n{context}\n\nQuestion: {question}"

    sources = [
        {"doc_name": c["doc_name"], "chunk_index": c["chunk_index"] + 1}
        for c in top_chunks
    ]

    async def stream() -> AsyncGenerator[str, None]:
        yield json.dumps({"type": "sources", "sources": sources}) + "\n"
        try:
            async with httpx.AsyncClient(timeout=CHAT_TIMEOUT) as client:
                async with client.stream(
                    "POST",
                    f"{OLLAMA_BASE_URL}/api/chat",
                    json={
                        "model": CHAT_MODEL,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_message},
                        ],
                        "stream": True,
                        "options": {"num_predict": MAX_TOKENS},
                    },
                ) as response:
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if "message" in data and "content" in data["message"]:
                            yield json.dumps(
                                {"type": "token", "content": data["message"]["content"]}
                            ) + "\n"
                        if data.get("done"):
                            yield json.dumps({"type": "done"}) + "\n"
                            break
        except httpx.TimeoutException:
            logger.error("Ollama chat request timed out")
            yield json.dumps({"type": "error", "content": "Request timed out"}) + "\n"
        except Exception:
            logger.exception("Chat streaming error")
            yield json.dumps({"type": "error", "content": "An error occurred"}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")
