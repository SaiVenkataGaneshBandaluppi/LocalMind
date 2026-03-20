# LocalMind

![LocalMind Logo](assets/logo.svg)

Chat with your documents using a fully local AI. No API keys, no internet, no cloud.

[Demo GIF here]

---

## What it does

LocalMind is a local RAG (Retrieval-Augmented Generation) chatbot. You upload PDF or TXT documents, and then ask questions about them in plain language. The AI finds the most relevant passages from your documents and answers based only on what is in them.

**Everything runs locally. Your documents never leave your machine. No API keys, no internet connection required.**

---

## Features

- Upload PDF and TXT documents (up to 10 MB each)
- Automatic text chunking with overlap for accurate retrieval
- Vector search using cosine similarity over in-memory embeddings
- Streaming responses word by word as the model generates
- Source attribution on every answer — see exactly which document and chunk was used
- Multiple documents supported in the same session
- Clean dark-themed single-page interface
- Rate limiting, input validation, and security headers built in

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI 0.135.1, uvicorn |
| Frontend | Single-file HTML/CSS/JS (no frameworks) |
| Embeddings | nomic-embed-text via Ollama |
| Chat model | llama3.1:8b-instruct-q4_K_M via Ollama |
| PDF parsing | PyMuPDF |
| Vector search | NumPy cosine similarity (in-memory) |
| Rate limiting | slowapi |

---

## Prerequisites

- Python 3.11 or 3.12
- [Ollama](https://ollama.com/) installed and running
- The following models pulled in Ollama:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b-instruct-q4_K_M
```

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/SaiVenkataGaneshBandaluppi/LocalMind.git
cd LocalMind

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env if your Ollama is not on the default port

# 5. Start Ollama (if not already running)
ollama serve

# 6. Run LocalMind
uvicorn app.main:app --host 0.0.0.0 --port 8006
```

Open your browser at `http://localhost:8006`.

---

## Usage

1. Click "Drop a file here or click to browse" and select a PDF or TXT file.
2. Click **Upload** and wait for the chunk count to appear.
3. Type a question in the chat input and press **Enter** or click **Send**.
4. The answer streams in word by word. Source references appear below each answer showing which document and chunk the answer came from.
5. Upload more documents to expand the knowledge base — all documents stay active for the session.

---

## Supported File Types

| Type | Extension | Notes |
|---|---|---|
| PDF | .pdf | Text-based PDFs; scanned image PDFs will have no text |
| Plain text | .txt | Must be UTF-8 encoded |

---

## License

MIT — see [LICENSE](LICENSE)
