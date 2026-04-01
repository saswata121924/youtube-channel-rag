# 🎬 YouTube Channel RAG

> Turn any YouTube channel into a searchable knowledge base. Ask questions across hundreds of videos without watching a single one.

---

## ✨ What It Does

- **Indexes** an entire YouTube channel's transcripts into ChromaDB
- **Embeds** chunks with Google Gemini `gemini-embedding-001`
- **Answers** natural-language questions using Gemini 2.5 Flash + retrieved context
- **Cites** source videos with relevance scores

## 🔍 Example Queries

| Query | What it does |
|-------|-------------|
| `What does Andrej Karpathy say about attention?` | Semantic search across all videos |
| `Summarize all videos about LangChain` | Topic-level summarization |
| `Find every time RAG was mentioned` | Concept tracking |
| `What are the top tips about fine-tuning?` | Synthesis across videos |

---

## 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| Transcript Fetcher | `youtube-transcript-api` + `yt-dlp` |
| Embeddings | Google `gemini-embedding-001` |
| Vector Store | ChromaDB (persistent, local) |
| LLM | `gemini-2.5-flash` |
| Frontend | Streamlit |

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone <this-repo>
cd youtube-rag

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and paste your Google API key (optional, can also be set in UI)
```

### 3. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🎮 Usage

### Step 1 — Configure
Paste your **Google API key** in the sidebar.

### Step 2 — Ingest a channel
Enter a YouTube channel URL (e.g. `https://www.youtube.com/@AndrejKarpathy`) and click **Start Ingestion**.

The pipeline will:
1. Fetch video list via `yt-dlp`
2. Download transcripts via `youtube-transcript-api`
3. Chunk text into 400-token overlapping segments
4. Embed & upsert into ChromaDB

> ⚡ Only new videos are processed — re-running skips already-indexed ones.

### Step 3 — Ask questions
Type any question and click **Ask →**. The app will:
1. Embed your query
2. Retrieve top-8 relevant chunks (cosine similarity)
3. Feed context + question to Gemini 2.5 Flash
4. Return a cited answer with source video links

---

## 📁 Project Structure

```
youtube-rag/
├── app.py                  # Streamlit frontend
├── requirements.txt
├── .env.example
├── src/
│   ├── __init__.py
│   ├── ingest.py   # Fetching, chunking, indexing
│   └── rag_engine.py       # Retrieval + generation
└── chroma_db/              # Auto-created: vector store on disk
```

---

## ⚙️ Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| Chunk size | 400 tokens | Tokens per chunk |
| Chunk overlap | 50 tokens | Overlap between chunks |
| Top-K retrieval | 8 chunks | Chunks sent to LLM |
| Max videos | 50 | Videos to index per run |
| Embed model | `gemini-embedding-001` | ~$0.00 / 1M tokens (Free tier) |
| LLM | `gemini-2.5-flash` | Fast and capable |

---

## 💡 Tips

- **Channels without auto-captions** will have no transcript — videos are skipped gracefully.
- ChromaDB persists to `./chroma_db/` — delete this folder to reset.
- You can index **multiple channels** into the same DB; each chunk stores its channel name.
- For large channels (200+ videos), expect ~5–10 minutes of ingestion time.

---

## 📝 License

MIT
