"""
ingest.py
Fetches video metadata + transcripts for a YouTube channel and stores them in ChromaDB.
"""

import re
import time
import hashlib
from typing import Optional
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from google import genai
import tiktoken

# ── constants ────────────────────────────────────────────────────────────────
CHUNK_TOKENS   = 400        # tokens per chunk
CHUNK_OVERLAP  = 50         # token overlap between chunks
EMBED_MODEL    = "gemini-embedding-001"
COLLECTION     = "youtube_rag"

# ── helpers ──────────────────────────────────────────────────────────────────

def _video_id(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else url


def _chunk_text(text: str, video_id: str, video_title: str,
                channel: str, max_tokens=CHUNK_TOKENS, overlap=CHUNK_OVERLAP):
    """Split transcript text into overlapping token chunks."""
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks = []
    start = 0
    idx   = 0
    while start < len(tokens):
        end     = min(start + max_tokens, len(tokens))
        segment = enc.decode(tokens[start:end])
        chunk_id = hashlib.md5(f"{video_id}-{idx}".encode()).hexdigest()
        chunks.append({
            "id":       chunk_id,
            "text":     segment,
            "metadata": {
                "video_id":    video_id,
                "video_title": video_title,
                "channel":     channel,
                "chunk_index": idx,
                "url":         f"https://www.youtube.com/watch?v={video_id}",
            }
        })
        start += max_tokens - overlap
        idx   += 1
    return chunks


# ── channel scraping ─────────────────────────────────────────────────────────

def fetch_channel_videos(channel_url: str, max_videos: int = 50) -> list[dict]:
    """Return list of {id, title, url} for up to max_videos from a channel."""
    # Ensure url points to the videos tab to avoid getting shelves/playlists
    if "/@" in channel_url and not channel_url.endswith("/videos"):
        channel_url = channel_url.rstrip("/") + "/videos"
        
    ydl_opts = {
        "quiet":          True,
        "extract_flat":   True,
        "playlist_items": f"1-{max_videos}",
        "ignoreerrors":   True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)

    videos = []
    entries = info.get("entries", []) if info else []
    for e in entries:
        if not e or e.get("_type") == "playlist":
            continue
        vid_id = e.get("id", "")
        if not vid_id:
            continue
        videos.append({
            "id":    vid_id,
            "title": e.get("title", "Untitled"),
            "url":   f"https://www.youtube.com/watch?v={vid_id}",
        })
    return videos


def fetch_transcript(video_id: str) -> Optional[str]:
    """Return full transcript text or None if unavailable."""
    try:
        api = YouTubeTranscriptApi()
        transcript = api.fetch(video_id)
        return " ".join(s.text for s in transcript)
    except (NoTranscriptFound, TranscriptsDisabled):
        return None
    except Exception:
        return None


# ── ChromaDB ─────────────────────────────────────────────────────────────────

class GeminiEmbeddingFunction(EmbeddingFunction):
    def __init__(self, api_key: str, model_name: str = EMBED_MODEL):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:
        import time
        all_embeddings = []
        batch_size = 50
        
        for i in range(0, len(input), batch_size):
            batch = input[i:i+batch_size]
            for attempt in range(5):
                try:
                    response = self.client.models.embed_content(
                        model=self.model_name,
                        contents=batch
                    )
                    all_embeddings.extend([e.values for e in response.embeddings])
                    time.sleep(1) # Sleep between batches
                    break
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        if attempt == 4:
                            raise e
                        time.sleep(5 * (attempt + 1))
                    else:
                        raise e
        return all_embeddings


def get_collection(google_api_key: str, persist_dir: str = "./chroma_db"):
    client = chromadb.PersistentClient(path=persist_dir)
    ef = GeminiEmbeddingFunction(api_key=google_api_key)
    return client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def already_indexed(collection, video_id: str) -> bool:
    results = collection.get(where={"video_id": video_id}, limit=1)
    return len(results["ids"]) > 0


def index_video(collection, video: dict, transcript: str, channel: str):
    chunks = _chunk_text(transcript, video["id"], video["title"], channel)
    if not chunks:
        return 0
    collection.upsert(
        ids       = [c["id"]   for c in chunks],
        documents = [c["text"] for c in chunks],
        metadatas = [c["metadata"] for c in chunks],
    )
    return len(chunks)


# ── main ingestion pipeline ───────────────────────────────────────────────────

def ingest_channel(
    channel_url: str,
    google_api_key: str,
    max_videos: int = 50,
    persist_dir: str = "./chroma_db",
    progress_callback=None,          # callable(current, total, message)
) -> dict:
    collection = get_collection(google_api_key, persist_dir)
    channel_name = channel_url.rstrip("/").split("/")[-1]

    videos = fetch_channel_videos(channel_url, max_videos)
    total  = len(videos)
    stats  = {"total": total, "indexed": 0, "skipped": 0, "failed": 0, "chunks": 0}

    for i, video in enumerate(videos):
        msg = f"Processing: {video['title'][:60]}…"
        if progress_callback:
            progress_callback(i, total, msg)

        if already_indexed(collection, video["id"]):
            stats["skipped"] += 1
            continue

        transcript = fetch_transcript(video["id"])
        if not transcript:
            stats["failed"] += 1
            continue

        n = index_video(collection, video, transcript, channel_name)
        stats["indexed"] += 1
        stats["chunks"]  += n
        time.sleep(0.3)   # be polite

    if progress_callback:
        progress_callback(total, total, "Done!")
    return stats
