"""
rag_engine.py
Retrieval + generation layer on top of ChromaDB.
"""

from google import genai
from .ingest import get_collection

TOP_K    = 8      # chunks to retrieve
LLM      = "gemini-2.5-flash"

SYSTEM_PROMPT = """You are an expert research assistant with access to transcribed YouTube video content.
Your job is to answer questions accurately based ONLY on the provided transcript excerpts.

Guidelines:
- Always cite which video(s) your answer comes from (use the video title).
- If multiple videos cover the topic, synthesize insights across them.
- If the transcripts don't contain enough info, say so clearly.
- Be concise but thorough. Use bullet points for lists.
- When quoting, keep it brief and relevant.
"""


def query(
    question: str,
    google_api_key: str,
    persist_dir: str = "./chroma_db",
    top_k: int = TOP_K,
) -> dict:
    """
    Retrieve relevant chunks, generate an answer, return structured result.
    Returns: {answer, sources, chunks}
    """
    collection = get_collection(google_api_key, persist_dir)

    count = collection.count()
    if count == 0:
        return {
            "answer":  "No relevant content found. Your knowledge base is empty. Please index a YouTube channel first.",
            "sources": [],
            "chunks":  [],
        }

    # ── retrieval ────────────────────────────────────────────────────────────
    results = collection.query(
        query_texts    = [question],
        n_results      = min(top_k, count),
        include        = ["documents", "metadatas", "distances"],
    )

    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    if not docs:
        return {
            "answer":  "No relevant content found. Try indexing a channel first.",
            "sources": [],
            "chunks":  [],
        }

    # ── build context ─────────────────────────────────────────────────────────
    context_parts = []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        context_parts.append(
            f"[Excerpt {i+1} | Video: \"{meta['video_title']}\" | URL: {meta['url']}]\n{doc}"
        )
    context = "\n\n---\n\n".join(context_parts)

    # ── generate ──────────────────────────────────────────────────────────────
    client = genai.Client(api_key=google_api_key)
    response = client.models.generate_content(
        model    = LLM,
        contents = f"TRANSCRIPT EXCERPTS:\n\n{context}\n\n---\n\nQUESTION: {question}",
        config   = genai.types.GenerateContentConfig(
            system_instruction = SYSTEM_PROMPT,
            temperature        = 0.2,
            max_output_tokens  = 1500,
        )
    )
    answer = response.text

    # ── deduplicate sources ───────────────────────────────────────────────────
    seen    = set()
    sources = []
    for meta, dist in zip(metas, distances):
        vid = meta["video_id"]
        if vid not in seen:
            seen.add(vid)
            sources.append({
                "title":      meta["video_title"],
                "url":        meta["url"],
                "relevance":  round((1 - dist) * 100, 1),
            })

    return {
        "answer":  answer,
        "sources": sources,
        "chunks":  [{"text": d, "meta": m} for d, m in zip(docs, metas)],
    }


def get_stats(google_api_key: str, persist_dir: str = "./chroma_db") -> dict:
    """Return collection stats."""
    try:
        col   = get_collection(google_api_key, persist_dir)
        count = col.count()
        if count == 0:
            return {"chunks": 0, "videos": 0, "channel": "—"}
        # sample to find channel name & unique video count
        sample = col.get(limit=min(count, 10000), include=["metadatas"])
        metas  = sample["metadatas"]
        videos  = {m["video_id"] for m in metas}
        channel = metas[0].get("channel", "Unknown") if metas else "Unknown"
        return {"chunks": count, "videos": len(videos), "channel": channel}
    except Exception:
        return {"chunks": 0, "videos": 0, "channel": "—"}
