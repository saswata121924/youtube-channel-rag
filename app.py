"""
app.py  –  YouTube Channel RAG  •  Streamlit frontend
"""

import os
import sys
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from src.ingest import ingest_channel
from src.rag_engine import query, get_stats

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YT-RAG | Channel Knowledge Base",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');

:root {
    --bg:        #f8fafc;
    --surface:   #f1f5f9;
    --border:    #e2e8f0;
    --accent:    #e63946;
    --accent2:   #ef476f;
    --green:     #059669;
    --yellow:    #d97706;
    --text:      #0f172a;
    --muted:     #64748b;
    --card:      #ffffff;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2rem 4rem; max-width: 1200px; }

/* sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* header strip */
.yt-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1.2rem 0 2rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.yt-logo {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -1px;
}
.yt-logo span { color: var(--text); }
.yt-tagline {
    font-size: 0.78rem;
    color: var(--muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.15rem;
}

/* stat cards */
.stat-row { display: flex; gap: 1rem; margin-bottom: 2rem; }
.stat-card {
    flex: 1;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
}
.stat-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent);
}
.stat-label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.2rem; }

/* query box */
.stTextInput input, .stTextArea textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(230,57,70,0.2) !important;
}

/* buttons */
.stButton button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.04em !important;
    padding: 0.5rem 1.2rem !important;
    transition: opacity 0.15s !important;
}
.stButton button:hover { opacity: 0.85 !important; }

/* answer card */
.answer-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--green);
    border-radius: 8px;
    padding: 1.4rem 1.6rem;
    margin: 1.2rem 0;
    line-height: 1.7;
}

/* source chips */
.source-row { display: flex; flex-wrap: wrap; gap: 0.6rem; margin-top: 1rem; }
.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.75rem;
    color: var(--text);
    text-decoration: none;
    transition: border-color 0.15s;
}
.source-chip:hover { border-color: var(--accent); color: var(--accent); }
.source-chip .rel { color: var(--green); font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; }

/* example pills */
.example-pills { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.6rem 0 1.2rem; }
.epill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0.35rem 0.8rem;
    font-size: 0.75rem;
    color: var(--muted);
    cursor: pointer;
    font-family: 'JetBrains Mono', monospace;
}

/* progress / status */
.status-line {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--yellow);
    padding: 0.4rem 0;
}

/* expander */
details summary {
    color: var(--muted) !important;
    font-size: 0.8rem !important;
}

/* selectbox / number input */
.stSelectbox select, .stNumberInput input {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 6px !important;
}

.stSlider .st-bx { background: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

# ── session state defaults ────────────────────────────────────────────────────
for key, default in {
    "api_key":       "",
    "persist_dir":   "./chroma_db",
    "last_answer":   None,
    "query_input":   "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── sidebar: config ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input(
        "Google API Key",
        type="password",
        value=st.session_state.api_key,
        placeholder="AIzaSy...",
        help="Used for embeddings (gemini-embedding-001) and Gemini (gemini-2.5-flash)."
    )
    if api_key:
        st.session_state.api_key = api_key

    persist_dir = st.text_input("ChromaDB path", value=st.session_state.persist_dir,
                                 help="Where vector data is stored on disk.")
    st.session_state.persist_dir = persist_dir

    st.markdown("---")
    st.markdown("### 📥 Ingest Channel")
    channel_url = st.text_input(
        "YouTube Channel URL",
        placeholder="https://www.youtube.com/@AndrejKarpathy",
    )
    max_videos = st.slider("Max videos to index", 5, 200, 50, step=5)

    ingest_btn = st.button("🚀 Start Ingestion", use_container_width=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.7rem; color:#6b6b8a; line-height:1.6">'
        '📦 <b>Stack</b><br>'
        '• Transcripts: youtube-transcript-api<br>'
        '• Embeddings: gemini-embedding-001<br>'
        '• Vector DB: ChromaDB<br>'
        '• LLM: gemini-2.5-flash<br>'
        '• UI: Streamlit'
        '</div>',
        unsafe_allow_html=True,
    )

# ── header ────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="yt-header">'
    '  <div>'
    '    <div class="yt-logo">Youtube<span>_</span>RAG</div>'
    '    <div class="yt-tagline">YouTube Channel Knowledge Base</div>'
    '  </div>'
    '</div>',
    unsafe_allow_html=True,
)

# ── stats row ─────────────────────────────────────────────────────────────────
if st.session_state.api_key:
    stats = get_stats(st.session_state.api_key, st.session_state.persist_dir)
else:
    stats = {"chunks": 0, "videos": 0, "channel": "—"}

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="stat-card"><div class="stat-val">{stats["chunks"]:,}</div><div class="stat-label">Total Chunks</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="stat-val">{stats["videos"]}</div><div class="stat-label">Videos Indexed</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-card"><div class="stat-val" style="font-size:1rem;padding-top:0.4rem">@{stats["channel"]}</div><div class="stat-label">Active Channel</div></div>', unsafe_allow_html=True)

# ── ingestion handler ─────────────────────────────────────────────────────────
if ingest_btn:
    if not st.session_state.api_key:
        st.error("⚠️ Please enter your Google API key in the sidebar.")
    elif not channel_url:
        st.error("⚠️ Please enter a YouTube channel URL.")
    else:
        st.markdown("---")
        progress_bar = st.progress(0)
        status_text  = st.empty()

        def on_progress(current, total, message):
            pct = int((current / total * 100)) if total else 0
            progress_bar.progress(pct)
            status_text.markdown(f'<div class="status-line">▶ {message}</div>', unsafe_allow_html=True)

        with st.spinner(""):
            result = ingest_channel(
                channel_url      = channel_url,
                google_api_key   = st.session_state.api_key,
                max_videos       = max_videos,
                persist_dir      = st.session_state.persist_dir,
                progress_callback = on_progress,
            )

        progress_bar.progress(100)
        status_text.empty()

        st.success(
            f"✅ Ingestion complete — "
            f"**{result['indexed']}** indexed · "
            f"**{result['skipped']}** skipped · "
            f"**{result['failed']}** failed · "
            f"**{result['chunks']}** total chunks"
        )
        st.rerun()

# ── query section ─────────────────────────────────────────────────────────────
st.markdown("### 🔍 Ask Anything")

EXAMPLES = [
    "What does the creator say about attention mechanisms?",
    "Summarize all videos about LangChain",
    "Find every time RAG was mentioned",
    "What are the best tips shared about fine-tuning?",
    "Explain the creator's view on AI agents",
]

st.markdown(
    '<div class="example-pills">' +
    "".join(f'<span class="epill">{e}</span>' for e in EXAMPLES) +
    '</div>',
    unsafe_allow_html=True,
)

query_text = st.text_area(
    label="Your question",
    placeholder="e.g. What does this creator say about transformer architecture?",
    height=90,
    label_visibility="collapsed",
)

ask_col, _ = st.columns([1, 4])
with ask_col:
    ask_btn = st.button("Ask →", use_container_width=True)

if ask_btn:
    if not st.session_state.api_key:
        st.error("⚠️ Add your Google API key in the sidebar.")
    elif not query_text.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Searching transcripts & generating answer…"):
            result = query(
                question       = query_text,
                google_api_key = st.session_state.api_key,
                persist_dir    = st.session_state.persist_dir,
            )
        st.session_state.last_answer = result

# ── render last answer ────────────────────────────────────────────────────────
if st.session_state.last_answer:
    r = st.session_state.last_answer

    st.markdown('<div class="answer-card">', unsafe_allow_html=True)
    st.markdown(r["answer"])
    st.markdown('</div>', unsafe_allow_html=True)

    if r["sources"]:
        chips_html = '<div class="source-row">'
        for s in r["sources"]:
            chips_html += (
                f'<a class="source-chip" href="{s["url"]}" target="_blank">'
                f'▶ {s["title"][:45]}{"…" if len(s["title"])>45 else ""}'
                f'<span class="rel">{s["relevance"]}%</span>'
                f'</a>'
            )
        chips_html += '</div>'
        st.markdown(chips_html, unsafe_allow_html=True)

    with st.expander("📄 View raw retrieved chunks"):
        for i, chunk in enumerate(r["chunks"]):
            st.markdown(
                f"**Chunk {i+1}** — _{chunk['meta']['video_title']}_\n\n"
                f"```\n{chunk['text'][:600]}{'…' if len(chunk['text'])>600 else ''}\n```"
            )
