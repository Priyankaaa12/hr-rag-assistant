"""
HR Intelligence Assistant — RAG-Powered Q&A System
Built with: Streamlit + ChromaDB + Sentence Transformers + Groq LLM
Author: Priyanka Shettigar | Portfolio RAG Project
"""

import os
import glob
import time
import json
import hashlib
from pathlib import Path
from datetime import datetime

import streamlit as st
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from groq import Groq

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Intelligence Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
DOCS_DIR = Path("data/sample_docs")
CHROMA_DIR = Path("data/chroma_db")
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 150        # overlap between chunks
TOP_K = 6                # number of chunks to retrieve
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"  # Groq hosted model — fast & free tier


# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main container */
.main { background: #f8fafc; }

/* Chat messages */
.user-msg {
    background: #1e40af; color: white;
    padding: 12px 16px; border-radius: 18px 18px 4px 18px;
    margin: 8px 0 8px 15%; font-size: 14px; line-height: 1.6;
}
.bot-msg {
    background: white; color: #1e293b;
    padding: 12px 16px; border-radius: 18px 18px 18px 4px;
    margin: 8px 15% 8px 0; font-size: 14px; line-height: 1.6;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.source-chip {
    display: inline-block;
    background: #eff6ff; color: #1d4ed8;
    border: 1px solid #bfdbfe;
    padding: 2px 10px; border-radius: 99px; font-size: 11px;
    margin: 4px 3px 0 0;
}
.metric-card {
    background: white; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 16px;
    text-align: center;
}
.metric-val { font-size: 28px; font-weight: 700; color: #1e40af; }
.metric-lbl { font-size: 12px; color: #64748b; margin-top: 4px; }
.confidence-bar {
    height: 6px; border-radius: 3px;
    background: linear-gradient(90deg, #1e40af, #7c3aed);
    margin-top: 8px;
}
.eval-row { 
    display: flex; justify-content: space-between; 
    padding: 6px 0; border-bottom: 1px solid #f1f5f9;
    font-size: 13px;
}
.eval-score { font-weight: 600; color: #1e40af; }
.header-band {
    background: linear-gradient(135deg, #1e40af 0%, #7c3aed 100%);
    color: white; padding: 20px 24px; border-radius: 16px;
    margin-bottom: 24px;
}
.stTextInput > div > div > input { border-radius: 12px !important; }
.stButton > button {
    border-radius: 12px !important;
    background: #1e40af !important;
    color: white !important; border: none !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Utilities ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, source: str) -> list[dict]:
    """Split text into overlapping chunks with metadata."""
    chunks = []
    start = 0
    chunk_id = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        # Try to break at a newline
        if end < len(text):
            nl = text.rfind("\n", start, end)
            if nl > start + CHUNK_SIZE // 2:
                end = nl
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunk_hash = hashlib.md5(chunk_text.encode()).hexdigest()[:8]
            chunks.append({
                "text": chunk_text,
                "id": f"{source}_{chunk_id}_{chunk_hash}",
                "source": source,
                "chunk_index": chunk_id,
            })
            chunk_id += 1
        start = end - CHUNK_OVERLAP if end < len(text) else len(text)
    return chunks


@st.cache_resource(show_spinner=False)
def load_chroma_collection():
    """Initialize ChromaDB with sentence-transformer embeddings."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name="hr_knowledge_base",
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return collection, embed_fn


def index_documents(collection, force_reindex=False) -> int:
    """Load all .txt / .pdf files from DOCS_DIR and index them."""
    files = list(DOCS_DIR.glob("*.txt")) + list(DOCS_DIR.glob("*.pdf"))
    if not files:
        return 0

    already_indexed = set(
        m.get("source", "") for m in (collection.get(include=["metadatas"])["metadatas"] or [])
    )

    total_chunks = 0
    for fpath in files:
        fname = fpath.name
        if not force_reindex and fname in already_indexed:
            continue
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        chunks = chunk_text(text, fname)
        if not chunks:
            continue
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
        )
        total_chunks += len(chunks)

    return total_chunks


def retrieve(collection, query: str, top_k: int = TOP_K) -> list[dict]:
    """Retrieve top-k most relevant chunks for a query."""
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similarity = round(1 - dist, 3)  # cosine similarity
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "similarity": similarity,
        })
    return chunks


def build_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[Source: {c['source']} | Relevance: {c['similarity']}]\n{c['text']}"
        for c in chunks
    )
    return f"""You are a helpful, precise HR assistant for TechCorp India. 
Answer ONLY based on the provided context. If the context doesn't contain enough information, say so clearly — do not hallucinate.
Be concise, friendly, and use bullet points where helpful.

CONTEXT:
{context}

EMPLOYEE QUESTION: {query}

ANSWER:"""


def query_llm(groq_client: Groq, prompt: str) -> str:
    """Send prompt to Groq LLM and return response."""
    response = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=600,
    )
    return response.choices[0].message.content.strip()


def evaluate_response(answer: str, chunks: list[dict]) -> dict:
    """Simple heuristic evaluation of the answer quality."""
    avg_sim = sum(c["similarity"] for c in chunks) / len(chunks) if chunks else 0
    length_score = min(len(answer.split()) / 80, 1.0)
    source_count = len(set(c["source"] for c in chunks))
    coverage = min(source_count / 2, 1.0)
    overall = round((avg_sim * 0.5 + length_score * 0.25 + coverage * 0.25) * 100, 1)
    return {
        "retrieval_relevance": round(avg_sim * 100, 1),
        "answer_completeness": round(length_score * 100, 1),
        "source_coverage": round(coverage * 100, 1),
        "overall_confidence": overall,
    }


# ── Session state init ────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "avg_confidence" not in st.session_state:
    st.session_state.avg_confidence = 0.0
if "indexed" not in st.session_state:
    st.session_state.indexed = False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Free key at console.groq.com",
    )

    st.markdown("---")
    st.markdown("### 📂 Knowledge Base")

    collection, _ = load_chroma_collection()

    if st.button("🔄 Index / Re-index Documents"):
        with st.spinner("Indexing HR documents..."):
            new_chunks = index_documents(collection, force_reindex=True)
        st.success(f"✅ Indexed {new_chunks} chunks from {len(list(DOCS_DIR.glob('*.txt')))} documents!")
        st.session_state.indexed = True

    # Auto-index on first load
    if not st.session_state.indexed:
        n = index_documents(collection)
        st.session_state.indexed = True

    doc_count = len(list(DOCS_DIR.glob("*.txt")) + list(DOCS_DIR.glob("*.pdf")))
    try:
        chunk_count = collection.count()
    except Exception:
        chunk_count = 0

    col1, col2 = st.columns(2)
    col1.metric("📄 Documents", doc_count)
    col2.metric("🧩 Chunks", chunk_count)

    st.markdown("---")
    st.markdown("### 📁 Upload Your HR Docs")
    uploaded = st.file_uploader(
        "Add more HR policies (.txt)",
        type=["txt"],
        accept_multiple_files=True,
    )
    if uploaded:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        for uf in uploaded:
            save_path = DOCS_DIR / uf.name
            save_path.write_bytes(uf.read())
        with st.spinner("Indexing new documents..."):
            index_documents(collection, force_reindex=False)
        st.success(f"✅ Added {len(uploaded)} document(s) to knowledge base!")
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Session Stats")
    st.metric("Queries Asked", st.session_state.total_queries)
    if st.session_state.avg_confidence > 0:
        st.metric("Avg Confidence", f"{st.session_state.avg_confidence:.1f}%")

    st.markdown("---")
    st.markdown("**🛠 Stack**")
    st.markdown("""
- `ChromaDB` — Vector Store  
- `Sentence Transformers` — Embeddings  
- `Groq (LLaMA 3)` — LLM  
- `Streamlit` — UI  
""")


# ── Main UI ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-band">
  <h2 style="margin:0;font-size:24px">🧠 HR Intelligence Assistant</h2>
  <p style="margin:4px 0 0;opacity:0.85;font-size:14px">
    Ask anything about leave policies, benefits, onboarding, payroll, and more.
    Powered by RAG — every answer is grounded in your HR documents.
  </p>
</div>
""", unsafe_allow_html=True)

# Example questions
st.markdown("**💡 Try asking:**")
example_cols = st.columns(3)
examples = [
    "How many annual leaves do I get?",
    "What is the travel reimbursement for a senior engineer?",
    "What documents do I need on Day 1?",
    "Can I carry forward unused sick leave?",
    "What is the probation period and notice period?",
    "How does the referral bonus work?",
]
for i, ex in enumerate(examples):
    if example_cols[i % 3].button(ex, key=f"ex_{i}", use_container_width=True):
        st.session_state["prefill"] = ex

st.markdown("---")

# Chat history display
for turn in st.session_state.chat_history:
    st.markdown(f'<div class="user-msg">👤 {turn["question"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="bot-msg">🤖 {turn["answer"]}</div>', unsafe_allow_html=True)
    if turn.get("sources"):
        src_html = " ".join(f'<span class="source-chip">📄 {s}</span>' for s in set(turn["sources"]))
        st.markdown(f"<div style='margin: -4px 0 12px;'>{src_html}</div>", unsafe_allow_html=True)
    if turn.get("eval"):
        ev = turn["eval"]
        with st.expander("📈 Answer Quality Metrics", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Retrieval Relevance", f"{ev['retrieval_relevance']}%")
            c2.metric("Completeness", f"{ev['answer_completeness']}%")
            c3.metric("Source Coverage", f"{ev['source_coverage']}%")
            c4.metric("Overall Confidence", f"{ev['overall_confidence']}%")

# Input area
prefill = st.session_state.pop("prefill", "")
user_input = st.text_input(
    "Ask your HR question...",
    value=prefill,
    placeholder="e.g. How many days of paternity leave am I entitled to?",
    key="user_input_box",
)

ask_col, clear_col = st.columns([5, 1])
ask_clicked = ask_col.button("🔍 Ask", use_container_width=True)
if clear_col.button("🗑️", help="Clear chat"):
    st.session_state.chat_history = []
    st.session_state.total_queries = 0
    st.session_state.avg_confidence = 0.0
    st.rerun()

# ── Query processing ──────────────────────────────────────────────────────────
if ask_clicked and user_input.strip():
    if not groq_key:
        st.error("⚠️ Please enter your Groq API key in the sidebar to get LLM-powered answers.")
        st.stop()

    with st.spinner("🔍 Retrieving relevant HR policies..."):
        t0 = time.time()
        chunks = retrieve(collection, user_input)

    if not chunks:
        st.warning("No relevant documents found. Try uploading more HR policy files.")
        st.stop()

    with st.spinner("🤖 Generating answer with LLaMA 3..."):
        try:
            groq_client = Groq(api_key=groq_key)
            prompt = build_prompt(user_input, chunks)
            answer = query_llm(groq_client, prompt)
            latency = round(time.time() - t0, 2)
        except Exception as e:
            st.error(f"LLM error: {e}")
            st.stop()

    eval_scores = evaluate_response(answer, chunks)
    sources = [c["source"] for c in chunks]

    # Update session stats
    st.session_state.total_queries += 1
    prev_avg = st.session_state.avg_confidence
    n = st.session_state.total_queries
    st.session_state.avg_confidence = ((prev_avg * (n - 1)) + eval_scores["overall_confidence"]) / n

    # Save to history
    st.session_state.chat_history.append({
        "question": user_input,
        "answer": answer,
        "sources": sources,
        "eval": eval_scores,
        "latency": latency,
    })

    # Show retrieved chunks in expander (transparency)
    with st.expander(f"🔎 Retrieved Context ({len(chunks)} chunks | {latency}s)", expanded=False):
        for i, chunk in enumerate(chunks):
            st.markdown(f"**Chunk {i+1}** | Source: `{chunk['source']}` | Similarity: `{chunk['similarity']}`")
            st.text(chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"])
            st.divider()

    st.rerun()

# ── RAG Architecture diagram (bottom) ────────────────────────────────────────
if not st.session_state.chat_history:
    st.markdown("---")
    st.markdown("### 🏗️ How this RAG Pipeline Works")
    st.image("https://mermaid.ink/img/pako:eNptkE1qwzAQha8itEohvoBXhUB30UW7KFqMrYkj0J-RZCeE4LvXjus0oQt9M-_Nm0HOqJ0hLHEfXNAj1MYHlRcVzxUL47S5k1Ul-orvq_Q_KIFXZCLxTPCJc0Xr4JiRkR6n_c_Fpe5-7R_cW1mZWw3RUK7H-IJpQ-3i6RXfF_OPKXjuU_lnT-BRSV5-fCJ7r5_CL_sGSdZkOhQ_7Q_GBKV_nnnFRsK3q6djhegfUkiixkqhOV9ICK88fqMeXJRQ?type=png",
               caption="RAG Pipeline: Document Ingestion → Chunking → Embedding → ChromaDB → Retrieval → LLM Generation → Answer with Sources",
               use_container_width=True)
    st.info("👆 Enter your Groq API key in the sidebar, then start asking HR questions above!")
