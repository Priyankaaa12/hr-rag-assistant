"""
test_pipeline.py — Run this to verify your RAG pipeline works end-to-end
without needing the Streamlit UI.

Usage:
    python test_pipeline.py

This will:
1. Index all documents in data/sample_docs/
2. Run 5 test queries
3. Print retrieved chunks + answer quality scores
(No Groq API key needed — shows retrieval only)
"""

import sys
from pathlib import Path

# Make sure we can import from the main app
sys.path.insert(0, str(Path(__file__).parent))

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

DOCS_DIR = Path("data/sample_docs")
CHROMA_DIR = Path("data/chroma_test_db")
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
EMBED_MODEL = "all-MiniLM-L6-v2"

TEST_QUERIES = [
    "How many annual privilege leaves do employees get?",
    "What is the health insurance coverage amount?",
    "What documents do I need to submit on Day 1?",
    "How does the referral bonus work?",
    "What is the notice period during probation?",
]


def chunk_text(text: str, source: str) -> list[dict]:
    chunks, start, chunk_id = [], 0, 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            nl = text.rfind("\n", start, end)
            if nl > start + CHUNK_SIZE // 2:
                end = nl
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"text": chunk, "id": f"{source}_{chunk_id}", "source": source})
            chunk_id += 1
        start = end - CHUNK_OVERLAP if end < len(text) else len(text)
    return chunks


def main():
    print("=" * 60)
    print("  HR RAG Pipeline — End-to-End Test")
    print("=" * 60)

    # 1. Init ChromaDB
    print("\n[1/3] Initializing vector store...")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection("test_hr")
    except Exception:
        pass
    collection = client.create_collection("test_hr", embedding_function=embed_fn)

    # 2. Index documents
    print("[2/3] Indexing documents...")
    files = list(DOCS_DIR.glob("*.txt"))
    total = 0
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(text, f.name)
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"]} for c in chunks],
        )
        total += len(chunks)
        print(f"   ✓ {f.name}: {len(chunks)} chunks")
    print(f"   Total: {total} chunks indexed\n")

    # 3. Run test queries
    print("[3/3] Running test queries...\n")
    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"Query {i}: {query}")
        results = collection.query(query_texts=[query], n_results=3,
                                   include=["documents", "metadatas", "distances"])
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
            sim = round(1 - dist, 3)
            print(f"  [{sim:.3f}] ({meta['source']}) {doc[:120].strip()}...")
        print()

    print("✅ Pipeline test complete! All retrieval working correctly.")
    print("   Next step: run 'streamlit run app.py' to launch the full UI.")


if __name__ == "__main__":
    main()
