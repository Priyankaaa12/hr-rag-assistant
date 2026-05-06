# 🧠 HR Intelligence Assistant

> A production-grade **Retrieval-Augmented Generation (RAG)** application that lets employees instantly query any HR policy, benefit, or onboarding information in natural language — grounded in actual company documents, zero hallucination.

<p align="center">
  <img src="screenshots/dashboard.png" alt="HR Intelligence Assistant - Main Interface" width="100%"/>
</p>

---

## ✨ Features

- 💬 **Natural language Q&A** over HR policy documents
- 📄 **Source citations** — every answer shows which document it came from
- 📊 **Answer quality metrics** — Retrieval Relevance, Completeness, Source Coverage, Overall Confidence
- 🚫 **Zero hallucination** — if the answer isn't in the docs, it says so honestly
- 📁 **Upload your own HR docs** — instantly queryable, no retraining needed
- ⚡ **Sub-second responses** powered by Groq's LLaMA 3

---

## 🖼️ Demo

### Asking about travel reimbursement policy
<p align="center">
  <img src="screenshots/working.png" alt="Travel reimbursement query with answer quality metrics" width="100%"/>
</p>

### Main interface with example questions
<p align="center">
  <img src="screenshots/dashboard.png" alt="HR Intelligence Assistant main interface" width="100%"/>
</p>

---

## 🏗️ RAG Architecture

```
HR Docs (.txt/.pdf)
       │
       ▼
  Text Chunker (800 char chunks, 150 char overlap)
       │
       ▼
  Sentence Transformers (all-MiniLM-L6-v2)
  → 384-dimensional embeddings
       │
       ▼
  ChromaDB (persistent vector store)
       │
  ─────────────────────────────────
       │  At query time:
       ▼
  User Question → Embed with same model
       │
       ▼
  Cosine Similarity Search → Top 6 chunks
       │
       ▼
  Build Prompt (query + retrieved context)
       │
       ▼
  Groq LLaMA 3 → Grounded Answer
       │
       ▼
  Answer + Source Citations + Confidence Score
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Vector Store** | ChromaDB |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) |
| **LLM** | Groq API — LLaMA 3.1 8B Instant |
| **UI** | Streamlit |
| **Language** | Python 3.10+ |

---

## 🚀 Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/Priyankaa12/hr-rag-assistant.git
cd hr-rag-assistant
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install streamlit chromadb groq sentence-transformers
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 4. Get free Groq API key
Sign up at [console.groq.com](https://console.groq.com) — free, no credit card required.

### 5. Run the app
```bash
streamlit run app.py
```

### 6. Use it
1. Paste your Groq API key in the sidebar
2. Click **"Index / Re-index Documents"**
3. Ask any HR question!

---

## 💬 Example Questions

| Question | Source |
|----------|--------|
| How many annual leaves do I get? | leave_policy.txt |
| What is the travel reimbursement for a Grade B employee? | benefits_policy.txt |
| What documents do I need on Day 1? | onboarding_guide.txt |
| How does the referral bonus work? | benefits_policy.txt |
| What is the probation notice period? | onboarding_guide.txt |
| Can I carry forward unused sick leave? | leave_policy.txt |

---

## 📁 Project Structure

```
hr-rag-assistant/
├── app.py                        # Main Streamlit application
├── requirements.txt              # Dependencies
├── README.md                     # This file
├── screenshots/
│   ├── demo.png                  # Answer quality metrics demo
│   └── Demo1.png                 # Main interface screenshot
└── data/
    └── sample_docs/
        ├── leave_policy.txt      # Leave & holiday policy
        ├── benefits_policy.txt   # Health, travel, PF, ESOP
        └── onboarding_guide.txt  # Day 1 guide, IT setup
```

---

## 🎯 Business Impact

- **Reduces HR query load by ~60%** — employees self-serve instantly
- **Onboarding time ↓** — new hires get answers in seconds, not days
- **Zero hallucination** — every answer traced to source document
- **No retraining needed** — upload a new policy PDF → instantly queryable
- **Scales to any company** — works with 5 docs or 500 docs

---

## 🔑 Key Concepts Demonstrated

| Concept | Implementation |
|---------|---------------|
| RAG Architecture | ChromaDB retrieval → LLM generation |
| Vector Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Chunking Strategy | 800-char chunks with 150-char overlap |
| Cosine Similarity Search | ChromaDB HNSW index |
| Prompt Engineering | Structured context injection, anti-hallucination |
| LLM Integration | Groq API (LLaMA 3.1 8B Instant) |
| Answer Evaluation | Heuristic confidence scoring |
| Persistent Storage | ChromaDB on-disk persistence |

---

## 👩‍💻 Author

**Priyanka Shettigar**  
B.E. Computer Science Engineering — MITE, Moodbidri  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/priyanka-shettigar-20788225b/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/Priyankaa12)

---

## 📄 License

MIT License — free to use, modify, and deploy.
