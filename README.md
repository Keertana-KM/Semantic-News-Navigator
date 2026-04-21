# 🌐 Topological — Semantic News Navigator

A production-ready semantic search engine that lets you upload documents and search them by **meaning**, not keywords. Powered by `sentence-transformers`, `ChromaDB`, and a stunning React + Tailwind UI.

---

## ✨ Features

- **Semantic Search** — Understands intent and meaning via cosine similarity on 384-dimensional embeddings
- **Document Upload** — Drag & drop `.txt`/`.md` files, paste text, or load built-in sample documents
- **Interactive Cluster Map** — 2D PCA visualization with Plotly (hover, zoom, pan)
- **Dark Glassmorphism UI** — Framer Motion animations, premium typography, responsive layout
- **ChromaDB** — Persistent vector storage across sessions

---

## 🏗 Project Structure

```
topological/
├── backend/
│   ├── main.py                   # FastAPI app + all routes
│   ├── requirements.txt
│   └── services/
│       ├── embedding_service.py  # sentence-transformers encoder
│       ├── chroma_service.py     # ChromaDB CRUD
│       └── pca_service.py        # sklearn PCA reduction
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       ├── index.css
│       ├── components/
│       │   └── Layout.jsx        # Sidebar + nav
│       ├── pages/
│       │   ├── UploadPage.jsx    # Upload + paste
│       │   ├── SearchPage.jsx    # Semantic query
│       │   └── VisualizePage.jsx # Plotly cluster map
│       └── utils/
│           └── api.js            # Axios API client
└── sample_docs/                  # 8 ready-to-use test documents
```

---

## 🚀 Quick Start

### Prerequisites

- **Python** 3.9+ 
- **Node.js** 18+
- **npm** 9+

---

### 1. Backend Setup

```bash
cd backend

# Create and activate virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Start the API server
uvicorn main:app --reload
```

The backend will be available at `http://localhost:8000`

> **Note:** On first run, `sentence-transformers` will download the `all-MiniLM-L6-v2` model (~90MB). This only happens once.

---

### 2. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start the dev server
npm run dev
```

The frontend will be available at `http://localhost:5173`

---

## 📖 Usage Guide

### Step 1 — Upload Documents
1. Navigate to **Upload** in the sidebar
2. Either:
   - Drag & drop `.txt` or `.md` files
   - Click **Paste Text** to manually add content
   - Click **Load Sample Docs** to add 5 pre-built test documents
3. Click **Upload N Documents** — the backend generates embeddings and stores them in ChromaDB

### Step 2 — Search Semantically
1. Navigate to **Search**
2. Type a natural language query (e.g., *"brain computer interfaces"*)
3. Results are ranked by **cosine similarity** — not keyword overlap
4. Click a result card to expand the full content

### Step 3 — Visualize Clusters
1. Navigate to **Visualize**
2. All uploaded documents are projected into 2D space using PCA
3. Documents with similar meanings appear **close together**
4. Hover over points to see document titles and content previews

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/api/upload` | Upload documents + generate embeddings |
| `POST` | `/api/search` | Semantic search query |
| `GET` | `/api/visualize` | PCA-reduced coordinates for all docs |
| `GET` | `/api/documents` | List all stored documents |
| `DELETE` | `/api/documents` | Clear all documents from ChromaDB |

### Upload payload example:
```json
POST /api/upload
{
  "documents": [
    { "title": "My Article", "content": "Full text content here..." }
  ]
}
```

### Search payload example:
```json
POST /api/search
{
  "query": "climate change renewable energy",
  "top_k": 5
}
```

---

## 🧪 Sample Documents

The `sample_docs/` folder contains 8 test documents covering diverse topics:

| File | Topic |
|------|-------|
| `quantum_computing.txt` | Quantum coherence at room temperature |
| `climate_change.txt` | IPCC 2024 report |
| `neural_interfaces.txt` | Brain-computer interfaces |
| `stock_market.txt` | Q4 2024 financial analysis |
| `mediterranean_diet.txt` | 10-year nutrition study |
| `nasa_artemis.txt` | Moon mission program |
| `ai_coding.txt` | LLMs in software development |
| `electric_vehicles.txt` | EV market tipping point |

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, FastAPI, Uvicorn |
| AI / Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB |
| Dimensionality Reduction | scikit-learn PCA |
| Frontend | React 18, Vite |
| Styling | Tailwind CSS |
| Animations | Framer Motion |
| Charts | Plotly.js |
| HTTP | Axios |

---

## ⚙️ Configuration

**Change embedding model** (backend/services/embedding_service.py):
```python
# Faster, smaller:
model_name = "all-MiniLM-L6-v2"   # default, 384 dims, ~90MB

# More accurate, larger:
model_name = "all-mpnet-base-v2"   # 768 dims, ~420MB
```

**Change number of search results** — use the dropdown in the Search UI (Top 3 / 5 / 7 / 10)

---

## 🐛 Troubleshooting

**Backend won't start:**
- Ensure Python 3.9+ is active: `python --version`
- On Apple Silicon, you may need: `pip install torch --index-url https://download.pytorch.org/whl/cpu`

**"API not connected" in UI:**
- Make sure backend is running on port 8000
- Check CORS settings in `main.py` if using a different frontend port

**Visualization shows error:**
- You need at least **2 documents** in the database before PCA can run
- Upload documents first, then visit Visualize

**ChromaDB data persists between sessions** — stored in `backend/chroma_store/`. Delete this folder to start fresh, or use the "Clear DB" button in the Upload page.

---

## 📄 License

MIT — feel free to use, modify, and distribute.
