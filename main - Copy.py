from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

from services.embedding_service import EmbeddingService
from services.chroma_service import ChromaService
from services.pca_service import PCAService

app = FastAPI(title="Topological API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_service = EmbeddingService()
chroma_service = ChromaService()
pca_service = PCAService()


class DocumentInput(BaseModel):
    documents: List[dict]  # [{"title": str, "content": str}]


class SearchQuery(BaseModel):
    query: str
    top_k: Optional[int] = 5


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Topological API is running"}


@app.post("/api/upload")
async def upload_documents(payload: DocumentInput):
    try:
        docs = payload.documents
        if not docs:
            raise HTTPException(status_code=400, detail="No documents provided")

        titles = [d["title"] for d in docs]
        contents = [d["content"] for d in docs]

        embeddings = embedding_service.encode(contents)
        chroma_service.add_documents(titles, contents, embeddings)

        return {
            "success": True,
            "message": f"Successfully processed {len(docs)} documents",
            "count": len(docs),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search")
async def search_documents(query: SearchQuery):
    try:
        query_embedding = embedding_service.encode([query.query])[0]
        results = chroma_service.search(query_embedding, query.top_k)
        return {"success": True, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/visualize")
async def get_visualization():
    try:
        all_docs = chroma_service.get_all()
        if not all_docs or len(all_docs["embeddings"]) < 2:
            raise HTTPException(
                status_code=400, detail="Need at least 2 documents to visualize"
            )

        coords = pca_service.reduce(all_docs["embeddings"])
        points = []
        for i, (x, y) in enumerate(coords):
            points.append(
                {
                    "x": float(x),
                    "y": float(y),
                    "title": all_docs["titles"][i],
                    "content": all_docs["contents"][i][:200] + "..."
                    if len(all_docs["contents"][i]) > 200
                    else all_docs["contents"][i],
                    "id": all_docs["ids"][i],
                }
            )

        return {"success": True, "points": points}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/documents")
async def list_documents():
    try:
        all_docs = chroma_service.get_all()
        if not all_docs:
            return {"success": True, "documents": [], "count": 0}
        docs = []
        for i in range(len(all_docs["ids"])):
            docs.append(
                {
                    "id": all_docs["ids"][i],
                    "title": all_docs["titles"][i],
                    "content": all_docs["contents"][i][:300] + "..."
                    if len(all_docs["contents"][i]) > 300
                    else all_docs["contents"][i],
                }
            )
        return {"success": True, "documents": docs, "count": len(docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/documents")
async def clear_documents():
    try:
        chroma_service.clear()
        return {"success": True, "message": "All documents cleared"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
