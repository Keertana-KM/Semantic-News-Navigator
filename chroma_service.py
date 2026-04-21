import chromadb
from chromadb.config import Settings
import uuid
from typing import List, Dict, Any, Optional


class ChromaService:
    def __init__(self, collection_name: str = "topological_docs"):
        self.client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            is_persistent=True,
            persist_directory="./chroma_store"
        ))
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        titles: List[str],
        contents: List[str],
        embeddings: List[List[float]]
    ):
        ids = [str(uuid.uuid4()) for _ in titles]
        metadatas = [{"title": t} for t in titles]
        self.collection.add(
            ids=ids,
            documents=contents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        count = self.collection.count()
        if count == 0:
            return []
        k = min(top_k, count)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        output = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            similarity = round(1 - distance, 4)
            output.append({
                "id": results["ids"][0][i],
                "title": results["metadatas"][0][i].get("title", "Untitled"),
                "content": results["documents"][0][i],
                "similarity": similarity,
            })
        return output

    def get_all(self) -> Optional[Dict[str, Any]]:
        count = self.collection.count()
        if count == 0:
            return None
        results = self.collection.get(include=["documents", "metadatas", "embeddings"])
        return {
            "ids": results["ids"],
            "titles": [m.get("title", "Untitled") for m in results["metadatas"]],
            "contents": results["documents"],
            "embeddings": results["embeddings"],
        }

    def clear(self):
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
