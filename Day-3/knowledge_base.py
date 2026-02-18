import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict
import uuid
import sys

sys.path.append('.')

from chunking_utility import TextChunker


class KnowledgeBase:
    """
    Vector database knowledge base using ChromaDB + SentenceTransformers.
    """

    def __init__(self, collection_name: str = "gdg_knowledge"):
        print("🚀 Initializing Knowledge Base...")

        # 1️⃣ Initialize in-memory ChromaDB client
        self.client = chromadb.Client()

        # 2️⃣ Initialize embedding function
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        print("   Loading embedding model: all-MiniLM-L6-v2")
        print("   (384-dimensional embeddings)")

        # 3️⃣ Create or get collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"description": "GDG Workshop Knowledge Base"}
        )

        # 4️⃣ Initialize TextChunker
        self.chunker = TextChunker(chunk_size=500, overlap=50)

        current_count = self.collection.count()

        print(f"✅ Knowledge Base '{collection_name}' ready!")
        print(f"   Current stored chunks: {current_count}\n")

    # ------------------------------------------------------------------
    # Add Document Pipeline
    # ------------------------------------------------------------------

    def add_document(self, text: str, metadata: Dict = None) -> List[str]:

        if metadata is None:
            metadata = {}

        print("📄 Processing document...")

        # 1️⃣ Chunk document
        chunks = self.chunker.chunk_text(text, method="sentences")
        print(f"   ✂️  Created {len(chunks)} chunks")

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            chunk_id = str(uuid.uuid4())

            ids.append(chunk_id)
            documents.append(chunk["text"])

            chunk_metadata = {
                **metadata,
                "chunk_id": chunk["chunk_id"],
                "word_count": chunk["word_count"],
                "method": chunk.get("method", "unknown")
            }

            metadatas.append(chunk_metadata)

        # 2️⃣ Add to ChromaDB (embeddings auto-generated)
        print("   🧮 Generating embeddings...")
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

        print(f"✅ Added {len(ids)} chunks")
        print(f"   Total chunks in KB: {self.collection.count()}\n")

        return ids

    # ------------------------------------------------------------------
    # Semantic Query
    # ------------------------------------------------------------------

    def query(self, query_text: str, top_k: int = 3) -> List[Dict]:

        print(f"🔍 Searching for: '{query_text}'")
        print(f"   Retrieving top {top_k} results...")

        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k
        )

        formatted_results = []

        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            similarity = 1 - distance  # Convert distance to similarity

            formatted_results.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": distance,
                "similarity": similarity
            })

        print(f"✅ Found {len(formatted_results)} relevant chunks\n")

        return formatted_results

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict:
        return {
            "collection_name": self.collection.name,
            "total_chunks": self.collection.count(),
            "embedding_dimension": 384,
            "embedding_model": "all-MiniLM-L6-v2"
        }

    # ------------------------------------------------------------------
    # Clear Knowledge Base
    # ------------------------------------------------------------------

    def clear(self):
        print("⚠️  Clearing knowledge base...")

        collection_name = self.collection.name

        self.client.delete_collection(collection_name)

        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=self.embedding_function
        )

        print("✅ Knowledge base cleared\n")
