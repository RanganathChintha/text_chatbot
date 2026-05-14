from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from typing import List
from config import EMBEDDING_MODEL, VECTOR_DB_PATH


def _collection_name_for_model(model_name: str) -> str:
    """Create a stable Chroma collection name for the embedding model."""
    return "rag_" + "".join(
        char if char.isalnum() else "_" for char in model_name.lower()
    )

class VectorStoreManager:
    """Manage Chroma vector store"""
    
    def __init__(self, embeddings, persist_dir: str = VECTOR_DB_PATH):
        self.embeddings = embeddings
        self.persist_dir = persist_dir
        self.collection_name = _collection_name_for_model(EMBEDDING_MODEL)
        self.vector_db = None
    
    def create_vector_store(self, documents: List[Document]):
        """Create or update vector store from documents"""
        self.vector_db = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_dir
        )
        print(f"✅ Vector store created with {self.vector_db._collection.count()} embeddings")
        return self.vector_db
    
    def load_vector_store(self):
        """Load existing vector store"""
        self.vector_db = Chroma(
            persist_directory=self.persist_dir,
            collection_name=self.collection_name,
            embedding_function=self.embeddings
        )
        print("✅ Vector store loaded from disk")
        return self.vector_db
    
    def get_vector_store(self):
        """Return vector store object"""
        return self.vector_db
