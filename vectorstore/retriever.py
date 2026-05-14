from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List
from config import RETRIEVER_K

class RetrieverManager:
    """Manage FAISS retriever"""
    
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.retriever = None
    
    def create_retriever(self, documents: List[Document]):
        """Create FAISS retriever from documents"""
        faiss_db = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        self.retriever = faiss_db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": RETRIEVER_K}
        )
        print("✅ FAISS retriever created")
        return self.retriever
    
    def get_retriever(self):
        """Return retriever object"""
        return self.retriever