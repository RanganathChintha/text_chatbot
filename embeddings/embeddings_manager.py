from langchain_huggingface import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL, HUGGINGFACE_API_KEY
import os
import torch

class EmbeddingsManager:
    """Manage HuggingFace embeddings"""
    
    def __init__(self):
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACE_API_KEY
        
        # Detect if CUDA is available, otherwise use CPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True}
        )
        print("✅ Embeddings model initialized")
    
    def get_embeddings(self):
        """Return embeddings object"""
        return self.embeddings