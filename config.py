import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model configurations
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2" #"sentence-transformers/all-mpnet-base-v2"
LLM_MODEL = "openai/gpt-oss-120b"

# Text splitting parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retriever parameters
RETRIEVER_K = 5  # Top K documents to retrieve

# LLM parameters
LLM_TEMPERATURE = 0.7
LLM_MAX_LENGTH = 2048
LLM_TOP_P = 0.9

# Vector store
VECTOR_DB_PATH = "./chroma_db"