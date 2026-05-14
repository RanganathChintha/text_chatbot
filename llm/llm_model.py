from langchain_groq import ChatGroq
from config import GROQ_API_KEY, LLM_TEMPERATURE, LLM_TOP_P
import os

class LLMManager:
    """Manage Groq LLM"""
    
    def __init__(self):
        os.environ["GROQ_API_KEY"] = GROQ_API_KEY
        
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P
        )
        print("✅ Groq LLM initialized")
    
    def get_llm(self):
        """Return LLM object"""
        return self.llm