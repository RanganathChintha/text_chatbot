from loaders.pdf_loader import PDFPlumberDocumentLoader
from processors.text_splitter import TextProcessor
from embeddings.embeddings_manager import EmbeddingsManager
from vectorstore.vector_db import VectorStoreManager
from vectorstore.retriever import RetrieverManager
from llm.llm_model import LLMManager
from chains.rag_chain import RAGChainBuilder
import os
import traceback

class RAGPipeline:
    """Complete RAG pipeline orchestrator"""
    
    def __init__(self, pdf_path: str):
        print("🚀 Initializing RAG Pipeline...\n")
        
        # Step 1: Load PDF
        print("📄 Step 1: Loading PDF...")
        loader = PDFPlumberDocumentLoader(pdf_path)
        self.documents = loader.load()
        
        # Step 2: Split text
        print("\n✂️  Step 2: Splitting text...")
        processor = TextProcessor()
        self.split_documents = processor.split_documents(self.documents)
        
        # Step 3: Initialize embeddings
        print("\n🧠 Step 3: Initializing embeddings...")
        embeddings_manager = EmbeddingsManager()
        embeddings = embeddings_manager.get_embeddings()
        
        # Step 4: Create vector store
        print("\n💾 Step 4: Creating vector store...")
        vector_manager = VectorStoreManager(embeddings)
        vector_manager.create_vector_store(self.split_documents)
        
        # Step 5: Create retriever
        print("\n🔍 Step 5: Creating retriever...")
        retriever_manager = RetrieverManager(embeddings)
        self.retriever = retriever_manager.create_retriever(self.split_documents)
        
        # Step 6: Initialize LLM
        print("\n🤖 Step 6: Initializing LLM...")
        llm_manager = LLMManager()
        self.llm = llm_manager.get_llm()
        
        # Step 7: Build chain
        print("\n⛓️  Step 7: Building RAG chain...")
        chain_builder = RAGChainBuilder(self.retriever, self.llm)
        self.chain = chain_builder.build_chain()
        
        print("\n" + "="*50)
        print("✅ RAG Pipeline Ready!")
        print("="*50 + "\n")
    
    def query(self, question: str) -> str:
        """Execute a query through the RAG pipeline"""
        print(f"\n❓ Question: {question}")
        print("-" * 50)
        
        try:
            answer = self.chain.invoke(question)
            print(f"\n✅ Answer: {answer}")
            return answer
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            traceback.print_exc()
            return None

# ==================== EXECUTION ====================
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = RAGPipeline("pdfs/rag.pdf")
    
    while True:
        query = input("\nEnter your question (or 'exit' to quit): ")
        if query.lower() == "exit":
            print("👋 Goodbye!")
            break
        else:
            pipeline.query(query)
            print("\n")