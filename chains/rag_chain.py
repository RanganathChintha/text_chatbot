from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class RAGChainBuilder:
    """Build complete RAG chain"""
    
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self.chain = None
    
    def format_docs(self, docs):
        """Format retrieved documents"""
        print(f"\n📚 Retrieved {len(docs)} documents:")
        for i, doc in enumerate(docs, 1):
            print(f"\n--- Document {i} ---")
            print(f"Source: {doc.metadata.get('source', 'unknown')}")
            print(f"Page: {doc.metadata.get('page', 'unknown')}")
            print(f"Content: {doc.page_content[:200]}...")
        return "\n\n".join(doc.page_content for doc in docs)
    
    def build_chain(self):
        """Assemble the complete RAG chain"""
        
        prompt_template = """Use the following context to answer the question. 
If you don't know the answer, say "I don't have enough information."

Context:
{context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Build chain with proper connection
        self.chain = (
            {
                "context": self.retriever | self.format_docs,  # Retriever → Formatter
                "question": RunnablePassthrough()              # Pass question
            }
            | prompt                                           # Format prompt
            | self.llm                                         # Send to LLM
            | StrOutputParser()                                # Parse output
        )
        
        print("✅ RAG chain created")
        return self.chain
    
    def get_chain(self):
        """Return the chain"""
        return self.chain