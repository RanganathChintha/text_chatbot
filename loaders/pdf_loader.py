import pdfplumber
from langchain_core.documents import Document
from typing import List

class PDFPlumberDocumentLoader:
    """Load PDF documents using pdfplumber"""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
    
    def load(self) -> List[Document]:
        """Extract text from PDF and return as LangChain documents"""
        documents = []
        
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        doc = Document(
                            page_content=text,
                            metadata={
                                "source": self.pdf_path,
                                "page": page_num + 1
                            }
                        )
                        documents.append(doc)
            
            print(f"✅ Loaded {len(documents)} pages from {self.pdf_path}")
            return documents
        
        except Exception as e:
            print(f"❌ Error loading PDF: {str(e)}")
            return []