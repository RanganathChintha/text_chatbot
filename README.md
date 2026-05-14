rag_project/
├── .env                          # API keys and config
├── .gitignore                    # Git ignore file
├── requirements.txt              # Dependencies
├── main.py                       # Main entry point
├── config.py                     # Configuration settings
├── loaders/
│   └── pdf_loader.py            # PDFPlumber document loader
├── processors/
│   └── text_splitter.py         # Text splitting logic
├── embeddings/
│   └── embeddings_manager.py    # HuggingFace embeddings setup
├── vectorstore/
│   ├── vector_db.py             # Chroma vector store
│   └── retriever.py             # FAISS retriever setup
├── llm/
│   └── llm_model.py             # DeepSeek LLM initialization
├── chains/
│   └── rag_chain.py             # RAG chain assembly
├── utils/
│   └── helpers.py               # Utility functions
├── chroma_db/                    # Vector DB storage (auto-created)
└── pdfs/                         # Your PDF files
    └── your_document.pdf