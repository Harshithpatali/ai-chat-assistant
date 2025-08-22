import os
import pickle
from typing import List, Dict, Any
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.schema import Document
import settings

class RAGEngine:
    def __init__(self):
        self.vectorstore = None
        self.qa_chain = None
        self.embeddings = self._initialize_embeddings()
        
    def _initialize_embeddings(self):
        """Initialize embeddings model"""
        if settings.OPENAI_API_KEY:
            return OpenAIEmbeddings(openai_api_key=settings.OPENAI_API_KEY)
        else:
            return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    
    def process_documents(self, file_paths: List[str]):
        """Process PDF documents and create vector store"""
        documents = []
        
        for file_path in file_paths:
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
        chunks = text_splitter.split_documents(documents)
        
        # Create vector store
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        
        # Save vector store
        self.vectorstore.save_local(settings.INDEX_DIR)
        
        # Save metadata about chunks
        chunks_metadata = [
            {
                "source": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page", "unknown"),
                "content_preview": chunk.page_content[:100] + "..."
            }
            for chunk in chunks
        ]
        
        with open(os.path.join(settings.INDEX_DIR, "chunks_metadata.pkl"), "wb") as f:
            pickle.dump(chunks_metadata, f)
        
        return len(chunks)
    
    def load_existing_index(self):
        """Load existing FAISS index if available"""
        index_path = os.path.join(settings.INDEX_DIR, "index.faiss")
        if os.path.exists(index_path):
            self.vectorstore = FAISS.load_local(settings.INDEX_DIR, self.embeddings)
            return True
        return False
    
    def initialize_qa_chain(self):
        """Initialize the QA chain"""
        if not self.vectorstore:
            if not self.load_existing_index():
                raise ValueError("No vector store available. Please process documents first.")
        
        # Create retriever
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        
        # Create QA chain
        if settings.OPENAI_API_KEY:
            llm = OpenAI(openai_api_key=settings.OPENAI_API_KEY, temperature=0)
        else:
            # Fallback to a different LLM if OpenAI is not available
            from langchain.llms import HuggingFaceHub
            llm = HuggingFaceHub(repo_id="google/flan-t5-large", model_kwargs={"temperature": 0})
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system"""
        if not self.qa_chain:
            self.initialize_qa_chain()
        
        result = self.qa_chain({"query": question})
        return {
            "answer": result["result"],
            "source_documents": [
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", "unknown"),
                    "content": doc.page_content
                }
                for doc in result["source_documents"]
            ]
        }