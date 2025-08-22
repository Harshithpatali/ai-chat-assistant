import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Paths
UPLOAD_DIR = "../data/uploads"
INDEX_DIR = "../data/index"

# Model settings
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# FAISS settings
FAISS_INDEX_NAME = "document_index"