from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import shutil
from typing import List
import settings
from rag_engine import RAGEngine

app = FastAPI(title="AI Chat Assistant API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG engine
rag_engine = RAGEngine()

@app.get("/")
async def root():
    return {"message": "AI Chat Assistant API"}

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """Upload and process PDF files"""
    try:
        file_paths = []
        
        for file in files:
            if file.content_type != "application/pdf":
                raise HTTPException(status_code=400, detail="Only PDF files are allowed")
            
            file_path = os.path.join(settings.UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            file_paths.append(file_path)
        
        # Process documents
        chunk_count = rag_engine.process_documents(file_paths)
        
        return JSONResponse(
            status_code=200,
            content={
                "message": f"Successfully processed {len(file_paths)} files into {chunk_count} chunks",
                "files": [file.filename for file in files]
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing files: {str(e)}")

@app.post("/query")
async def query_documents(question: str):
    """Query the documents"""
    try:
        result = rag_engine.query(question)
        return JSONResponse(status_code=200, content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error querying documents: {str(e)}")

@app.get("/status")
async def get_status():
    """Get the status of the RAG system"""
    try:
        has_index = rag_engine.load_existing_index()
        return {
            "has_index": has_index,
            "index_path": settings.INDEX_DIR
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting status: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)