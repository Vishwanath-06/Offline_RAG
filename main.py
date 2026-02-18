import sys
import os
import time

# CRITICAL: Force offline mode BEFORE any imports
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['ANONYMIZED_TELEMETRY'] = 'False'

from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.embeddings import Embeddings
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
from sentence_transformers import SentenceTransformer

# --- OPTIMIZED CONFIGURATION ---
DB_PATH = "./chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# SWITCH TO FASTER MODEL
# Options: "mistral" (Slow, Smart), "phi3" (Fast, Smart), "gemma2:2b" (Very Fast)
LLM_MODEL = "phi3" 

# Retrieval optimization
DEFAULT_K = 3  # Increased slightly for better context
MAX_CONTEXT_LENGTH = 3000

# --- Custom Embeddings Class ---
class OfflineEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        print(f"Loading model from local cache: {model_name}")
        self.model = SentenceTransformer(model_name, device='cpu')
        print(f"✓ Model loaded (dim: {self.model.get_sentence_embedding_dimension()})")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # normalize_embeddings=True improves retrieval quality
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return embedding.tolist()

# --- Initialize Components ---
print(f"🚀 Initializing Study Buddy (Model: {LLM_MODEL})...")

try:
    embeddings = OfflineEmbeddings(EMBEDDING_MODEL)
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": DEFAULT_K})
    
    # OPTIMIZED LLM SETUP
    llm = OllamaLLM(
        model=LLM_MODEL,
        base_url="http://localhost:11434",
        temperature=0.3, # Lower temperature = faster, more focused answers
        num_ctx=2048,
        num_thread=6,    # Utilize 6 threads (adjust based on your CPU P-cores)
        keep_alive="1h"  # Keep model loaded in RAM for 1 hour
    )
    print(f"✓ LLM '{LLM_MODEL}' connected")
    
except Exception as e:
    print(f"❌ Initialization failed: {e}")
    sys.exit(1)

# --- Chains & Prompts ---
qa_template = """Use the following context to answer the question.
If the answer is not in the context, say "I don't know based on the provided text."

Context:
{context}

Question: {question}

Answer:"""

qa_prompt = ChatPromptTemplate.from_template(qa_template)

# --- FastAPI App ---
app = FastAPI(title="Study Buddy API", version="2.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str
    num_sources: Optional[int] = DEFAULT_K

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    timings: dict # New field for debugging speed

@app.post("/query", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    print(f"\n📖 Q: {request.question}")
    t_start = time.time()
    
    try:
        # 1. RETRIEVAL STEP
        retriever.search_kwargs["k"] = request.num_sources
        docs = retriever.invoke(request.question)
        t_retrieval = time.time()
        
        # Format Context
        context_text = "\n\n".join(doc.page_content for doc in docs)
        
        # 2. GENERATION STEP
        print("   Thinking...", end="", flush=True)
        chain = qa_prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": context_text, "question": request.question})
        t_generation = time.time()
        
        # Calculate timings
        time_retrieve = t_retrieval - t_start
        time_generate = t_generation - t_retrieval
        total_time = t_generation - t_start
        
        print(f"\n   ⏱️  Retrieve: {time_retrieve:.2f}s | Generate: {time_generate:.2f}s | Total: {total_time:.2f}s")

        sources = [{"content": doc.page_content[:150]+"...", "file": doc.metadata.get('source_file')} for doc in docs]
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            timings={
                "retrieval_seconds": round(time_retrieve, 2),
                "generation_seconds": round(time_generate, 2),
                "total_seconds": round(total_time, 2)
            }
        )
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)