import os
import glob
from pathlib import Path
from typing import List

# FORCE OFFLINE MODE (after models are cached)
# Comment these lines out for first-time setup WITH internet
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader
)
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# --- OPTIMIZED Configuration for Low-Spec Systems ---
DATA_FOLDER = "./study_materials"
DB_PATH = "./chroma_db"

# Smaller, faster embedding model (90MB vs 420MB for larger models)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Optimized chunking parameters
CHUNK_SIZE = 512          # Smaller chunks = less memory per retrieval
CHUNK_OVERLAP = 50        # Reduced overlap = fewer total chunks
BATCH_SIZE = 100           # Process in smaller batches to save memory

# Supported file types
LOADERS = {
    '.txt': TextLoader,
    '.md': UnstructuredMarkdownLoader,
    '.pdf': PyPDFLoader
}

def load_documents_from_folder(folder_path: str) -> List[Document]:
    """
    Load all supported documents from a folder.
    Memory-efficient: loads one file at a time.
    """
    documents = []
    
    if not os.path.exists(folder_path):
        print(f"Creating folder: {folder_path}")
        os.makedirs(folder_path)
        print("⚠️  Please add your study materials to this folder and run again.")
        return documents
    
    print(f"📂 Scanning folder: {folder_path}")
    
    for ext, loader_class in LOADERS.items():
        files = glob.glob(os.path.join(folder_path, f"*{ext}"))
        for file_path in files:
            try:
                print(f"📄 Loading: {os.path.basename(file_path)}")
                
                # Special handling for text files with encoding issues
                if ext == '.txt':
                    loader = loader_class(file_path, encoding='utf-8')
                else:
                    loader = loader_class(file_path)
                
                docs = loader.load()
                
                # Add metadata
                for doc in docs:
                    doc.metadata['source_file'] = os.path.basename(file_path)
                    doc.metadata['file_type'] = ext
                
                documents.extend(docs)
                print(f"   ✓ Loaded {len(docs)} document(s)")
                
            except Exception as e:
                print(f"   ✗ Error loading {os.path.basename(file_path)}: {e}")
    
    return documents

def create_optimized_chunks(documents: List[Document]) -> List[Document]:
    """
    Create optimized chunks with semantic boundaries.
    Uses separators that maintain context.
    """
    print("\n📝 Splitting documents into chunks...")
    
    # Optimized text splitter with better separators
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",      # Paragraph breaks (highest priority)
            "\n",        # Line breaks
            ". ",        # Sentences
            "! ",        # Exclamations
            "? ",        # Questions
            "; ",        # Clauses
            ", ",        # Phrases
            " ",         # Words
            ""           # Characters (fallback)
        ],
        is_separator_regex=False
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"   ✓ Created {len(chunks)} optimized chunks")
    
    return chunks

def batch_embed_and_store(chunks: List[Document], embeddings, batch_size: int):
    """
    Process chunks in batches to reduce memory usage.
    """
    print(f"\n💾 Creating vector database (batch size: {batch_size})...")
    
    # Remove old database if exists
    if os.path.exists(DB_PATH):
        print("   🗑️  Removing old database...")
        import shutil
        shutil.rmtree(DB_PATH)
    
    # Process first batch to create DB
    first_batch = chunks[:batch_size]
    db = Chroma.from_documents(
        documents=first_batch,
        embedding=embeddings,
        persist_directory=DB_PATH
    )
    print(f"   ✓ Processed batch 1/{(len(chunks)-1)//batch_size + 1}")
    
    # Process remaining batches
    for i in range(batch_size, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        db.add_documents(batch)
        batch_num = (i // batch_size) + 1
        total_batches = (len(chunks)-1)//batch_size + 1
        print(f"   ✓ Processed batch {batch_num}/{total_batches}")
    
    return db

def main():
    """
    Optimized ingestion for low-spec systems.
    """
    print("=" * 70)
    print("🎓 Study Buddy - Optimized Document Ingestion")
    print("=" * 70)
    print("\n⚡ Optimization Settings:")
    print(f"   • Chunk Size: {CHUNK_SIZE} characters")
    print(f"   • Chunk Overlap: {CHUNK_OVERLAP} characters")
    print(f"   • Batch Size: {BATCH_SIZE} chunks")
    print(f"   • Model: {EMBEDDING_MODEL} (lightweight)")
    
    # Step 1: Load documents
    print("\n" + "="*70)
    documents = load_documents_from_folder(DATA_FOLDER)
    
    if not documents:
        print("\n❌ No documents found!")
        print(f"💡 Add .txt, .md, or .pdf files to: {DATA_FOLDER}")
        return
    
    print(f"\n✓ Total documents loaded: {len(documents)}")
    
    # Step 2: Create optimized chunks
    print("="*70)
    chunks = create_optimized_chunks(documents)
    
    # Show statistics
    sources = set(doc.metadata.get('source_file', 'unknown') for doc in chunks)
    print(f"\n📊 Statistics:")
    print(f"   • Total chunks: {chunks}")
    print(f"   • Source files: {len(sources)}")
    print(f"   • Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
    
    for source in sorted(sources):
        count = sum(1 for doc in chunks if doc.metadata.get('source_file') == source)
        print(f"      - {source}: {count} chunks")
    
    # Step 3: Initialize embeddings (offline after first download)
    print("\n" + "="*70)
    print("🔧 Initializing embedding model...")
    print("   ℹ️  First run will download model (~90MB)")
    print("   ℹ️  Subsequent runs use cached model (offline capable)")
    
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},  # Force CPU for compatibility
            encode_kwargs={'normalize_embeddings': True}  # Better retrieval
        )
        print("   ✓ Embedding model ready (cached locally)")
    except Exception as e:
        print(f"   ✗ Failed to load embeddings: {e}")
        print("\n💡 Troubleshooting:")
        print("   1. Check internet connection for first-time download")
        print("   2. Run: pip install sentence-transformers")
        return
    
    # Step 4: Create vector database in batches
    print("\n" + "="*70)
    try:
        db = batch_embed_and_store(chunks, embeddings, BATCH_SIZE)
        print("   ✓ Vector database created successfully!")
    except Exception as e:
        print(f"   ✗ Failed to create database: {e}")
        return
    
    # Step 5: Test the database
    print("\n" + "="*70)
    print("🧪 Running quality tests...")
    print("="*70)
    
    test_queries = [
        ("General search", "What topics are covered in these materials?"),
        ("Specific search", "key concepts")
    ]
    
    for test_name, query in test_queries:
        print(f"\n📌 {test_name}: '{query}'")
        try:
            results = db.similarity_search(query, k=2)
            if results:
                print(f"   ✓ Found {len(results)} relevant chunks")
                print(f"   📄 Top result from: {results[0].metadata.get('source_file', 'unknown')}")
                preview = results[0].page_content[:100].replace('\n', ' ')
                print(f"   💬 Preview: {preview}...")
            else:
                print("   ⚠️  No results found")
        except Exception as e:
            print(f"   ✗ Test failed: {e}")
    
    # Memory usage estimate
    print("\n" + "="*70)
    print("💾 Storage Information:")
    print(f"   • Database location: {DB_PATH}")
    if os.path.exists(DB_PATH):
        size = sum(os.path.getsize(os.path.join(DB_PATH, f)) 
                   for f in os.listdir(DB_PATH) if os.path.isfile(os.path.join(DB_PATH, f)))
        print(f"   • Database size: {size / (1024*1024):.2f} MB")
    
    print("\n" + "="*70)
    print("✅ Ingestion Complete! Your study buddy is ready.")
    print("="*70)
    print("\n📝 Next Steps:")
    print("   1. Run: python main.py")
    print("   2. Open: interface.html in browser")
    print("   3. Test: Works offline after initial setup!")
    print("\n💡 Tip: This system now works OFFLINE - no internet needed!")

if __name__ == "__main__":
    main()