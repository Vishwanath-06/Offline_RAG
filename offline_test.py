"""
Offline Test Script for Study Buddy
Run this to verify everything works without internet.
"""

import os
import sys
import socket
import time

def check_internet():
    """Check if internet is available"""
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=3)
        return True
    except OSError:
        return False

def test_ollama():
    """Test if Ollama is running"""
    print("\n🔍 Testing Ollama...")
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            print(f"   ✓ Ollama is running")
            print(f"   ✓ Available models: {[m['name'] for m in models]}")
            return True
        else:
            print(f"   ✗ Ollama responded with status {response.status_code}")
            return False
    except Exception as e:
        print(f"   ✗ Ollama not accessible: {e}")
        print("   💡 Start it with: ollama serve")
        return False

def test_database():
    """Test if database exists and is accessible"""
    print("\n🔍 Testing Vector Database...")
    db_path = "./chroma_db"
    
    if not os.path.exists(db_path):
        print(f"   ✗ Database not found at {db_path}")
        print("   💡 Run: python ingest.py")
        return False
    
    try:
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings
        
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        db = Chroma(
            persist_directory=db_path,
            embedding_function=embeddings
        )
        
        # Try a search
        results = db.similarity_search("test", k=1)
        
        print(f"   ✓ Database loaded successfully")
        print(f"   ✓ Test search returned {len(results)} results")
        
        if results:
            print(f"   ✓ Sample chunk: {results[0].page_content[:50]}...")
        
        return True
        
    except Exception as e:
        print(f"   ✗ Database test failed: {e}")
        return False

def test_embeddings():
    """Test if embeddings model is cached locally"""
    print("\n🔍 Testing Embeddings Model...")
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        
        print("   ⏳ Loading model (should be instant if cached)...")
        start = time.time()
        
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Test embedding
        test_text = "This is a test sentence."
        embedding = embeddings.embed_query(test_text)
        
        load_time = time.time() - start
        
        print(f"   ✓ Model loaded in {load_time:.2f}s")
        print(f"   ✓ Embedding dimension: {len(embedding)}")
        
        if load_time < 2:
            print("   ✓ Model is cached locally (OFFLINE READY)")
        else:
            print("   ⚠️  Slow load time - might need internet")
        
        return True
        
    except Exception as e:
        print(f"   ✗ Embeddings test failed: {e}")
        return False

def test_study_materials():
    """Check if study materials exist"""
    print("\n🔍 Testing Study Materials...")
    materials_path = "./study_materials"
    
    if not os.path.exists(materials_path):
        print(f"   ✗ Folder not found: {materials_path}")
        return False
    
    files = []
    for ext in ['.txt', '.pdf', '.md']:
        files.extend([f for f in os.listdir(materials_path) if f.endswith(ext)])
    
    if files:
        print(f"   ✓ Found {len(files)} study files:")
        for f in files[:5]:  # Show first 5
            print(f"      - {f}")
        if len(files) > 5:
            print(f"      ... and {len(files)-5} more")
        return True
    else:
        print(f"   ⚠️  No study materials found")
        print("   💡 Add .txt, .pdf, or .md files to: ./study_materials/")
        return False

def test_api_imports():
    """Test if all required packages are installed"""
    print("\n🔍 Testing Python Packages...")
    
    packages = {
        'langchain_chroma': 'langchain-chroma',
        'langchain_huggingface': 'langchain-huggingface',
        'langchain_ollama': 'langchain-ollama',
        'fastapi': 'fastapi',
        'uvicorn': 'uvicorn',
        'chromadb': 'chromadb',
        'sentence_transformers': 'sentence-transformers'
    }
    
    missing = []
    for module, package in packages.items():
        try:
            __import__(module)
            print(f"   ✓ {package}")
        except ImportError:
            print(f"   ✗ {package} (MISSING)")
            missing.append(package)
    
    if missing:
        print(f"\n   💡 Install missing packages:")
        print(f"   pip install {' '.join(missing)}")
        return False
    
    return True

def main():
    print("=" * 70)
    print("🧪 Study Buddy - Offline System Test")
    print("=" * 70)
    
    # Check internet status
    has_internet = check_internet()
    if has_internet:
        print("\n⚠️  Internet detected: Disconnect to test offline mode")
        print("   (Or continue to verify all components)")
    else:
        print("\n✅ No internet detected: Testing offline mode")
    
    # Run all tests
    results = {
        "Packages": test_api_imports(),
        "Study Materials": test_study_materials(),
        "Embeddings": test_embeddings(),
        "Database": test_database(),
        "Ollama": test_ollama(),
    }
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 Test Summary")
    print("=" * 70)
    
    passed = sum(results.values())
    total = len(results)
    
    for test, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {status} - {test}")
    
    print(f"\n   Score: {passed}/{total} tests passed")
    
    # Final verdict
    print("\n" + "=" * 70)
    if passed == total:
        print("🎉 ALL TESTS PASSED!")
        if not has_internet:
            print("✅ System is FULLY OFFLINE CAPABLE")
        print("\n📝 You can now:")
        print("   1. Disconnect from internet")
        print("   2. Run: python main.py")
        print("   3. Open: interface.html")
        print("   4. Start studying offline!")
    else:
        print("⚠️  SOME TESTS FAILED")
        print("\n🔧 Fix the issues above, then run this test again")
    print("=" * 70)

if __name__ == "__main__":
    main()