"""
Model Caching Script - Run ONCE with Internet
This downloads and caches all models (Embeddings + LLM) for offline use.
UPDATED: Optimized for Phi-3 / Gemma2 and SentenceTransformers
"""

import os
import sys

# --- CONFIGURATION ---
# Match these with your main.py
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TARGET_LLM = "phi3"  # Change to "gemma2:2b" if you chose that one

def cache_embedding_model():
    """Download and cache the embedding model using SentenceTransformers directly"""
    print("\n" + "="*70)
    print(f"📦 Step 1: Caching Embedding Model ({EMBEDDING_MODEL})")
    print("="*70)
    
    try:
        from sentence_transformers import SentenceTransformer
        
        print(f"Downloading {EMBEDDING_MODEL}...")
        
        # This matches exactly how main.py loads it
        model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
        
        # Test it
        test_embedding = model.encode("This is a test sentence.")
        
        print(f"✓ Model cached successfully!")
        print(f"✓ Embedding dimension: {len(test_embedding)}")
        return True
        
    except Exception as e:
        print(f"✗ Failed to cache embedding model: {e}")
        return False

def check_ollama_model():
    """Check if the specific optimized LLM is available"""
    print("\n" + "="*70)
    print(f"🤖 Step 2: Checking LLM ({TARGET_LLM})")
    print("="*70)
    
    try:
        import subprocess
        
        # Check if ollama is installed
        result = subprocess.run(['ollama', 'list'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        
        if result.returncode == 0:
            print("✓ Ollama is installed")
            
            # Check for our specific target model
            if TARGET_LLM in result.stdout.lower():
                print(f"✓ Target model '{TARGET_LLM}' found!")
                return True
            else:
                print(f"⚠️  Target model '{TARGET_LLM}' NOT found.")
                print(f"   Downloading now (this may take a while)...")
                
                # Attempt to auto-pull (optional, can be removed if you prefer manual)
                try:
                    print(f"   Running: ollama pull {TARGET_LLM}")
                    subprocess.run(['ollama', 'pull', TARGET_LLM], check=True)
                    print(f"✓ Successfully pulled {TARGET_LLM}")
                    return True
                except:
                    print(f"✗ Auto-pull failed. Please run manually: ollama pull {TARGET_LLM}")
                    return False
        else:
            print("✗ Ollama command failed. Is it installed?")
            return False
            
    except FileNotFoundError:
        print("✗ Ollama not found. Download from https://ollama.com")
        return False
    except Exception as e:
        print(f"✗ Error checking Ollama: {e}")
        return False

def verify_offline_readiness():
    """Final verification using the EXACT logic from main.py"""
    print("\n" + "="*70)
    print("🧪 Step 3: Verifying Offline Readiness")
    print("="*70)
    
    try:
        # Force offline mode for this test
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        
        print("Testing embedding model load (Simulating NO INTERNET)...")
        
        from sentence_transformers import SentenceTransformer
        
        # Try to load exactly as main.py does
        model = SentenceTransformer(EMBEDDING_MODEL, device='cpu')
        test = model.encode("offline test")
        
        print("✓ Embedding model works in strict offline mode!")
        
        # Unset offline mode (good practice, though script ends soon)
        del os.environ['HF_HUB_OFFLINE']
        del os.environ['TRANSFORMERS_OFFLINE']
        
        return True
        
    except Exception as e:
        print(f"✗ Offline test failed: {e}")
        print("\n🔧 The model downloaded but might be in a temp cache.")
        return False

def main():
    print("="*70)
    print(f"🎯 Study Buddy - Optimized Setup ({TARGET_LLM})")
    print("="*70)
    print("\n⚠️  Run this WITH internet. It prepares everything for offline use.\n")
    
    # 1. Cache Embeddings
    emb_success = cache_embedding_model()
    
    # 2. Check/Pull LLM
    llm_success = check_ollama_model()
    
    # 3. Verify Offline
    offline_success = verify_offline_readiness()
    
    print("\n" + "="*70)
    print("📊 Setup Summary")
    print("="*70)
    print(f"{'✅' if emb_success else '❌'} Embedding Model")
    print(f"{'✅' if llm_success else '❌'} LLM ({TARGET_LLM})")
    print(f"{'✅' if offline_success else '❌'} Offline Capable")
    
    if emb_success and llm_success and offline_success:
        print("\n🎉 SUCCESS! You are ready to go fully offline.")
        print(f"   Model: {TARGET_LLM}")
        print("   Next: Run 'python main.py'")
    else:
        print("\n⚠️  Setup incomplete. Please fix errors above.")

if __name__ == "__main__":
    main()