import os
import sys

# 1. FORCE OFFLINE MODE
# These environment variables tell the library: "Do not touch the internet."
# If the model isn't cached, the script will crash immediately.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

print("🕵️  Verifying offline embedding cache...")

try:
    from sentence_transformers import SentenceTransformer
    
    # 2. Try to load the model
    # If this line works, the model is physically on your disk.
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("\n✅ SUCCESS: Model found in local cache!")
    print(f"   Model path: {model.get_sentence_embedding_dimension()}")
    
except Exception as e:
    print("\n❌ FAILURE: Model not found offline.")
    print(f"   Error: {e}")
    print("   Run 'cache_models.py' with internet connected to fix this.")