"""
embed_books.py  —  ATMOS Knowledge Base & RAG Indexing Script
=========================================================
PURPOSE  : Reads PDF text books from the 'books/' folder, breaks them
           into distinct contextual paragraphs, creates semantic vector 
           embeddings, and compiles a searchable FAISS database index.
           
INPUT    : PDF books placed inside the "books/" folder.
OUTPUT   : knowledge_base.index   — binary FAISS search database
           knowledge_passages.json — text mapping data
"""

import os
# ================================================================
# ENVIRONMENT CONFIGURATION (Hugging Face Optimization)
# ================================================================
# Suppress the unauthenticated Hugging Face Hub token and symlink warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if "HF_TOKEN" not in os.environ:
    os.environ["HF_TOKEN"] = "anonymous"

# Automatically switch to offline mode if the model files are already downloaded locally
import huggingface_hub
try:
    # Check if the sentence-transformers model is cached locally
    from transformers.utils import TRANSFORMERS_CACHE
    model_cached = os.path.exists(os.path.join(TRANSFORMERS_CACHE, "models--sentence-transformers--all-MiniLM-L6-v2"))
    if model_cached:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
except Exception:
    pass

import sys
import json
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

BOOKS_FOLDER = "books"
INDEX_FILE = "knowledge_base.index"
PASSAGES_FILE = "knowledge_passages.json"

def build_knowledge_base():
    print(f"\n{'='*60}")
    print(f"  ATMOS  HYBRID  KNOWLEDGE  PIPELINE")
    print(f"{'='*60}")

    # 1. Check folder and contents
    if not os.path.exists(BOOKS_FOLDER):
        print(f"\n  ERROR: '{BOOKS_FOLDER}/' folder not found. Please create it.")
        sys.exit(1)

    pdf_files = [f for f in os.listdir(BOOKS_FOLDER) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"\n  ERROR: No PDF files found inside '{BOOKS_FOLDER}/'.")
        print(f"  Please make sure your 3 PDF books are placed inside it.")
        sys.exit(1)

    print(f"\n[1/3] Found {len(pdf_files)} book(s): {pdf_files}")
    
    # 2. Text extraction and chunking
    passages = []
    print("\n[2/3] Extracting text and parsing into paragraph chunks...")
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(BOOKS_FOLDER, pdf_file)
        print(f"  -> Processing: {pdf_file}")
        
        try:
            reader = PdfReader(pdf_path)
            current_chunk = []
            word_count = 0
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if not text:
                    continue
                
                # Split page text into lines and clean up whitespace
                lines = [line.strip() for line in text.split('\n') if line.strip()]
                
                for line in lines:
                    current_chunk.append(line)
                    word_count += len(line.split())
                    
                    # Group text into chunks of ~150 words for clear retrieval context
                    if word_count >= 150:
                        passage_text = " ".join(current_chunk)
                        passages.append({
                            "source": pdf_file,
                            "page": page_num + 1,
                            "text": passage_text
                        })
                        current_chunk = []
                        word_count = 0
                        
            # Handle trailing text from the last page
            if current_chunk:
                passages.append({
                    "source": pdf_file,
                    "page": len(reader.pages),
                    "text": " ".join(current_chunk)
                })
        except Exception as e:
            print(f"  [ERROR] Failed reading {pdf_file}: {e}")

    if not passages:
        print("\n  ERROR: No text could be extracted from your PDF books.")
        sys.exit(1)

    print(f"  Parsed total text segments: {len(passages):,}")

    # 3. Generate Vector Embeddings and Compile Index
    if os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        print("\n[3/3] Initializing local Transformer model (Offline Mode)...")
    else:
        print("\n[3/3] Loading miniLM Transformer model & generating semantic vectors...")
        
    # Using a lightweight, fast, and accurate transformer model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts_to_embed = [p["text"] for p in passages]
    embeddings = model.encode(texts_to_embed, show_progress_bar=True)
    
    # Initialize FAISS database structure
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    
    # Save files to disk
    faiss.write_index(index, INDEX_FILE)
    with open(PASSAGES_FILE, "w", encoding="utf-8") as f:
        json.dump(passages, f, indent=2, ensure_ascii=False)
        
    print(f"\n{'='*60}")
    print(f"  SUCCESS: KNOWLEDGE BASE COMPILED!")
    print(f"  Saved database index: {INDEX_FILE}")
    print(f"  Saved text mapping  : {PASSAGES_FILE}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    build_knowledge_base()