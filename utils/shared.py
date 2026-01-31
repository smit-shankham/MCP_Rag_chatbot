import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import torch
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import re
import warnings
warnings.filterwarnings("ignore")

# Lazy load embedding model
_embedding_model = None
def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model

def load_model(model_path: Path):
    """Returns tokenizer AND model"""
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return tokenizer, model

def load_pdf_text(pdf_path: str) -> str:
    """Extract text using pypdf"""
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text: 
                text += page_text + "\n"
        return text
    except Exception as e:
        return "PDF extraction failed."

def split_text(text: str, chunk_size=500, overlap=100):
    """Split text into overlapping chunks"""
    if not text.strip():
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def build_index(chunks):
    """SAFE FAISS index building"""
    if not chunks:
        return faiss.IndexFlatL2(384), []
    
    embedding_model = get_embedding_model()
    embeddings = embedding_model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    
    # Ensure proper shape and dtype
    if len(embeddings.shape) != 2:
        embeddings = embeddings.reshape(len(chunks), -1)
    embeddings = embeddings.astype('float32')
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    
    return index, chunks

def retrieve_context(query, index, chunks, top_k=3):
    """BULLETPROOF FAISS retrieval"""
    try:
        if index.ntotal == 0 or not chunks:
            return "No documents available."
        
        embedding_model = get_embedding_model()
        query_vec = embedding_model.encode([query], convert_to_numpy=True).astype('float32')
        
        # Safe FAISS search
        distances, indices = index.search(query_vec, min(top_k, index.ntotal))
        
        context_parts = []
        for score, i in zip(distances[0], indices[0]):
            if score < 1.0:  # tune threshold
                context_parts.append(chunks[int(i)])
        
        context = "\n".join(context_parts[:top_k])
        return context if context_parts else "No relevant information found."
        
    except Exception as e:
        return "Context retrieval failed."
