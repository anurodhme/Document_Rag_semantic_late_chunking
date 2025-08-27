"""
Late chunking implementation for query-time semantic chunking.
This approach chunks documents at query time based on semantic similarity.
"""

import tiktoken
import numpy as np
from typing import List, Dict, Any
from embeddings import model as embed_model

# Initialize tokenizer
tokenizer = tiktoken.get_encoding("cl100k_base")

def late_chunk(doc: str, query_vec: np.ndarray, window: int = 128, stride: int = 64) -> List[Dict[str, Any]]:
    """
    Perform late chunking on a document based on query similarity.
    
    Args:
        doc: The document text to chunk
        query_vec: Query embedding vector
        window: Size of each chunk in tokens
        stride: Overlap between chunks in tokens
        
    Returns:
        List of chunks with text and similarity scores
    """
    # Tokenize the document
    tokens = tokenizer.encode(doc)
    
    if len(tokens) <= window:
        # Document is smaller than window size
        chunk_text = tokenizer.decode(tokens)
        chunk_embedding = embed_model.encode([chunk_text])[0]
        similarity = np.dot(query_vec, chunk_embedding) / (
            np.linalg.norm(query_vec) * np.linalg.norm(chunk_embedding)
        )
        return [{
            "text": chunk_text,
            "similarity": float(similarity),
            "start_token": 0,
            "end_token": len(tokens)
        }]
    
    chunks = []
    
    # Create sliding windows
    for start in range(0, len(tokens) - window + 1, stride):
        end = min(start + window, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        
        # Generate embedding for this chunk
        chunk_embedding = embed_model.encode([chunk_text])[0]
        
        # Calculate similarity with query
        similarity = np.dot(query_vec, chunk_embedding) / (
            np.linalg.norm(query_vec) * np.linalg.norm(chunk_embedding)
        )
        
        chunks.append({
            "text": chunk_text,
            "similarity": float(similarity),
            "start_token": start,
            "end_token": end
        })
    
    # Sort by similarity (highest first)
    chunks.sort(key=lambda x: x["similarity"], reverse=True)
    
    return chunks

def chunk_document_fixed(doc: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Simple fixed-size chunking for comparison.
    
    Args:
        doc: Document text
        chunk_size: Size of each chunk in characters
        overlap: Overlap between chunks in characters
        
    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    
    while start < len(doc):
        end = min(start + chunk_size, len(doc))
        chunk = doc[start:end]
        chunks.append(chunk)
        
        if end >= len(doc):
            break
            
        start = end - overlap
    
    return chunks
