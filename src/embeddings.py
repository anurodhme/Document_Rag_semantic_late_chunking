"""
Embedding service for generating vector representations of text.
Uses sentence-transformers for efficient semantic embeddings.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union

# Initialize the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def encode_text(text: Union[str, List[str]]) -> np.ndarray:
    """
    Encode text into vector embeddings.
    
    Args:
        text: Single text string or list of text strings
        
    Returns:
        numpy array of embeddings
    """
    return model.encode(text)

def encode_query(query: str) -> np.ndarray:
    """
    Encode a query string into vector embedding.
    
    Args:
        query: Query string
        
    Returns:
        numpy array embedding
    """
    return model.encode([query])[0]
