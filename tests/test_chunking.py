"""
Test cases for the chunking module.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.chunking import late_chunk, chunk_document_fixed
from src.embeddings import model
import numpy as np

def test_chunking():
    """Test basic late chunking functionality."""
    doc = "Alice went to the market. Bob stayed home. Charlie visited the library. Diana went shopping."
    query_vec = model.encode(["Where did Alice go?"])[0]
    
    chunks = late_chunk(doc, query_vec, window=4, stride=2)
    
    assert len(chunks) >= 1
    assert "Alice went to the market" in chunks[0]["text"]
    assert "similarity" in chunks[0]
    assert isinstance(chunks[0]["similarity"], float)
    print("✓ Late chunking test passed")

def test_fixed_chunking():
    """Test fixed-size chunking."""
    doc = "This is a test document. " * 100  # Create a longer document
    
    chunks = chunk_document_fixed(doc, chunk_size=100, overlap=20)
    
    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)  # Account for overlap
    print("✓ Fixed chunking test passed")

def test_similarity_scoring():
    """Test that similarity scores are reasonable."""
    doc = "The weather is sunny today. It's a beautiful day for a picnic."
    
    # Query about weather should have high similarity
    weather_query = model.encode(["What's the weather like?"])[0]
    weather_chunks = late_chunk(doc, weather_query, window=10, stride=5)
    
    # Query about sports should have lower similarity
    sports_query = model.encode(["Who won the game?"])[0]
    sports_chunks = late_chunk(doc, sports_query, window=10, stride=5)
    
    # Weather-related chunks should have higher similarity
    max_weather_sim = max(chunk["similarity"] for chunk in weather_chunks)
    max_sports_sim = max(chunk["similarity"] for chunk in sports_chunks)
    
    assert max_weather_sim > max_sports_sim
    print("✓ Similarity scoring test passed")

if __name__ == "__main__":
    test_chunking()
    test_fixed_chunking()
    test_similarity_scoring()
    print("All tests passed! ✅")
