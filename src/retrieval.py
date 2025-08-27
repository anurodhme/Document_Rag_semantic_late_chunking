"""
Document retrieval system using ChromaDB for vector storage.
Handles document ingestion and similarity-based retrieval.
"""

import chromadb
import uuid
import os
import textwrap
from typing import List, Tuple, Dict, Any
from embeddings import model as embed_model


# Initialize ChromaDB client
client = chromadb.PersistentClient(path=os.getenv("VDB_PATH", "./chroma_db"))
collection = client.get_or_create_collection("late_chunk_rag")

def ingest(title: str, text: str) -> str:
    """
    Ingest a document into the vector database.
    
    Args:
        title: Document title/identifier
        text: Full document text
        
    Returns:
        Document ID
    """
    doc_id = str(uuid.uuid4())
    
    # Generate embedding for the full document
    embedding = embed_model.encode([text])[0]
    
    collection.add(
        documents=[text],
        metadatas=[{"title": title}],
        ids=[doc_id],
        embeddings=[embedding.tolist()]
    )
    
    print(f"Ingested document: {title} (ID: {doc_id})")
    return doc_id

def fetch_docs(query_vec, n_docs: int = 5) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Retrieve documents based on query vector similarity.
    
    Args:
        query_vec: Query embedding vector
        n_docs: Number of documents to retrieve
        
    Returns:
        Tuple of (documents, metadata)
    """
    hits = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=n_docs
    )
    
    return hits["documents"][0], hits["metadatas"][0]

def search_documents(query: str, n_docs: int = 5) -> List[Dict[str, Any]]:
    """
    Search for documents using a text query.
    
    Args:
        query: Search query text
        n_docs: Number of documents to retrieve
        
    Returns:
        List of document results with metadata
    """
    query_embedding = embed_model.encode([query])[0]
    documents, metadatas = fetch_docs(query_embedding, n_docs)
    
    results = []
    for doc, meta in zip(documents, metadatas):
        results.append({
            "text": doc,
            "title": meta.get("title", "Unknown"),
            "metadata": meta
        })
    
    return results

def get_collection_info() -> Dict[str, Any]:
    """
    Get information about the current collection.
    
    Returns:
        Collection statistics
    """
    count = collection.count()
    return {
        "document_count": count,
        "collection_name": collection.name
    }
