"""
Main orchestration module for the Late-Chunk RAG system.
Coordinates document retrieval, late chunking, re-ranking, and answer generation.
"""

import sys
from typing import Dict, Any

# Use absolute imports for better module resolution
from retrieval import ingest, fetch_docs, get_collection_info
from chunking import late_chunk
from embeddings import encode_query
from gemini_rank import re_rank, generate_answer_with_sources

def answer(question: str, top_k: int = 40, final_k: int = 3, max_iter: int = 2) -> Dict[str, Any]:
    """
    Main RAG pipeline that orchestrates the entire process.
    
    Args:
        question: User's question
        top_k: Number of initial chunks to consider
        final_k: Number of final passages after re-ranking
        max_iter: Maximum iterations for refinement
        
    Returns:
        Dictionary with answer, sources, and metadata
    """
    print(f"Processing question: {question}")
    
    # Step 1: Encode the query
    query_embedding = encode_query(question)
    print("✓ Query encoded")
    
    # Step 2: Retrieve relevant documents
    documents, metadatas = fetch_docs(query_embedding, n_docs=5)
    if not documents:
        return {
            "answer": "No documents found in the knowledge base. Please ingest some documents first.",
            "sources": [],
            "metadata": {"documents_found": 0}
        }
    
    print(f"✓ Retrieved {len(documents)} documents")
    
    # Step 3: Perform late chunking on retrieved documents
    all_chunks = []
    for doc, meta in zip(documents, metadatas):
        chunks = late_chunk(doc, query_embedding, window=128, stride=64)
        # Add metadata to each chunk
        for chunk in chunks:
            chunk.update({
                "title": meta.get("title", "Unknown"),
                "source_metadata": meta
            })
        all_chunks.extend(chunks)
    
    # Sort all chunks by similarity and take top_k
    all_chunks.sort(key=lambda x: x["similarity"], reverse=True)
    top_chunks = all_chunks[:top_k]
    
    print(f"✓ Generated {len(all_chunks)} chunks, selected top {len(top_chunks)}")
    
    # Step 4: Re-rank using Gemini
    if len(top_chunks) > final_k:
        try:
            ranked_indices = re_rank(question, top_chunks)
            final_chunks = [top_chunks[i] for i in ranked_indices[:final_k]]
            print(f"✓ Re-ranked passages, selected top {len(final_chunks)}")
        except Exception as e:
            print(f"⚠ Re-ranking failed: {e}, using similarity ranking")
            final_chunks = top_chunks[:final_k]
    else:
        final_chunks = top_chunks
    
    # Step 5: Generate final answer
    result = generate_answer_with_sources(question, final_chunks)
    
    # Add metadata
    result["metadata"] = {
        "documents_retrieved": len(documents),
        "chunks_generated": len(all_chunks),
        "chunks_considered": len(top_chunks),
        "final_chunks_used": len(final_chunks),
        "query_embedding_dim": len(query_embedding)
    }
    
    print("✓ Answer generated successfully")
    return result

def ingest_document(title: str, file_path: str) -> str:
    """
    Ingest a document from file path.
    
    Args:
        title: Document title
        file_path: Path to the document file
        
    Returns:
        Document ID
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        return ingest(title, text)
    except Exception as e:
        print(f"Error ingesting document: {e}")
        return None

def interactive_mode():
    """
    Run in interactive mode for continuous querying.
    """
    print("=== Late-Chunk RAG System ===")
    print("Type 'quit' to exit, 'info' for collection info")
    
    while True:
        try:
            query = input("\nEnter your question: ").strip()
            
            if query.lower() == 'quit':
                break
            elif query.lower() == 'info':
                info = get_collection_info()
                print(f"Collection: {info['collection_name']}")
                print(f"Documents: {info['document_count']}")
                continue
            elif not query:
                continue
            
            result = answer(query)
            
            print(f"\n📝 Answer: {result['answer']}")
            print(f"\n📚 Sources ({result['context_used']} used):")
            for source in result['sources']:
                print(f"  {source['index']}. {source['title']} (similarity: {source['similarity']:.3f})")
                print(f"     Preview: {source['text_preview']}")
            
            print(f"\n📊 Metadata: {result['metadata']}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Command line mode
        question = " ".join(sys.argv[1:])
        result = answer(question)
        print(f"Answer: {result['answer']}")
        if result['sources']:
            print("\nSources:")
            for source in result['sources']:
                print(f"- {source['title']}")
    else:
        # Interactive mode
        interactive_mode()
