"""
Command-line interface for the Document RAG system.
Provides easy commands for document ingestion and querying.
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path for imports
src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, src_path)

from document_loader import load_document
from retrieval import ingest, get_collection_info
from main import answer, interactive_mode

def ingest_command(args):
    """Handle document ingestion command."""
    file_path = args.file
    title = args.title or Path(file_path).stem
    
    print(f"Loading document: {file_path}")
    doc_data = load_document(file_path)
    
    if doc_data is None:
        print("Failed to load document")
        return
    
    print(f"Document loaded: {doc_data['size_chars']} characters, {doc_data['size_words']} words")
    
    doc_id = ingest(title, doc_data['text'])
    if doc_id:
        print(f"Successfully ingested document with ID: {doc_id}")
    else:
        print("Failed to ingest document")

def query_command(args):
    """Handle query command."""
    question = args.question
    result = answer(question, top_k=args.top_k, final_k=args.final_k)
    
    print(f"\n📝 Question: {question}")
    print(f"📝 Answer: {result['answer']}")
    
    if result['sources']:
        print(f"\n📚 Sources ({result['context_used']} used):")
        for source in result['sources']:
            print(f"  {source['index']}. {source['title']} (similarity: {source['similarity']:.3f})")
            if args.verbose:
                print(f"     Preview: {source['text_preview']}")
    
    if args.verbose:
        print(f"\n📊 Metadata: {result['metadata']}")

def info_command(args):
    """Handle info command."""
    info = get_collection_info()
    print(f"Collection: {info['collection_name']}")
    print(f"Documents: {info['document_count']}")

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Document RAG System CLI")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest a document')
    ingest_parser.add_argument('file', help='Path to document file')
    ingest_parser.add_argument('--title', help='Document title (default: filename)')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query the knowledge base')
    query_parser.add_argument('question', help='Question to ask')
    query_parser.add_argument('--top-k', type=int, default=40, help='Number of chunks to consider')
    query_parser.add_argument('--final-k', type=int, default=3, help='Number of final passages')
    query_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show collection information')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive mode')
    
    args = parser.parse_args()
    
    if args.command == 'ingest':
        ingest_command(args)
    elif args.command == 'query':
        query_command(args)
    elif args.command == 'info':
        info_command(args)
    elif args.command == 'interactive':
        interactive_mode()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
