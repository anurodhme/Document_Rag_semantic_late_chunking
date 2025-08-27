#!/usr/bin/env python3
"""
Simple CLI script for the Document RAG system.
Run from the project root directory.
"""

import os
import sys
import argparse
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    parser = argparse.ArgumentParser(description="Document RAG System")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest a document')
    ingest_parser.add_argument('file', help='Path to document file')
    ingest_parser.add_argument('--title', help='Document title (default: filename)')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query the knowledge base')
    query_parser.add_argument('question', help='Question to ask')
    query_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Show collection information')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive mode')
    
    args = parser.parse_args()
    
    if args.command == 'ingest':
        ingest_document(args.file, args.title)
    elif args.command == 'query':
        query_system(args.question, args.verbose)
    elif args.command == 'info':
        show_info()
    elif args.command == 'interactive':
        start_interactive()
    else:
        parser.print_help()

def ingest_document(file_path, title=None):
    """Ingest a document into the system."""
    try:
        from document_loader import load_document
        from retrieval import ingest
        
        if title is None:
            title = Path(file_path).stem
        
        print(f"Loading document: {file_path}")
        doc_data = load_document(file_path)
        
        if doc_data is None:
            print("❌ Failed to load document")
            return
        
        print(f"✓ Document loaded: {doc_data['size_chars']} characters, {doc_data['size_words']} words")
        
        doc_id = ingest(title, doc_data['text'])
        if doc_id:
            print(f"✅ Successfully ingested document with ID: {doc_id}")
        else:
            print("❌ Failed to ingest document")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def query_system(question, verbose=False):
    """Query the RAG system."""
    try:
        from main import answer
        
        print(f"🔍 Processing question: {question}")
        result = answer(question)
        
        print(f"\n📝 Answer: {result['answer']}")
        
        if result['sources']:
            print(f"\n📚 Sources ({result['context_used']} used):")
            for source in result['sources']:
                print(f"  {source['index']}. {source['title']} (similarity: {source['similarity']:.3f})")
                if verbose:
                    print(f"     Preview: {source['text_preview']}")
        
        if verbose and 'metadata' in result:
            print(f"\n📊 Metadata: {result['metadata']}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def show_info():
    """Show collection information."""
    try:
        from retrieval import get_collection_info
        
        info = get_collection_info()
        print(f"📊 Collection: {info['collection_name']}")
        print(f"📄 Documents: {info['document_count']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

def start_interactive():
    """Start interactive mode."""
    try:
        from main import interactive_mode
        interactive_mode()
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
