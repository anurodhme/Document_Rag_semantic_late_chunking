"""
Document loading utilities for various file formats.
Supports PDF, TXT, and other common document formats.
"""

import os
from typing import Optional, Dict, Any
try:
    import pypdf
except ImportError:
    pypdf = None

def load_pdf(file_path: str) -> Optional[str]:
    """
    Load text content from a PDF file.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        Extracted text or None if failed
    """
    if not pypdf:
        print("pypdf not installed. Install with: pip install pypdf")
        return None
    
    try:
        with open(file_path, 'rb') as file:
            reader = pypdf.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        print(f"Error loading PDF {file_path}: {e}")
        return None

def load_text_file(file_path: str, encoding: str = 'utf-8') -> Optional[str]:
    """
    Load text content from a text file.
    
    Args:
        file_path: Path to the text file
        encoding: File encoding
        
    Returns:
        File content or None if failed
    """
    try:
        with open(file_path, 'r', encoding=encoding) as file:
            return file.read().strip()
    except Exception as e:
        print(f"Error loading text file {file_path}: {e}")
        return None

def load_document(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Load a document from file path, auto-detecting format.
    
    Args:
        file_path: Path to the document
        
    Returns:
        Dictionary with text content and metadata
    """
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None
    
    file_ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    
    text = None
    
    if file_ext == '.pdf':
        text = load_pdf(file_path)
    elif file_ext in ['.txt', '.md', '.markdown']:
        text = load_text_file(file_path)
    else:
        # Try to load as text file
        text = load_text_file(file_path)
    
    if text is None:
        return None
    
    return {
        'text': text,
        'filename': filename,
        'file_path': file_path,
        'file_type': file_ext,
        'size_chars': len(text),
        'size_words': len(text.split())
    }
