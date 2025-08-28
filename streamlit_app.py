"""
Streamlit web interface for the Document RAG system.
Provides an intuitive UI for document ingestion and querying.
"""

import streamlit as st
import sys
import os
from pathlib import Path
import tempfile


# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from document_loader import load_document
from retrieval import ingest, get_collection_info
from main import answer

# Page configuration
st.set_page_config(
    page_title="Document RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 3rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        color: #0c5460;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #f8f9fa;
        border-left: 4px solid #007bff;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0 0.25rem 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Document RAG System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Late-Chunking RAG with Gemini Re-ranking</p>', unsafe_allow_html=True)
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Query Documents", "Upload Documents", "Collection Info"])
    
    if page == "Query Documents":
        query_page()
    elif page == "Upload Documents":
        upload_page()
    elif page == "Collection Info":
        info_page()

def query_page():
    st.header("🔍 Query Your Documents")
    
    # Query input
    question = st.text_area(
        "Enter your question:",
        placeholder="What are the benefits of late chunking?",
        height=100
    )
    
    # Advanced options in expander
    with st.expander("⚙️ Advanced Options"):
        col1, col2, col3 = st.columns(3)
        with col1:
            top_k = st.slider("Documents to retrieve", 10, 100, 40)
        with col2:
            final_k = st.slider("Final chunks to use", 1, 10, 3)
        with col3:
            max_iter = st.slider("Max iterations", 1, 5, 2)
    
    # Query button
    if st.button("🚀 Search", type="primary", use_container_width=True):
        if question.strip():
            with st.spinner("🔍 Processing your question..."):
                try:
                    result = answer(question, top_k=top_k, final_k=final_k, max_iter=max_iter)
                    
                    # Display answer
                    st.markdown("### 📝 Answer")
                    st.markdown(result['answer'])
                    
                    # Display sources
                    if 'sources' in result and result['sources']:
                        st.markdown("### 📚 Sources")
                        for i, source in enumerate(result['sources'], 1):
                            with st.container():
                                st.markdown(f"""
                                <div class="source-box">
                                    <strong>Source {i}: {source.get('title', 'Unknown')}</strong><br>
                                    <em>Similarity: {source.get('similarity', 'N/A'):.3f}</em><br>
                                    <p>{source.get('preview', source.get('text', ''))[:300]}...</p>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    # Display metadata
                    if 'metadata' in result:
                        with st.expander("📊 Query Metadata"):
                            metadata = result['metadata']
                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("Documents Retrieved", metadata.get('documents_retrieved', 'N/A'))
                                st.metric("Chunks Generated", metadata.get('chunks_generated', 'N/A'))
                            with col2:
                                st.metric("Chunks Considered", metadata.get('chunks_considered', 'N/A'))
                                st.metric("Final Chunks Used", metadata.get('final_chunks_used', 'N/A'))
                    
                except Exception as e:
                    st.error(f"❌ Error processing query: {str(e)}")
        else:
            st.warning("⚠️ Please enter a question to search.")

def upload_page():
    st.header("📤 Upload Documents")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        accept_multiple_files=True,
        type=['pdf', 'txt', 'md'],
        help="Supported formats: PDF, TXT, Markdown"
    )
    
    if uploaded_files:
        st.markdown(f"**Selected {len(uploaded_files)} file(s):**")
        for file in uploaded_files:
            st.write(f"- {file.name} ({file.size} bytes)")
        
        # Process files button
        if st.button("🔄 Process Documents", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    # Update progress
                    progress = (i + 1) / len(uploaded_files)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_file_path = tmp_file.name
                    
                    try:
                        # Load document
                        doc_data = load_document(tmp_file_path)
                        
                        if doc_data is None:
                            st.error(f"❌ Failed to load {uploaded_file.name}")
                            continue
                        
                        # Ingest document
                        title = Path(uploaded_file.name).stem
                        doc_id = ingest(title, doc_data['text'])
                        
                        if doc_id:
                            st.success(f"✅ Successfully processed {uploaded_file.name}")
                            st.markdown(f"""
                            <div class="success-box">
                                <strong>{uploaded_file.name}</strong><br>
                                📄 {doc_data['size_chars']:,} characters, {doc_data['size_words']:,} words<br>
                                🆔 Document ID: {doc_id}
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.error(f"❌ Failed to ingest {uploaded_file.name}")
                    
                    finally:
                        # Clean up temporary file
                        os.unlink(tmp_file_path)
                
                except Exception as e:
                    st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
            
            status_text.text("✅ Processing complete!")
            progress_bar.progress(1.0)

def info_page():
    st.header("📊 Collection Information")
    
    if st.button("🔄 Refresh Info", use_container_width=True):
        try:
            with st.spinner("Fetching collection information..."):
                info = get_collection_info()
            
            if info:
                st.markdown("### 📈 Collection Statistics")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Documents", info.get('count', 'N/A'))
                with col2:
                    st.metric("Collection Name", info.get('name', 'N/A'))
                with col3:
                    st.metric("Embedding Dimension", info.get('dimension', 'N/A'))
                
                # Additional info
                if 'metadata' in info:
                    with st.expander("🔍 Detailed Information"):
                        st.json(info['metadata'])
                
                st.markdown(f"""
                <div class="info-box">
                    <strong>Collection Status:</strong> Active<br>
                    <strong>Last Updated:</strong> {info.get('last_updated', 'Unknown')}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("⚠️ No collection information available. Try uploading some documents first.")
        
        except Exception as e:
            st.error(f"❌ Error fetching collection info: {str(e)}")

if __name__ == "__main__":
    main()
