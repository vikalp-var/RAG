import streamlit as st
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch
import os

# Page configuration
st.set_page_config(
    page_title="RAG System",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
        .main {
            max-width: 1200px;
            padding: 20px;
        }
        .stTitle {
            color: #1f77b4;
            text-align: center;
        }
        .response-box {
            background-color: #f0f2f6;
            padding: 20px;
            border-radius: 10px;
            border-left: 5px solid #1f77b4;
        }
        .query-box {
            background-color: #e8f4f8;
            padding: 15px;
            border-radius: 8px;
        }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_search' not in st.session_state:
    st.session_state.rag_search = None
    st.session_state.initialized = False
    st.session_state.query_history = []

# Title and Header
st.markdown("# 🚀 RAG (Retrieval Augmented Generation) System")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # System status
    st.markdown("### System Status")
    if st.session_state.initialized:
        st.success("✅ System Ready")
    else:
        st.info("⏳ Initializing System...")
    
    # Settings
    st.markdown("### Settings")
    top_k = st.slider("Number of documents to retrieve", min_value=1, max_value=10, value=3, step=1)
    
    # History
    st.markdown("### 📜 Query History")
    if st.session_state.query_history:
        for i, query in enumerate(st.session_state.query_history[-5:], 1):
            st.markdown(f"{i}. {query}")
    else:
        st.info("No queries yet")
    
    # Clear history button
    if st.button("Clear History", key="clear_history"):
        st.session_state.query_history = []
        st.success("History cleared!")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("## 📝 About This System")
    st.markdown("""
    This RAG system helps you:
    - **Search** through your documents using AI
    - **Retrieve** relevant information instantly
    - **Generate** intelligent answers based on your data
    
    ### How to use:
    1. Enter your question in the search box
    2. The system will search through your documents
    3. Get an AI-generated answer based on relevant content
    """)

with col2:
    st.markdown("## 📚 Document Information")
    st.info("""
    **Supported File Types:**
    - PDF files
    - Text files (.txt)
    - CSV files
    - DOCX files
    - XLSX files
    - JSON files
    """)

st.markdown("---")

# Initialize the system
@st.cache_resource
def initialize_rag_system():
    try:
        # Load documents
        data_directory = "data"
        if os.path.exists(data_directory):
            documents = load_all_documents(data_directory)
        else:
            return None
        
        # Load vector store
        store = FaissVectorStore('faiss_store')
        store.load()
        
        # Initialize RAG search
        rag_search = RAGSearch()
        return rag_search
    except Exception as e:
        st.error(f"Error initializing system: {str(e)}")
        return None

# Initialize system on first load
if not st.session_state.initialized:
    with st.spinner("🔄 Loading documents and initializing system..."):
        rag_search = initialize_rag_system()
        if rag_search:
            st.session_state.rag_search = rag_search
            st.session_state.initialized = True
            st.success("✅ System ready!")
        else:
            st.error("Failed to initialize system")

st.markdown("---")

# Main search interface
st.markdown("## 🔍 Ask Your Question")

# Search input
with st.container():
    st.markdown("<div class='query-box'>", unsafe_allow_html=True)
    query = st.text_area(
        "Enter your question:",
        placeholder="Ask anything about your documents...",
        height=100,
        label_visibility="collapsed"
    )
    st.markdown("</div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        search_button = st.button("🔍 Search", use_container_width=True, type="primary")
    
    with col2:
        clear_button = st.button("Clear", use_container_width=True)
    
    with col3:
        example_button = st.button("📋 Example", use_container_width=True)

# Handle search
if search_button and query.strip():
    if st.session_state.initialized and st.session_state.rag_search:
        # Add to history
        st.session_state.query_history.append(query)
        
        with st.spinner("🔄 Searching documents and generating response..."):
            try:
                summary = st.session_state.rag_search.search_and_summarize(query, top_k=top_k)
                
                # Display response
                st.markdown("### 📋 Response")
                st.markdown("<div class='response-box'>", unsafe_allow_html=True)
                st.markdown(summary)
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Copy button
                st.info("💡 Tip: You can ask follow-up questions anytime!")
                
            except Exception as e:
                st.error(f"Error processing query: {str(e)}")
    else:
        st.error("System not initialized. Please refresh the page.")

elif search_button and not query.strip():
    st.warning("Please enter a question!")

# Handle clear
if clear_button:
    st.session_state.query_history.append("")
    st.rerun()

# Handle example
if example_button:
    st.session_state.query_history.append("What is Python?")
    st.rerun()

st.markdown("---")

# Footer
st.markdown("""
    <div style='text-align: center; padding: 20px; color: #666;'>
        <p>🚀 RAG System | Powered by LangChain, FAISS & Groq</p>
        <p style='font-size: 12px;'>© 2025 RAG Project</p>
    </div>
""", unsafe_allow_html=True)
