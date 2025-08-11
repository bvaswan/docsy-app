import streamlit as st
import os
from typing import List, Dict, Any
import tempfile
import pickle
from pathlib import Path

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain, LLMChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.llms.base import LLM

# Sentence Transformers
from sentence_transformers import SentenceTransformer
import numpy as np

# Hugging Face Transformers for local LLM
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

class LocalLLM(LLM):
    """Custom LLM wrapper for local Hugging Face models"""
    
    def __init__(self, model_name="microsoft/DialoGPT-medium"):
        super().__init__()
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Use a smaller model for demo purposes
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_length=512,
            temperature=0.7,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
    
    def _call(self, prompt: str, stop: List[str] = None) -> str:
        try:
            response = self.generator(prompt, max_new_tokens=150)
            generated_text = response[0]['generated_text']
            # Remove the original prompt from the response
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()
            return generated_text
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    @property
    def _llm_type(self) -> str:
        return "local_hf_llm"

class DocumentProcessor:
    """Handle document loading and processing"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
    
    def load_documents(self, uploaded_files) -> List[Document]:
        documents = []
        
        for uploaded_file in uploaded_files:
            # Create a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            try:
                file_extension = uploaded_file.name.split('.')[-1].lower()
                
                if file_extension == 'pdf':
                    loader = PyPDFLoader(tmp_file_path)
                elif file_extension == 'txt':
                    loader = TextLoader(tmp_file_path)
                elif file_extension == 'csv':
                    loader = CSVLoader(tmp_file_path)
                else:
                    st.warning(f"Unsupported file type: {file_extension}")
                    continue
                
                docs = loader.load()
                documents.extend(docs)
                
            except Exception as e:
                st.error(f"Error loading {uploaded_file.name}: {str(e)}")
            finally:
                # Clean up temporary file
                os.unlink(tmp_file_path)
        
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        return self.text_splitter.split_documents(documents)

class VectorStoreManager:
    """Manage vector embeddings and similarity search"""
    
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vectorstore = None
    
    def create_vectorstore(self, documents: List[Document]):
        """Create FAISS vector store from documents"""
        if documents:
            self.vectorstore = FAISS.from_documents(documents, self.embeddings)
            return True
        return False
    
    def save_vectorstore(self, path: str):
        """Save vector store to disk"""
        if self.vectorstore:
            self.vectorstore.save_local(path)
    
    def load_vectorstore(self, path: str):
        """Load vector store from disk"""
        if os.path.exists(path):
            self.vectorstore = FAISS.load_local(path, self.embeddings)
            return True
        return False
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Perform similarity search"""
        if self.vectorstore:
            return self.vectorstore.similarity_search(query, k=k)
        return []

class TextSummarizer:
    """Handle text summarization"""
    
    def __init__(self):
        # Use a pre-trained summarization model
        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
    
    def summarize_text(self, text: str, max_length: int = 150, min_length: int = 50) -> str:
        """Summarize the given text"""
        try:
            # Split text if it's too long
            max_input_length = 1024
            if len(text) > max_input_length:
                # Take the first part for summarization
                text = text[:max_input_length]
            
            summary = self.summarizer(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )
            return summary[0]['summary_text']
        except Exception as e:
            return f"Error in summarization: {str(e)}"
    
    def summarize_documents(self, documents: List[Document]) -> str:
        """Summarize multiple documents"""
        combined_text = "\n\n".join([doc.page_content for doc in documents[:5]])  # Limit to first 5 docs
        return self.summarize_text(combined_text, max_length=200, min_length=100)

class RAGChatbot:
    """Main RAG Chatbot class"""
    
    def __init__(self):
        self.doc_processor = DocumentProcessor()
        self.vector_manager = VectorStoreManager()
        self.summarizer = TextSummarizer()
        self.llm = None
        self.qa_chain = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
    def initialize_llm(self):
        """Initialize the local LLM"""
        if self.llm is None:
            with st.spinner("Loading language model..."):
                self.llm = LocalLLM()
    
    def setup_qa_chain(self):
        """Setup the conversational retrieval chain"""
        if self.vector_manager.vectorstore and self.llm:
            # Custom prompt template
            prompt_template = """
            You are a helpful AI assistant. Use the following pieces of context to answer the question at the end. 
            If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.
            
            Context: {context}
            
            Question: {question}
            
            Answer: """
            
            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
            
            self.qa_chain = ConversationalRetrievalChain.from_llm(
                llm=self.llm,
                retriever=self.vector_manager.vectorstore.as_retriever(search_kwargs={"k": 4}),
                memory=self.memory,
                return_source_documents=True,
                combine_docs_chain_kwargs={"prompt": PROMPT}
            )
    
    def process_documents(self, uploaded_files):
        """Process uploaded documents and create vector store"""
        documents = self.doc_processor.load_documents(uploaded_files)
        if documents:
            split_docs = self.doc_processor.split_documents(documents)
            success = self.vector_manager.create_vectorstore(split_docs)
            if success:
                self.setup_qa_chain()
                return len(split_docs), documents
        return 0, []
    
    def get_answer(self, question: str) -> Dict[str, Any]:
        """Get answer from the chatbot"""
        if not self.qa_chain:
            return {"answer": "Please upload documents first.", "sources": []}
        
        try:
            result = self.qa_chain({"question": question})
            return {
                "answer": result["answer"],
                "sources": result.get("source_documents", [])
            }
        except Exception as e:
            return {"answer": f"Error processing question: {str(e)}", "sources": []}
    
    def summarize_uploaded_docs(self, documents: List[Document]) -> str:
        """Summarize uploaded documents"""
        return self.summarizer.summarize_documents(documents)

# Streamlit UI
def main():
    st.set_page_config(
        page_title="Docsy",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Initialize chatbot
    if 'docsy' not in st.session_state:
        st.session_state.docsy = RAGChatbot()
    
    # Initialize chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Initialize show_welcome
    if 'show_welcome' not in st.session_state:
        st.session_state.show_welcome = True
    
    # Custom CSS for Claude-like styling
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        margin-bottom: 2rem;
    }
    .docsy-title {
        font-size: 3.5rem;
        font-weight: 600;
        color: #1a1a1a;
        margin-bottom: 0.5rem;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .creator-text {
        font-size: 1rem;
        color: #666;
        font-weight: 400;
        margin-top: 0.5rem;
    }
    .welcome-container {
        max-width: 800px;
        margin: 0 auto;
        padding: 2rem;
        text-align: center;
    }
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 1.5rem;
        margin: 2rem 0;
    }
    .feature-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #e9ecef;
    }
    .feature-icon {
        font-size: 2rem;
        margin-bottom: 1rem;
    }
    .chat-container {
        max-width: 800px;
        margin: 0 auto;
    }
    .stButton > button {
        width: 100%;
        background: #1976d2;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    .upload-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div class="main-header">
        <div class="docsy-title">Docsy</div>
        <div class="creator-text">Created by Bhunesh Vaswani</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Welcome screen or chat interface
    if st.session_state.show_welcome and not st.session_state.chat_history:
        # Welcome Screen
        st.markdown("""
        <div class="welcome-container">
            <h2>Your intelligent document assistant</h2>
            <p>Upload your documents and I'll help you understand, summarize, and explore them through natural conversation.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Features
        st.markdown("""
        <div class="feature-grid">
            <div class="feature-card">
                <div class="feature-icon">📄</div>
                <h4>Document Processing</h4>
                <p>Upload PDFs, text files, and spreadsheets for instant analysis</p>
            </div>
            <div class="feature-card">
                <div class="feature-icon">🔍</div>
                <h4>Smart Search</h4>
                <p>Find relevant information using semantic vector search</p>
            </div>
            <div class="feature-card">
                <div class="feature-icon">📝</div>
                <h4>Auto Summarization</h4>
                <p>Get instant summaries of your uploaded documents</p>
            </div>
            <div class="feature-card">
                <div class="feature-icon">💬</div>
                <h4>Natural Chat</h4>
                <p>Ask questions in plain English and get contextual answers</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Upload section
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("Get Started")
        
        uploaded_files = st.file_uploader(
            "Upload your documents to begin",
            type=['pdf', 'txt', 'csv'],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, CSV"
        )
        
        if uploaded_files:
            if st.button("Start with Docsy", type="primary"):
                with st.spinner("Processing your documents..."):
                    # Initialize LLM
                    st.session_state.docsy.initialize_llm()
                    
                    # Process documents
                    num_chunks, documents = st.session_state.docsy.process_documents(uploaded_files)
                    
                    if num_chunks > 0:
                        # Generate summary
                        with st.spinner("Creating document summary..."):
                            summary = st.session_state.docsy.summarize_uploaded_docs(documents)
                            st.session_state.document_summary = summary
                        
                        st.session_state.show_welcome = False
                        st.success(f"✅ Successfully processed {len(uploaded_files)} files!")
                        st.rerun()
                    else:
                        st.error("Failed to process documents. Please try again.")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
    else:
        # Chat Interface
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        
        # Show document summary if available
        if hasattr(st.session_state, 'document_summary') and st.session_state.document_summary:
            with st.expander("📄 Document Summary", expanded=False):
                st.write(st.session_state.document_summary)
        
        # Display chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and "sources" in message:
                    if message["sources"]:
                        with st.expander("📚 Sources"):
                            for i, source in enumerate(message["sources"]):
                                st.text(f"Source {i+1}: {source.page_content[:200]}...")
        
        # Chat input
        if hasattr(st.session_state, 'docsy') and st.session_state.docsy.qa_chain:
            if prompt := st.chat_input("Message Docsy..."):
                # Add user message to chat history
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                
                # Display user message
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Generate and display assistant response
                with st.chat_message("assistant"):
                    with st.spinner(""):
                        response = st.session_state.docsy.get_answer(prompt)
                        st.markdown(response["answer"])
                        
                        # Display sources
                        if response["sources"]:
                            with st.expander("📚 Sources"):
                                for i, source in enumerate(response["sources"]):
                                    st.text(f"Source {i+1}: {source.page_content[:200]}...")
                        
                        # Add assistant message to chat history
                        st.session_state.chat_history.append({
                            "role": "assistant", 
                            "content": response["answer"],
                            "sources": response["sources"]
                        })
        else:
            st.info("Please upload documents to start chatting with Docsy.")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Footer controls
        st.markdown("---")
        col1, col2, col3 = st.columns([1,1,1])
        
        with col1:
            if st.button("🏠 New Session"):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()
        
        with col2:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                if hasattr(st.session_state, 'docsy'):
                    st.session_state.docsy.memory.clear()
                st.rerun()
                
        with col3:
            if st.button("📤 Upload More"):
                st.session_state.show_welcome = True
                st.rerun()

if __name__ == "__main__":
    main()