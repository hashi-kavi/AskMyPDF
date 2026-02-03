import os
import tempfile
import streamlit as st 
from dotenv import load_dotenv

# LangChain / AI Imports
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# 1. INITIAL CONFIGURATION
st.set_page_config(page_title="Ask My PDF", layout="wide")
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# css
st.markdown("""
    <style>
    .stChatFloatingInputContainer {padding-bottom: 20px;}
    .stTabs [data-baseweb="tab-list"] {gap: 10px;}
    .stTabs [data-baseweb="tab"] {height: 50px; border-radius: 4px 4px 0px 0px;}
    </style>
    """, unsafe_allow_html=True)

# 2. CACHING & STATE MANAGEMENT
@st.cache_resource
def get_embeddings():
    """Loads the embedding model once and keeps it in memory."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# 3. SIDEBAR LAYOUT
with st.sidebar:
    st.image("assets\image.png", width=80) 
    st.title("AskMyPDF")
    st.markdown("---")
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        if "last_response" in st.session_state:
            del st.session_state["last_response"]
        
    st.markdown("### 📜 Past Questions")
    # Show history as clickable expanders (Pulls from memory)
    if st.session_state.messages:
        for i in range(0, len(st.session_state.messages), 2):
            msg = st.session_state.messages[i]
            if msg["role"] == "user" and i+1 < len(st.session_state.messages):
                with st.expander(f"❓ {msg['content'][:30]}..."):
                    st.write(f"**AI:** {st.session_state.messages[i+1]['content']}")
    else:
        st.caption("No history yet.")
    
    st.markdown("---")
    st.caption("Built with Streamlit, LangChain & Groq")

# 4. MAIN LAYOUT & FILE UPLOADER
st.markdown("<h1 style='text-align:center;'>Your Research Assistant</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align:center;color:#4169E1'>Chat with Any PDF</h3>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Upload a PDF to begin", type="pdf")

if uploaded_file:
    # Check if a new file was uploaded to reset the system
    if st.session_state.current_file != uploaded_file.name:
        st.session_state.retriever = None
        st.session_state.messages = []
        st.session_state.current_file = uploaded_file.name
        if "last_response" in st.session_state:
            del st.session_state["last_response"]

    # --- INDEXING LOGIC ---
    if st.session_state.retriever is None:
        with st.status("🔎 Indexing PDF content...", expanded=True):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            
            try:
                loader = PyPDFLoader(tmp_path)
                documents = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = text_splitter.split_documents(documents)
                
                embeddings = get_embeddings()
                db = Chroma.from_documents(chunks, embeddings)
                st.session_state.retriever = db.as_retriever(search_kwargs={"k": 3})
                st.success(f"Successfully processed {len(chunks)} chunks from '{uploaded_file.name}'")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    # --- TABS INTERFACE ---
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📚 Sources", "ℹ️ About"])

    with tab1:
        # Display chat messages
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

        if st.session_state.retriever is not None:
        # Chat Input
            user_input = st.chat_input("Ask a question about your document...")

            if user_input:
                # 1. Store User message
                st.session_state.messages.append({"role": "user", "content": user_input})
                with chat_container:
                    with st.chat_message("user"):
                        st.markdown(user_input)
                
                # 2. Setup Chain
                llm = ChatGroq(
                    groq_api_key=GROQ_API_KEY, 
                    model_name="llama-3.3-70b-versatile",
                    temperature=0.1
                )
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm, 
                    retriever=st.session_state.retriever, 
                    return_source_documents=True
                )
                
                # 3. Get Response
                with st.spinner("🤖 AI is analyzing..."):
                    response = qa_chain.invoke(user_input)
                    answer = response["result"]
                    
                    with chat_container:
                        with st.chat_message("assistant"):
                            st.markdown(answer)
                    
                    # 4. Save AI Response
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state["last_response"] = response
                    st.rerun()

    with tab2:
        if "last_response" in st.session_state:
            res = st.session_state["last_response"]
            st.markdown("### 📚 Relevant Context from PDF")
            for i, doc in enumerate(res["source_documents"]):
                page_num = doc.metadata.get('page', 'N/A') + 1
                with st.expander(f"Reference {i+1} (Page {page_num})"):
                    st.write(doc.page_content)
                    st.caption(f"Source metadata: {doc.metadata}")
        else:
            st.info("Ask a question to see the supporting text chunks here.")

    with tab3:
        st.markdown("""
        ### ℹ️ About this Assistant
        This tool uses **Retrieval Augmented Generation (RAG)** to answer questions.
        - **Model:** Llama 3.3 70B
        - **Vector Store:** ChromaDB
        - **Embedding Model:** MiniLM-L6-v2
        
        
        
        Designed for researchers and students to extract data quickly.
        """)

else:
    st.info("☝️ Please upload a PDF file to start the conversation.")