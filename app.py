import os
import tempfile
import streamlit as st 
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

# 1. UI & CONFIGURATION

st.set_page_config(page_title="Universal PDF Scholar", layout="wide")
st.title("📚 Research Assistant: Chat with Any PDF")

import os
# Pro-Tip: Hide your API key using st.secrets or an environment variable in production
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # or use st.secrets["GROQ_API_KEY"] if using Streamlit secrets


# 2. FILE UPLOADER LOGIC

uploaded_file = st.file_uploader("Upload a PDF to begin", type="pdf")

if uploaded_file:
    # Use a temporary file to give PyPDFLoader a path to read
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    # --- Processing the Librarian ---
    with st.status("Indexing your PDF..."):
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        # Free local embedding model
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Create a fresh database for THIS specific upload
        db = Chroma.from_documents(chunks, embeddings)
        # We define the retriever here to find the best 3 chunks
        retriever = db.as_retriever(search_kwargs={"k": 3})
        
    st.success(f"Ready! Processed {len(chunks)} chunks from '{uploaded_file.name}'")

    
    # 3. THE BRAIN (LLM)
    
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1
    )

    # Simplified QA Chain - CRITICAL: return_source_documents=True
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True # This allows us to see page numbers
    )

    
    # 4. CHAT INTERFACE
    
    user_question = st.text_input("Ask a question about your document:")
    
    if user_question:
        with st.spinner("AI is reading the relevant sections..."):
            # Use qa_chain (not rag_chain) as defined above
            response = qa_chain.invoke(user_question)
            
            st.markdown("### 📝 AI Response:")
            st.info(response["result"])

            # Display source documents
            st.markdown("### 📚 Source Documents:")
            for i, doc in enumerate(response["source_documents"]):
                page_num = doc.metadata.get('page', 'N/A') + 1
                with st.expander(f"Source Chunk {i+1} (Page {page_num})"):
                    st.write(doc.page_content)
                    st.caption(f"Metadata: {doc.metadata}")

    # Clean up the temp file after use
    os.remove(tmp_path)

else:
    st.info("Please upload a PDF file to start the conversation.")