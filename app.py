import hashlib
import tempfile
import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
st.set_page_config(page_title="Chat with PDF Ollama",page_icon="🤖",layout="wide")
st.title("🤖 Chat with PDF using ollama")
st.caption("Local RAG application using Ollama + LangChain + FAISS")
# INITIALIZING SESSION STATE
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "retrieval_chain" not in st.session_state:
    st.session_state.retrieval_chain = None
if "file_hash" not in st.session_state:
    st.session_state.file_hash = None
if "file_name" not in st.session_state:
    st.session_state.file_name = None
if "messages" not in st.session_state:
    st.session_state.messages = []
# EMBEDDING CREATION
embeddings = OllamaEmbeddings(model="nomic-embed-text")
# CHAT MODEL
llm = ChatOllama(model="llama3.1:8b",temperature=0)
# PROCESSING PDF
def process_pdf(uploaded_file):
    # Read PDF bytes
    pdf_bytes = uploaded_file.getvalue()
    # Create file hash
    file_hash = hashlib.md5(pdf_bytes).hexdigest()
    # Avoid processing the same PDF again
    if (st.session_state.file_hash == file_hash and st.session_state.vector_db is not None):
        return
    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as temp_file:
        temp_file.write(pdf_bytes)
        pdf_path = temp_file.name
    try:
        # Load PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        # Split documents
        splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=100)
        chunks = splitter.split_documents(documents)
        if not chunks:
            raise ValueError("No readable text found in the PDF.")
        # Create vector database
        vector_db = FAISS.from_documents(chunks,embeddings)
        # Create retriever
        retriever = vector_db.as_retriever(search_kwargs={"k": 4})
        # Prompt template
        prompt = ChatPromptTemplate.from_template(
            """
            You are a helpful PDF assistant.Answer the user's question using ONLY the information provided in the context.
            If the answer cannot be found in the context, say: "I could not find the answer in the PDF."
            Do not invent information.
            Context:
            {context}
            Question:
            {input}
            """)
        # Document chain
        document_chain = create_stuff_documents_chain(llm,prompt)
        # Retrieval chain
        retrieval_chain = create_retrieval_chain(retriever,document_chain)
        # Save everything in session state
        st.session_state.vector_db = vector_db
        st.session_state.retrieval_chain = retrieval_chain
        st.session_state.file_hash = file_hash
        st.session_state.file_name = uploaded_file.name
        # Clear previous chat when a NEW PDF is uploaded
        st.session_state.messages = []
    finally:
        # Delete temporary PDF
        if os.path.exists(pdf_path):
            os.remove(pdf_path)
# DISPLAY PREVIOUS CHAT
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
# SINGLE CHAT INPUT
prompt = st.chat_input("Ask something about your PDF...",accept_file=True,file_type=["pdf"],max_upload_size=200)
# PROCESS USER INPUT
if prompt:
    # Extract question
    question = prompt.text
    # Extract uploaded files
    files = prompt.files
    # IF PDF UPLOADED
    if files:
        uploaded_file = files[0]
        try:
            with st.spinner("Processing PDF..."):
                process_pdf(uploaded_file)
            st.success(f"PDF loaded: {uploaded_file.name}")
        except Exception as e:
            st.error(f"PDF processing error: {e}")
            st.stop()
    # IF USER ENTERED A QUESTION
    if question:
        # Display user message
        with st.chat_message("user"):
            st.markdown(question)
        # Save user message
        st.session_state.messages.append({"role": "user","content": question})
        # Check whether PDF exists
        if st.session_state.retrieval_chain is None:
            answer = ("Please upload a PDF first "
                "using the attachment button.")
            with st.chat_message("assistant"):
                st.markdown(answer)
        else:
            with st.chat_message("assistant"):
                with st.spinner("Searching the PDF..."):
                    response = (st.session_state.retrieval_chain.invoke({"input": question}))
                    answer = response["answer"]
                st.markdown(answer)
        # Save assistant response
        st.session_state.messages.append({"role": "assistant","content": answer})
