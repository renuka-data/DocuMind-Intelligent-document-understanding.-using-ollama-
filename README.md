# DocuMind-Intelligent-document-understanding.
# 🤖 Chat with PDF Using Ollama, LangChain & FAISS

A locally running **Retrieval-Augmented Generation (RAG)** application that allows users to upload PDF documents and ask questions about their contents using natural language.

The application uses **Ollama** to run local language and embedding models, **LangChain** to manage the RAG pipeline, and **FAISS** for semantic similarity-based document retrieval.

## 📌 Project Overview

This project enables users to interact with PDF documents through a conversational interface.

Instead of manually searching through lengthy PDF documents, users can upload a PDF and ask questions. The application retrieves relevant text passages from the document and uses a Large Language Model (LLM) to generate answers based on the retrieved information.

The application uses semantic search rather than traditional keyword-based search.

## ✨ Features

- Upload PDF documents through a Streamlit interface.
- Extract text from PDF files.
- Split extracted text into smaller chunks.
- Generate vector embeddings using Ollama.
- Store document embeddings in a FAISS vector database.
- Retrieve the top 4 semantically relevant chunks for a user query.
- Generate contextual answers using Llama 3.1.
- Maintain conversational history during the session.
- Avoid unnecessary reprocessing of the same PDF using MD5 file hashing.
- Run language and embedding models locally using Ollama.
- Provide answers based only on the retrieved document context.

## 🏗️ System Architecture

The application follows a Retrieval-Augmented Generation (RAG) architecture.

### Document Processing Pipeline

1. **PDF Upload:** The user uploads a PDF document through Streamlit.
2. **Text Extraction:** PyPDFLoader extracts text from the PDF.
3. **Text Chunking:** RecursiveCharacterTextSplitter divides the extracted text into smaller chunks.
4. **Embedding Generation:** The nomic-embed-text model converts each text chunk into a numerical vector.
5. **Vector Storage:** FAISS stores the generated embeddings for efficient similarity-based retrieval.

### Question Answering Pipeline

1. The user enters a question through the chat interface.
2. The question is converted into an embedding.
3. FAISS performs similarity-based retrieval.
4. The four most relevant document chunks are retrieved.
5. The retrieved chunks are passed to the Llama 3.1 model.
6. The LLM generates an answer using the retrieved context.
7. The generated answer is displayed in the Streamlit interface.

## 🔄 RAG Workflow

```text
                  PDF DOCUMENT
                       |
                       v
                 Text Extraction
                       |
                       v
                  Text Chunking
                 (500 Characters)
                 (100 Overlap)
                       |
                       v
                Embedding Model
                (nomic-embed-text)
                       |
                       v
                 FAISS Vector DB
                       |
                       |
                 USER QUESTION
                       |
                       v
               Question Embedding
                       |
                       v
              Semantic Similarity
                   Retrieval
                       |
                       v
              Retrieve Top 4 Chunks
                       |
                       v
                Llama 3.1 (8B)
                       |
                       v
                 Final Answer
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web-based user interface |
| Ollama | Local model execution |
| Llama 3.1 (8B) | Answer generation |
| nomic-embed-text | Text embedding generation |
| LangChain | RAG pipeline orchestration |
| PyPDFLoader | PDF text extraction |
| RecursiveCharacterTextSplitter | Document chunking |
| FAISS | Vector database and similarity search |

## 📂 Project Structure

```text
Chat-with-PDF/
│
├── app.py                 # Main Streamlit application
├── README.md              # Project documentation
│
└── requirements.txt       # Python dependencies
```

## ⚙️ Prerequisites

Before running the application, ensure that the following are installed:

- Python 3.10 or later
- Ollama
- Git (optional)
- Visual Studio Code (optional)

## 📥 Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Chat-with-PDF
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Required Dependencies

```bash
pip install streamlit langchain langchain-community langchain-text-splitters langchain-ollama langchain-classic faiss-cpu pypdf
```

### 4. Install and Configure Ollama

Download and install Ollama:

https://ollama.com/download

### 5. Download the Required Models

Open a terminal and execute:

**Download Llama 3.1:**

```bash
ollama pull llama3.1:8b
```

**Download nomic-embed-text:**

```bash
ollama pull nomic-embed-text
```

Ensure that the Ollama service is running before launching the application.

## ▶️ Running the Application

Navigate to the project directory and execute:

```bash
streamlit run app.py
```

The application will open in your default web browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

## 🔍 Search Methodology

This project implements **Semantic Search using Vector Similarity**.

It does not use traditional keyword matching or BM25 retrieval.

### How Semantic Search Works

- The document chunks are converted into numerical vector representations.
- The user's question is also converted into a vector.
- FAISS compares the question vector with document vectors.
- The most relevant chunks are selected based on vector similarity.

The application retrieves the top 4 matching chunks using:

```python
retriever = vector_db.as_retriever(
    search_kwargs={"k": 4}
)
```

This allows the application to retrieve relevant information even when the user's question does not contain the exact words used in the PDF.

## ⚙️ Important Configuration Parameters

| Parameter | Value | Description |
|---|---|---|
| Embedding Model | nomic-embed-text | Converts text into embeddings |
| Language Model | llama3.1:8b | Generates answers |
| Temperature | 0 | Produces more deterministic responses |
| Chunk Size | 500 | Maximum chunk size in characters |
| Chunk Overlap | 100 | Overlapping characters between chunks |
| Retrieval Count (k) | 4 | Number of chunks retrieved |
| Vector Database | FAISS | Stores and searches embeddings |

## 🛡️ Answer Generation and Context Restriction

The application uses a custom prompt template that instructs the LLM to:

- Answer questions using only the retrieved PDF context.
- Avoid generating unsupported information.
- Respond with a predefined message when the answer cannot be found in the retrieved context.

The fallback response is:

"I could not find the answer in the PDF."

**Note:** This prompt provides a restriction for answer generation, but it does not guarantee that the model will never produce incorrect information.

## 📌 Current Limitations

- Supports PDF documents only.
- Uses semantic search rather than hybrid search.
- Retrieves only four chunks per query.
- Retrieval quality depends on document quality and embedding performance.
- Scanned PDFs may require OCR because ordinary PDF text extraction cannot reliably extract text from images.
- The application processes one uploaded PDF at a time.
- Chat history is maintained only during the active Streamlit session.
- The FAISS vector database is stored in session state and is not persisted between application sessions.

## 🚀 Future Enhancements

- Implement hybrid search using BM25 and FAISS.
- Add support for multiple PDF documents.
- Introduce reranking to improve retrieval relevance.
- Add OCR support for scanned PDF documents.
- Implement persistent vector database storage.
- Add source citations and page references to generated answers.
- Support additional document formats such as DOCX and TXT.
- Improve conversational memory and follow-up question handling.

## 📄 License

This project is intended for educational and research purposes. Add an appropriate open-source license if you plan to distribute the source code publicly.

---

**Developed using Python, Streamlit, Ollama, LangChain, and FAISS.**
