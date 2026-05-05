# Intelligent RAG (Streamlit)

A Streamlit-based RAG (Retrieval-Augmented Generation) app for document Q&A with a MySQL-backed knowledge base and Chroma vector store.

## Features
- Upload PDF/DOCX/TXT documents and build a knowledge base
- RAG chat over selected documents
- Session history and document management
- Local embeddings (HuggingFace) with Chroma persistence

## Requirements
- Python 3.9+
- MySQL
- A compatible LLM endpoint (OpenAI-compatible API)

## Project Structure
```
app.py                  # Streamlit UI and workflows
config/config.py        # Environment-based configuration
core/database.py        # MySQL models and data access
core/document_processor.py  # Load and chunk documents
core/vector_store.py    # Chroma + embeddings
core/rag_system.py      # RAG logic and chat flow
init_db.sql             # Optional DB init script
requirements.txt        # Python dependencies
```

## Configuration
Create a `.env` file in the project root with values like:
```
DASHSCOPE_API_KEY=your_api_key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_MODEL=qwen3.5-plus

MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=rag

CHROMA_PERSIST_DIRECTORY=./core/chroma_db
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
EMBEDDING_MODEL_PATH=F:\LLM\localModel\BAAI\bge-large-zh-v1.5
```

## Setup
1. Create and activate a Python environment.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Ensure MySQL is running and the database exists.
4. Start the app:
   ```
   streamlit run app.py
   ```

## Usage
- Upload documents in the Knowledge Base tab.
- Select knowledge sources in the Chat tab sidebar.
- Ask questions in the chat input.

## Notes
- The app stores document chunks and metadata in MySQL.
- Embeddings are persisted in `core/chroma_db`.
- If you re-upload a file, new document IDs are generated to avoid collisions.
