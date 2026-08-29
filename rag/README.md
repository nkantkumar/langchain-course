# Pinecone & local Ollama RAG implementation

This directory contains a Retrieval-Augmented Generation (RAG) system built with LangChain, LangChain Expression Language (LCEL), Pinecone vector database, and local Ollama models.

## Architecture Overview

```mermaid
graph TD
    Data[data.txt] --> Ingest[ingest.py]
    Ingest -->|Ollama Embeddings| Pinecone[(Pinecone Vector DB)]
    Query[User Query] --> Retriever[Pinecone Retriever]
    Retriever -->|Relevant Context| LCEL[LCEL Chain]
    Query --> LCEL
    LCEL -->|Context + Prompt| Ollama[Local Ollama llama3.2]
    Ollama --> Output[Generated Answer]
```

## Prerequisite Setup

### 1. Install & Configure Ollama
1. Download and install [Ollama](https://ollama.com).
2. Open your terminal and pull the models required for this project:
   - For document embeddings:
     ```bash
     ollama pull nomic-embed-text
     ```
   - For language generation:
     ```bash
     ollama pull llama3.2
     ```
3. Make sure the Ollama application is running in the background.

### 2. Configure Pinecone Index
1. Log in to your [Pinecone Console](https://www.pinecone.io/).
2. Create a new Index:
   - **Name**: Choose a name (e.g. `langchain-course-rag`).
   - **Dimension**: **768** (This matches the output dimension of the `nomic-embed-text` embedding model).
   - **Metric**: **Cosine**.
   - **Spec**: Choose your provider (e.g., AWS Serverless in `us-east-1`).

### 3. Update Environment Variables (`.env`)
Open the `.env` file at the project root and enter your Pinecone details:
```env
PINECONE_API_KEY=your_actual_pinecone_api_key_here
PINECONE_INDEX_NAME=your_actual_pinecone_index_name_here
```

---

## How to Run

### Step 1: Ingest Data
This step reads `rag/data.txt`, splits the text, generates vector embeddings, and stores them in your Pinecone index.
```bash
python rag/ingest.py
```

### Step 2: Query the RAG Pipeline
This step initializes an interactive console session. Enter questions to retrieve contextual answers sourced from `data.txt`.
```bash
python rag/query.py
```
Type `exit` or `quit` to terminate the session.

---

## File Overview

*   [data.txt](file:///Users/nishi/Documents/GitHub/langchain-course/rag/data.txt): The source knowledge base file. You can modify or paste your own raw text here.
*   [ingest.py](file:///Users/nishi/Documents/GitHub/langchain-course/rag/ingest.py): Document loading, chunking, and index injection logic.
*   [query.py](file:///Users/nishi/Documents/GitHub/langchain-course/rag/query.py): LCEL chain formulation, retrieval, prompt generation, and Ollama completion.
