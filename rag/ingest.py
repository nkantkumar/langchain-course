import os
import sys
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

# Load environment variables from .env
load_dotenv()

# Configuration
EMBEDDING_MODEL = "nomic-embed-text"
DATA_FILE_PATH = os.path.join(os.path.dirname(__file__), "data.txt")

def main():
    # 1. Validate environment variables
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")

    if not pinecone_api_key or pinecone_api_key == "your_pinecone_api_key_here":
        print("Error: PINECONE_API_KEY is not configured in .env file.", file=sys.stderr)
        sys.exit(1)
        
    if not index_name or index_name == "your_pinecone_index_name_here":
        print("Error: PINECONE_INDEX_NAME is not configured in .env file.", file=sys.stderr)
        sys.exit(1)

    print(f"Initializing Pinecone client...")
    pc = Pinecone(api_key=pinecone_api_key)

    # 2. Check and optionally create Pinecone index
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing_indexes:
        print(f"Index '{index_name}' not found. Creating a new one...")
        try:
            pc.create_index(
                name=index_name,
                dimension=768,  # dimension for nomic-embed-text
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            print(f"Successfully created index '{index_name}'!")
        except Exception as e:
            print(f"Error creating index automatically: {e}", file=sys.stderr)
            print("Please ensure your Pinecone index is manually created in the console with dimension 768.", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Using existing Pinecone index '{index_name}'.")

    # 3. Load the document
    if not os.path.exists(DATA_FILE_PATH):
        print(f"Error: Knowledge file not found at {DATA_FILE_PATH}", file=sys.stderr)
        sys.exit(1)
        
    print(f"Loading documents from {DATA_FILE_PATH}...")
    loader = TextLoader(DATA_FILE_PATH)
    documents = loader.load()

    # 4. Split the text into manageable chunks
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)
    print(f"Split source document into {len(docs)} chunks.")

    # 5. Generate embeddings and store in Pinecone
    print(f"Generating embeddings using Ollama model '{EMBEDDING_MODEL}' and uploading to Pinecone...")
    try:
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        
        # Ingest into Pinecone
        vector_store = PineconeVectorStore.from_documents(
            documents=docs,
            embedding=embeddings,
            index_name=index_name,
            pinecone_api_key=pinecone_api_key
        )
        print("Ingestion completed successfully!")
    except Exception as e:
        print(f"Error during ingestion: {e}", file=sys.stderr)
        print("Ensure that Ollama is running and you have run 'ollama pull nomic-embed-text'.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
