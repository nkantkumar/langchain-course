import os
import sys
from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables from .env
load_dotenv()

# Configuration
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"

def format_docs(docs):
    """Helper to join retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)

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

    print("Initializing components...")
    
    # 2. Setup Ollama Embeddings & LLM
    try:
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        llm = ChatOllama(model=LLM_MODEL, temperature=0)
    except Exception as e:
        print(f"Error initializing local Ollama models: {e}", file=sys.stderr)
        print("Please ensure Ollama is running and models are pulled.", file=sys.stderr)
        sys.exit(1)

    # 3. Reference Pinecone Vector Store
    try:
        vectorstore = PineconeVectorStore(
            index_name=index_name,
            embedding=embeddings,
            pinecone_api_key=pinecone_api_key
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    except Exception as e:
        print(f"Error connecting to Pinecone Vector Store: {e}", file=sys.stderr)
        sys.exit(1)

    # 4. Construct LCEL Chain
    # We define a prompt template for context-grounded answering
    template = """You are a helpful assistant answering questions based on the provided context.
If you do not know the answer or if the context does not contain enough information, state that clearly.

Context:
{context}

Question: {question}

Answer:"""
    prompt = ChatPromptTemplate.from_template(template)

    # Building the chain with LCEL:
    # 1. The input (query string) is passed to the retriever to get context and raw documents.
    # 2. The formatting step creates prompt-ready context and passes raw documents forward.
    # 3. We run the prompt + LLM sequence for the answer while returning source documents.
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "source_documents": retriever
        }
        | RunnablePassthrough().assign(
            answer=prompt | llm | StrOutputParser()
        )
    )

    print("\nRAG System Ready! Type your query below. Type 'exit' or 'quit' to end.")
    print("-" * 60)
    
    while True:
        try:
            query = input("\nQuery: ").strip()
            if not query:
                continue
            if query.lower() in ("exit", "quit"):
                print("Exiting RAG system. Goodbye!")
                break
                
            print("Retrieving context from Pinecone and generating answer...\n")
            
            # Run the chain
            response = rag_chain.invoke(query)
            
            # Display source documents retrieved
            print("=== RETRIEVED SOURCE CHUNKS ===")
            source_docs = response.get("source_documents", [])
            if not source_docs:
                print("No relevant chunks found in Pinecone.")
            for idx, doc in enumerate(source_docs, 1):
                source_name = os.path.basename(doc.metadata.get("source", "data.txt"))
                print(f"\nChunk #{idx} (Source: {source_name}):")
                print(f"\"\"\"\n{doc.page_content.strip()}\n\"\"\"")
            print("===============================\n")

            print(f"Response:\n{response.get('answer')}")
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\nExiting RAG system. Goodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred while running the query: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
