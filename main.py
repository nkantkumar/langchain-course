import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

def main() -> None:
    # Load environment variables from .env file
    load_dotenv()
    
    # Ensure GOOGLE_API_KEY is configured
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Warning: GOOGLE_API_KEY environment variable not set.")
        print("Please configure it in the .env file in the root directory.")
        return

    print("Initializing Gemini LLM (gemini-3.6-flash) via LangChain...")
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.7)
    
    prompt = "Explain what LangChain is in two sentences."
    print(f"Prompt: {prompt}")
    
    try:
        response = llm.invoke(prompt)
        print("\nResponse from Gemini:")
        print(response.content)
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
