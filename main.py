from dotenv import load_dotenv
load_dotenv(override=True)

import os
from langchain_google_genai import ChatGoogleGenerativeAI

def main() -> None:
    # Check if we should hit the Gemini API or use local sample data
    hit_gemini = os.environ.get("HIT_GEMINI", "true").strip().lower() != "false"
    
    prompt = "Explain what LangChain is in two sentences."
    print(f"Prompt: {prompt}")

    if not hit_gemini:
        print("\n[OFFLINE MODE] Reading response from sample_response.txt...")
        try:
            with open("sample_response.txt", "r") as f:
                content = f.read()
            print("\nResponse (Local Sample Data):")
            print(content)
        except FileNotFoundError:
            print("Error: sample_response.txt not found. Please create it in the root directory.")
        return

    # Ensure GOOGLE_API_KEY is configured
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Warning: GOOGLE_API_KEY environment variable not set.")
        print("Please configure it in the .env file in the root directory.")
        return

    print("Initializing Gemini LLM (gemini-3.6-flash) via LangChain...")
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0.7)
    
    try:
        response = llm.invoke(prompt)
        print("\nResponse from Gemini:")
        print(response.content)
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
