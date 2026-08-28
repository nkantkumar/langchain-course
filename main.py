from dotenv import load_dotenv
load_dotenv(override=True)

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent

def main() -> None:
    # Check if we should hit the Gemini API or use local sample data
    hit_gemini = os.environ.get("HIT_GEMINI", "true").strip().lower() != "false"
    
    prompt = "what is the temprature of mumbai"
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
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)
    
    print("Initializing DuckDuckGo Search Tool...")
    search_tool = DuckDuckGoSearchRun()
    tools = [search_tool]
    
    print("Creating ReAct Search Agent...")
    agent_executor = create_react_agent(llm, tools)
    
    try:
        print("Invoking Agent...")
        response = agent_executor.invoke({"messages": [("user", prompt)]})
        
        print("\n--- Agent Execution Flow ---")
        for msg in response["messages"]:
            role = "User" if msg.type == "human" else ("Agent" if msg.type == "ai" else "Tool")
            print(f"\n[{role}]:")
            print(msg.content)
            
        print("\n--- Final Answer ---")
        print(response["messages"][-1].content)
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()

