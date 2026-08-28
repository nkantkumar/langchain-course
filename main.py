from dotenv import load_dotenv
load_dotenv(override=True)

import os
import json
from pydantic import BaseModel, Field
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent

# Pydantic model for structured weather output
class WeatherResponse(BaseModel):
    city: str = Field(description="The city name")
    temperature: float = Field(description="The temperature value")
    unit: str = Field(description="The temperature unit (Celsius or Fahrenheit)")
    humidity: float = Field(description="The humidity percentage")
    condition: str = Field(description="The weather condition (e.g., cloudy, rainy, sunny)")

# Subclass to support bind_tools and with_structured_output offline
class MockChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self
    
    def with_structured_output(self, schema, **kwargs):
        # Return a pipeline that parses the output to the Pydantic schema
        parser = PydanticOutputParser(pydantic_object=schema)
        return self | parser

def main() -> None:
    # Check if we should hit the Gemini API or use local mock model
    hit_gemini = os.environ.get("HIT_GEMINI", "true").strip().lower() != "false"
    
    prompt = "what is the temprature of mumbai"
    print(f"Prompt: {prompt}")

    if not hit_gemini:
        print("\n[OFFLINE MODE] Initializing Mock LLM (FakeMessagesListChatModel)...")
        # Pre-defined responses for the mock model:
        # 1. Ask the agent to invoke the search tool.
        # 2. Return the text answer.
        # 3. Return the JSON string for the structured output parser.
        responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "duckduckgo_search",
                    "args": {"query": "temperature of mumbai"},
                    "id": "call_mock_1",
                }]
            ),
            AIMessage(
                content="The current temperature in Mumbai is 29°C with scattered clouds and 84% humidity."
            ),
            AIMessage(
                content=json.dumps({
                    "city": "Mumbai",
                    "temperature": 29.0,
                    "unit": "Celsius",
                    "humidity": 84.0,
                    "condition": "scattered clouds"
                })
            )
        ]
        llm = MockChatModel(responses=responses)
    else:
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
        agent_response = agent_executor.invoke({"messages": [("user", prompt)]})
        raw_answer = agent_response["messages"][-1].content
        
        print("\n--- Agent Execution Flow ---")
        for msg in agent_response["messages"]:
            role = "User" if msg.type == "human" else ("Agent" if msg.type == "ai" else "Tool")
            print(f"\n[{role}]:")
            print(msg.content)
            
        print("\n--- Raw Final Answer ---")
        print(raw_answer)
        
        # Now, extract structured output from the raw answer
        print("\nExtracting structured weather information...")
        structured_llm = llm.with_structured_output(WeatherResponse)
        structured_response = structured_llm.invoke(
            f"Extract the weather information from this text. If any values are missing, guess them based on typical values for the city. Text: {raw_answer}"
        )
        
        print("\n--- Pydantic Structured Output ---")
        print(f"Type: {type(structured_response)}")
        print(f"Object: {structured_response}")
        print(f"JSON Output:\n{structured_response.model_dump_json(indent=2)}")
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()

