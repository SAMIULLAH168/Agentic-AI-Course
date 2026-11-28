from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, set_tracing_disabled
from dotenv import load_dotenv
import os

load_dotenv()
set_tracing_disabled(True)  # Disable openai tracig(prevents warning)

gemini_api_key = os.getenv("GEMINI_API_KEY")

# pointing the openai client to google api
client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

agent = Agent(
    name='Assistant',
    instructions='You are a helpful assistant.',
    model=OpenAIChatCompletionsModel(model='gemini-3.5-flash-lite',openai_client=client)
)

query = input("Enter the query: ")

# run the agent

result = Runner.run_sync(agent, query)
print(result.final_output)