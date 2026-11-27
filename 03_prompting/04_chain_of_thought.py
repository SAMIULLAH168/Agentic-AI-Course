# Chain-of-Thought (CoT) Prompting is a technique in prompt engineering where a model is guided to solve a problem by breaking it down into intermediate reasoning steps. Instead of directly generating the final answer, the model is prompted to "think aloud" by producing a sequence of logical steps that lead to the solution. This approach mimics human problem-solving and is particularly useful for complex tasks like math problems, logical reasoning, or multi-step decision-making. By explicitly showing the reasoning process, CoT prompting improves the model's accuracy, transparency, and ability to handle challenging problems.

from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Initialize the LLM
llm = GoogleGenerativeAI(
     model="gemini-3.5-flash-lite",
     google_api_key=os.getenv("GEMINI_API_KEY")
     )

# Define the Chain-of-Thought prompt
cot_prompt = """
A farmer has 12 apples. He gives 4 to his friend and buys 10 more. Then he sells half of his apples. How many apples does he have left? Think step by step."
"""

# Invoke the LLM with the Chain-of-Thought prompt
result = llm.invoke(cot_prompt)

# Print the result
print(result)