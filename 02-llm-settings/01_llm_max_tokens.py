from config import get_llm
from dotenv import load_dotenv
import os

load_dotenv()

max_output_tokens = int(input("Enter maximum tokens:"))

llm = get_llm(temperature=0.7, max_output_tokens=max_output_tokens)

question = input("Enter your prompt: ")

response = llm.invoke(question)

print(response)
