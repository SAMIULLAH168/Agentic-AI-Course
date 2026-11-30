from dotenv import load_dotenv
import os
from config import get_llm

load_dotenv()

llm = get_llm()

question = input("Enter you prompt: ")

for chunk in llm.stream(question):
    print(chunk)