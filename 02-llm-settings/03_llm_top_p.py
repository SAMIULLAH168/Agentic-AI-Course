# Top P - A sampling technique with temperature, called nucleus sampling, where you can control how deterministic the model is. If you are looking for exact and factual answers keep this low. If you are looking for more diverse responses, increase to a higher value. If you use Top P it means that only the tokens comprising the top_p probability mass are considered for responses, so a low top_p value selects the most confident responses. This means that a high top_p value will enable the model to look at more possible words, including less likely ones, leading to more diverse outputs.

# The general recommendation is to alter temperature or Top P but not both.
from config import get_llm

try:
     top_p = float(input("Enter LLM Top_P(0.0 to 1.0): "))
     if not (0.0 <= top_p <= 1.0):
          print("Error: top_p must be between 0.0 to 1.0")
          exit()
except ValueError:
     print("please: enter a valid number")

llm = get_llm(top_p=top_p)

question = input("Enter you prompt: ")

response = llm.invoke(question)

print("Response", response)
