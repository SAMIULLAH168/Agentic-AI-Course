from config import get_llm

try:
    max_output_tokens = int(input("Enter maximum tokens: "))
except ValueError:
    print("Error: Please enter a valid number.")
    exit()

llm = get_llm(temperature=0.7, max_output_tokens=max_output_tokens)

question = input("Enter your prompt: ")

response = llm.invoke(question)

print(response)
