from config import get_llm

llm = get_llm(temperature=0.7)

userQuery = input("Enter your asking text here.... ")

result = llm.invoke(userQuery)
print(result)