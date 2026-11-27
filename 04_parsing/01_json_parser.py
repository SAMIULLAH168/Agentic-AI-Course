import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# 1. API Key load karein
load_dotenv()

# 2. Model initialize karein (Temperature 0 for accurate JSON)
llm = GoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0 
)

# 3. Parser banayein (Ye AI ke text ko JSON mein badlega)
parser = JsonOutputParser()

# 4. Prompt banayein
# Isme hum AI ko saaf bata rahe hain ke sirf JSON de, aur parser ka format follow kare
prompt = PromptTemplate(
    template="""
    Extract the name and age from the text below.
    Return ONLY a valid JSON. Do not write anything else.
    \n{format_instructions}\n
    Text: {text}
    """,
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# 5. Chain banayein (Prompt -> LLM -> Parser)
chain = prompt | llm | parser

# 6. Test text
text_input = "Hello, my name is Sami Ullah and I am 20 years old."

print("Sending request to AI...")
try:
    # Run the chain
    result = chain.invoke({"text": text_input})
    print("\n--- Parsed Output ---")
    print(result)
    print("Type:", type(result)) # Ye check karega ke result JSON hai ya text
except Exception as e:
    print("Error aya:", e)