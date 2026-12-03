import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

def get_llm(temperature=0.7, max_output_tokens=None, tools=None):
    """Returns the correct LLM based on the ACTIVE_PROVIDER in .env"""
    
    provider = os.getenv("ACTIVE_PROVIDER", "gemini").lower()
    
    if provider == "groq":
        print("--- Using Groq API ---")
        llm = ChatGroq(
            model="openai/gpt-oss-20b", # Groq ka fast model
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature,
            max_tokens=max_output_tokens
        )
    else:
        print("--- Using Gemini API ---")
        llm = ChatGoogleGenerativeAI(
            model="openai/gpt-oss-20b",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=temperature,
            max_output_tokens=max_output_tokens
        )
    
    # Agar tools diye gaye hain, toh unhein bind karo
    if tools:
        return llm.bind_tools(tools)
    
    return llm