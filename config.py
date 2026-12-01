import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI

# Load environment variables
load_dotenv()

def get_llm(
    temperature=0.7, 
    max_output_tokens=None, 
    top_p=None, 
    top_k=None, 
    frequency_penalty=None, 
    presence_penalty=None,
    stop_sequences=None,
    model_name="gemini-3.5-flash-lite" # note: this lite model may not include temperature and top_p 
):
    """
    Central function to get the LLM instance.
    You can pass any standard generation parameter here.
    """
    
    # Build a dictionary of parameters, ignoring any that are None
    kwargs = {
        "model": model_name,
        "google_api_key": os.getenv("GEMINI_API_KEY"),
        "temperature": temperature,
    }

    # Only add parameters if the user provided them (they are not None)
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens
    if top_p is not None:
        kwargs["top_p"] = top_p
    if top_k is not None:
        kwargs["top_k"] = top_k
    if frequency_penalty is not None:
        kwargs["frequency_penalty"] = frequency_penalty
    if presence_penalty is not None:
        kwargs["presence_penalty"] = presence_penalty
    if stop_sequences is not None:
        kwargs["stop"] = stop_sequences

    # Return the model with all provided settings
    return GoogleGenerativeAI(**kwargs)