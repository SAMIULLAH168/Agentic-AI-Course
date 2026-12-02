import os
from dotenv import load_dotenv
from ddgs import DDGS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage

load_dotenv()

# Line 10 aur 11 ko aise change karein
MODEL = "gemini-3.8-flash"
BACKUP_MODEL = "gemini-3.5-flash"


@tool
def search_web(query: str) -> str:
    """Search the internet for current information."""
    print(f"  [searching] {query}")
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No results found."
        return "\n".join(f"- {r['title']}: {r['body']} ({r['href']})" for r in results)
    except Exception as e:
        return f"Search error: {e}"


tools = {"search_web": search_web}

main_llm = ChatGoogleGenerativeAI(
    model=MODEL,
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
    max_retries=3,
)

backup_llm = ChatGoogleGenerativeAI(
    model=BACKUP_MODEL,
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
    max_retries=3,
)

# Bind tools to each model first, then add the fallback
llm_with_tools = main_llm.bind_tools([search_web]).with_fallbacks(
    [backup_llm.bind_tools([search_web])]
)


def get_text(content):
    # Gemini sometimes returns a list of parts instead of a plain string
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content


def ask(question: str) -> str:
    messages = [
        SystemMessage(content="You are a helpful assistant. Use search_web for anything recent or that you are unsure about. Answer clearly and mention sources."),
        HumanMessage(content=question),
    ]
    response = llm_with_tools.invoke(messages)

    # Keep going while the AI keeps asking for searches (max 5 rounds)
    for _ in range(5):
        if not response.tool_calls:
            break
        messages.append(response)
        for call in response.tool_calls:
            result = tools[call["name"]].invoke(call["args"])
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
        response = llm_with_tools.invoke(messages)

    return get_text(response.content)


if __name__ == "__main__":
    print("Search agent ready. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if q:
            try:
                print("\nAnswer:", ask(q))
            except Exception as e:
                print("\nError:", e)