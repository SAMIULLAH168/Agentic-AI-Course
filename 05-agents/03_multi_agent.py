import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ddgs import DDGS
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from config import get_llm

# --- TOOL FOR THE RESEARCHER ---
@tool
def search_web(query: str) -> str:
    """Search the internet for current information."""
    print(f"  [Researcher is searching]: {query}")
    try:
        results = DDGS().text(query, max_results=1)
        if not results:
            return "No results found."
        return "\n".join(f"- {r['title']}: {r['body']} ({r['href']})" for r in results)
    except Exception as e:
        return f"Search error: {e}"

# --- AGENT 1: RESEARCHER ---
# Config se model laya gaya hai aur usme search tool bind kiya gaya hai
researcher_llm = get_llm(temperature=0, tools=[search_web])
researcher_prompt = "You are a researcher. Your job is to search the web and provide raw facts and data. Do not write long paragraphs, just give bullet points and links."

# --- AGENT 2: WRITER ---
# Config se simple model laya gaya hai (bina tools ke)
writer_llm = get_llm(temperature=0)
writer_prompt = "You are a professional writer. You will receive raw data from a researcher. Your job is to write a clear, well-structured, and engaging final answer based on that data."

# --- THE MANAGER (ORCHESTRATOR) ---
def run_team(user_question):
    print(f"\n[Manager]: I received the question: '{user_question}'")
    print("[Manager]: Sending it to the Researcher...")
    
    # Step 1: Researcher gets the data
    research_messages = [
        HumanMessage(content=f"{researcher_prompt}\n\nQuestion: {user_question}")
    ]
    research_response = researcher_llm.invoke(research_messages)
    
    # If researcher decides to search, we handle it
    if research_response.tool_calls:
        for call in research_response.tool_calls:
            result = search_web.invoke(call["args"])
            research_messages.append(research_response)
            research_messages.append(HumanMessage(content=f"Tool result: {result}"))
            research_final = researcher_llm.invoke(research_messages)
            raw_data = research_final.content
    else:
        raw_data = research_response.content
        
    print(f"\n[Researcher]: I found the following data:\n{raw_data}\n")
    print("[Manager]: Sending the data to the Writer...")
    
    # Step 2: Writer writes the final answer
    writer_messages = [
        HumanMessage(content=f"{writer_prompt}\n\nHere is the raw data from the researcher:\n{raw_data}\n\nPlease write the final answer to the user's question: {user_question}")
    ]
    writer_response = writer_llm.invoke(writer_messages)
    
    print("\n--- FINAL ANSWER FROM THE TEAM ---")
    print(writer_response.content)

# --- RUNNING THE SYSTEM ---
if __name__ == "__main__":
    print("Multi-Agent Team Ready. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if q:
            try:
                run_team(q)
            except Exception as e:
                print("\nError:", e)