import os
import sys
import asyncio
import warnings
warnings.filterwarnings("ignore")

# Redirect print to devnull to avoid polluting stdio JSON-RPC
import io
_null = open(os.devnull, 'w')

from fastmcp import FastMCP
from utils.shared import load_model, load_pdf_text, split_text, build_index
from utils.prompts import PROMPTS
from config import MODEL_PATH, SERVERS
from agents.base_agent import BaseAgent

DOMAIN = "medical"
mcp = FastMCP(DOMAIN)
agent = None


def initialize_agent():
    global agent
    if agent:
        return agent

    # Temporarily redirect stdout to suppress prints during initialization
    old_stdout = sys.stdout
    sys.stdout = _null
    
    try:
        tokenizer, model = load_model(MODEL_PATH)

        pdf_path = SERVERS[DOMAIN]["pdf"]
        pdf_text = load_pdf_text(str(pdf_path))
        chunks = split_text(pdf_text)
        index, chunks = build_index(chunks)

        agent = BaseAgent(
            model=model,
            tokenizer=tokenizer,
            system_prompt=PROMPTS[DOMAIN],
            index=index,
            chunks=chunks,
            fallback_message="This information is not specified in the medical guidelines."
        )
    finally:
        sys.stdout = old_stdout
    
    return agent


@mcp.tool()
async def medical_chat(question: str) -> str:
    """Answer medical questions based on guidelines"""
    agent_instance = initialize_agent()
    loop = asyncio.get_running_loop()
    
    # Suppress stdout during execution
    old_stdout = sys.stdout
    sys.stdout = _null
    try:
        result = await loop.run_in_executor(None, agent_instance.invoke, question)
        return result
    finally:
        sys.stdout = old_stdout


if __name__ == "__main__":
    mcp.run(transport="stdio")

