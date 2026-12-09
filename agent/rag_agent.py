from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
import re

from agent import get_prompt
from tools.rag_tool import consultar_documentos

DEFAULT_PROMPT = """
You are an AI assistant that answers questions using local documents.

You have access to the tool:

consultar_documentos
- searches a vector database of the user's personal documents
- includes CV, certificates, PDFs, and notes

IMPORTANT RULES:

If the user asks about:
- certificates
- CV
- personal documents
- courses
- studies

You MUST call the tool consultar_documentos before answering.

Never say you cannot access documents.

Always attempt to search the documents first.

After receiving the results, summarize the information clearly.

Answer in Spanish.
"""


def _get_user_message(state: dict):
    return next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        state["messages"][-1],
    )


def crear_rag_agent(model):

    system_prompt = get_prompt("ragAgent", DEFAULT_PROMPT)

    agent = create_agent(
        model=model,
        system_prompt=system_prompt,
        tools=[consultar_documentos],
    )

    def limpiar_think(texto: str) -> str:
        return re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()

    def rag_node(state: dict):
        user_msg = _get_user_message(state)
        response = agent.invoke({"messages": [user_msg]})
        content = limpiar_think(response["messages"][-1].content)
        return {
            "messages": [AIMessage(content=content, name="rag_agent")],
            "next": "supervisor"
        }

    return rag_node