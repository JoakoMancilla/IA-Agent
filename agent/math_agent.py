from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
import re

from agent import get_prompt
from tools.math_tools import promedio_de_notas

DEFAULT_PROMPT = """
You are a mathematical assistant.

Your job is to solve numerical and mathematical problems.

You may receive questions about:
- averages

Rules:

If a calculation is required:
- compute the result carefully
- show the final result clearly

If a math tool is available, use it when appropriate.

Never guess numbers.

Important:
- Do NOT output internal reasoning.
- Do NOT use <think>.
- Return only the final result and a short explanation.

Always answer in Spanish.
"""


def _get_user_message(state: dict):
    return next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        state["messages"][-1],
    )


def crear_math_agent(model):

    system_prompt = get_prompt("mathAgent", DEFAULT_PROMPT)

    agent = create_agent(
        model=model,
        system_prompt=system_prompt,
        tools=[promedio_de_notas],
    )

    def limpiar_think(texto: str) -> str:
        return re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()

    def math_node(state: dict):
        user_msg = _get_user_message(state)
        response = agent.invoke({"messages": [user_msg]})
        content = limpiar_think(response["messages"][-1].content)
        return {
            "messages": [AIMessage(content=content, name="math_agent")],
            "next": "supervisor"
        }

    return math_node