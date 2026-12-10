# graph/graph_manage.py
from typing import TypedDict, Annotated, List
import operator

from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from agent.guardrails import AgentPolicy
from agent.supervisor import crear_supervisor
from agent.rag_agent import crear_rag_agent
from agent.math_agent import crear_math_agent
from agent.web_agent import crear_web_agent
from agent.file_agent import crear_file_agent


# ─────────────────────────────────────────
# EL ESTADO — el cuaderno compartido
#
# messages : se ACUMULA con operator.add (nunca se sobreescribe)
# next     : el agente que toca ejecutar ahora, o "FINISH"
# plan     : lista completa de agentes decidida por el supervisor
#            ej: ["web_agent", "rag_agent"]
# step     : índice del próximo agente a ejecutar en el plan
#
# IMPORTANTE: plan y step deben estar declarados aquí.
# Si no están en el TypedDict, LangGraph los descarta silenciosamente
# cuando el estado pasa entre nodos — el supervisor los perdería
# en cada vuelta y nunca podría ejecutar el segundo agente.
# ─────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    next: str
    plan: List[str]
    step: int


def crear_grafo(policy: AgentPolicy | None = None):

    model = ChatOpenRouter(
        model="meta/muse-ember-1.1:free",
        temperature=0,
        max_retries=2,
    )

    # Instanciamos los nodos
    supervisor_node = crear_supervisor(model, policy=policy)
    rag_node        = crear_rag_agent(model)
    math_node       = crear_math_agent(model)
    web_node        = crear_web_agent(model)
    file_node       = crear_file_agent(model)

    # Creamos el grafo con nuestro estado
    grafo = StateGraph(AgentState)

    # Registramos los nodos
    grafo.add_node("supervisor", supervisor_node)
    grafo.add_node("rag_agent",  rag_node)
    grafo.add_node("math_agent", math_node)
    grafo.add_node("web_agent",  web_node)
    grafo.add_node("file_agent",  file_node)

    # Edges fijos
    grafo.add_edge(START, "supervisor")
    grafo.add_edge("rag_agent",  "supervisor")
    grafo.add_edge("math_agent", "supervisor")
    grafo.add_edge("web_agent",  "supervisor")
    grafo.add_edge("file_agent", "supervisor")

    # Edge condicional — el supervisor decide a dónde ir según state["next"]
    grafo.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {
            "rag_agent":  "rag_agent",
            "math_agent": "math_agent",
            "web_agent":  "web_agent",
            "file_agent": "file_agent",
            "FINISH":     END,
        }
    )

    memory = InMemorySaver()
    return grafo.compile(checkpointer=memory)