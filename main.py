from dotenv import load_dotenv
load_dotenv()

import os
from os import system
import threading

from langchain_core.messages import HumanMessage

from rich.console import Console
from rich.text import Text
from rich.panel import Panel
from rich.align import Align
from rich.rule import Rule
from rich.padding import Padding
from rich.console import Group
from rich.live import Live

import time
import uuid

from agent import langfuse_enabled
from graph.graph_manage import crear_grafo
from tool_log import flush_tools

console = Console()

COLOR_FADE = "#ddd6fe"
COLOR_SOFT = "#c4b5fd"
COLOR_MAIN = "#601EF8"
COLOR_BG   = "#f6f5fd"
COLOR_DIM  = "#6d6a85"


langfuse_client = None
callbacks = []
if langfuse_enabled():
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler
    callbacks = [CallbackHandler()]
    langfuse_client = get_client()

grafo = crear_grafo()

thread_id = str(uuid.uuid4())

config = {
    "configurable": {"thread_id": thread_id},
    "recursion_limit": 8,
    "callbacks": callbacks,
    "metadata": {"langfuse_session_id": thread_id} if langfuse_client else {},
}

system("cls" if os.name == "nt" else "clear")

# LOGO
header_title = Group(
    Align.center(Text("    ▄▄▄▄", style="#6F2EE7")),
    Align.center(Text("    ████", style="#6C28F7")),
    Align.center(Text("████    ", style="#601EF8")),
    Align.center(Text("████▆▆▆▆", style="#5B1AF8")),
    Align.center(Text("████████", style="#5313F8")),
    Align.center(Text("▀▀▀▀▀▀▀▀", style="#4A0BF8")),

    Text(""),

    Align.center(
        Text.assemble(
            ("Powered by: ", "#f6f5fd"),
            ("OpenRouter", f"bold {COLOR_SOFT}"),
            (" ⤮", COLOR_MAIN),
        )
    ),

    Align.center(Text("By JoakoMancillaDev", style="dim")),
)

# HEADER
console.print(
    Panel(
        Align.center(header_title),
        title="[bold #f6f5fd]IA-Agent[/bold #f6f5fd]",
        title_align="left",
        border_style=COLOR_SOFT,
        padding=(0, 0),
        width=48,
    )
)

console.print()
console.print(Text("▹ Escribe tu pregunta y presiona enter", style="dim"))
console.print(Text("▹ exit / q para salir", style="dim"))
console.print(Rule(style=COLOR_FADE))
console.print()


# Funcion para tipeo — ahora recibe los tool logs opcionales
def type_panel(text, speed=0.01, tool_logs=None):
    output = ""

    # Construye el encabezado de tools (se muestra fijo, no se tipea)
    def build_panel(content):
        body_parts = []

        if tool_logs:
            for msg in tool_logs:
                t = Text()
                t.append(msg, style=f"dim {COLOR_SOFT}")
                body_parts.append(t)
            body_parts.append(Text(""))  # separador

        body_parts.append(Text(content))

        return Panel(
            Padding(Group(*body_parts), (0, 1)),
            title="[bold white]IA-Agent[/bold white]",
            border_style=COLOR_SOFT,
            padding=(1, 2),
        )

    with Live(refresh_per_second=30) as live:
        for char in text:
            output += char
            live.update(build_panel(output))
            time.sleep(speed)


# Spinner mientras el agente piensa
def thinking_spinner(done_event):
    thinking_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    idx = 0
    with Live(refresh_per_second=15) as live:
        while not done_event.is_set():
            live.update(
                Text.assemble(
                    (f" {thinking_frames[idx % len(thinking_frames)]} ", f"bold {COLOR_MAIN}"),
                    ("pensando...", f"dim {COLOR_DIM}"),
                )
            )
            time.sleep(0.08)
            idx += 1
        live.update(Text(""))


# MAIN
while True:
    try:
        pregunta = console.input(
            f"[bold white]You[/bold white] [bold {COLOR_MAIN}]›[/bold {COLOR_MAIN}] "
        )
        print(" ")
        if pregunta.lower() in ["exit", "q"]:
            if langfuse_client:
                langfuse_client.flush()
            system("cls" if os.name == "nt" else "clear")
            console.print()
            console.print(
                Panel(
                    Group(
                        Align.center(Text("◈", style=f"bold {COLOR_MAIN}")),
                        Text(""),
                        Align.center(Text("Cerrando agente...", style=f"bold {COLOR_BG}")),
                        Text(""),
                        Align.center(Text("Hasta pronto", style=f"dim {COLOR_DIM}")),
                    ),
                    border_style="#E1452B",
                    padding=(1, 2),
                    width=48,
                )
            )
            time.sleep(1.5)
            system("cls" if os.name == "nt" else "clear")
            break

        # Invoke con spinner en hilo separado
        state = {"resultado": None, "error": None}
        done  = threading.Event()

        def invoke():
            try:
                state["resultado"] = grafo.invoke(
                    {"messages": [HumanMessage(content=pregunta)]},
                    config=config,
                )
            except Exception as exc:
                state["error"] = exc
            finally:
                done.set()

        t = threading.Thread(target=invoke, daemon=True)
        t.start()
        thinking_spinner(done)

        # Recoge los mensajes de tools acumulados (también limpia en caso de error)
        tool_logs = flush_tools()

        if state["error"] is not None:
            raise state["error"]

        respuesta = state["resultado"]["messages"][-1].content
        type_panel(respuesta, 0.008, tool_logs=tool_logs)

        console.print()

    except Exception as e:
        err_name = type(e).__name__
        err_text = f"{err_name}: {e}".lower()

        if any(k in err_text for k in ("toomanyrequests", "429", "rate limit", "resource_exhausted")):
            msg = "Límite de peticiones alcanzado (429) en OpenRouter. Espera unos segundos e intenta de nuevo."
        elif any(k in err_text for k in ("unauthorized", "401", "402", "insufficient credits", "api key")):
            msg = "Error de autenticación o créditos con OpenRouter. Revisa tu OPENROUTER_API_KEY en .env."
        elif any(k in err_text for k in ("timeout", "connection", "network")):
            msg = "Error de conexión o timeout con el proveedor. Intenta nuevamente."
        else:
            msg = f"{err_name}: {str(e).splitlines()[0]}"

        console.print(
            Panel(
                Text(f"✘  {msg}", style="bold red"),
                title="[bold red]Error[/bold red]",
                border_style="#E1452B",
                padding=(0, 2),
            )
        )
        console.print()