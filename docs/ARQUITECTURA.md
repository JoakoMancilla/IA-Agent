# Arquitectura Técnica — IA-Agent-CLI

## 1. Visión General

**IA-Agent-CLI** es un asistente conversacional multi-agente ejecutable desde terminal y contenedorizado con Docker. Utiliza **LangGraph** para orquestar un agente supervisor con un ciclo **Plan → Execute → Synthesize**, conectado a **OpenRouter** como proveedor de modelos LLM, con observabilidad y gestión de prompts opcional mediante **Langfuse**, y una arquitectura **RAG** sobre **PostgreSQL + pgvector**.

### Stack Tecnológico

| Capa | Tecnología | Archivo principal |
|---|---|---|
| Orquestación | LangGraph (`StateGraph`, `InMemorySaver`) | [`graph/graph_manage.py`](../graph/graph_manage.py) |
| Framework / Tools | LangChain (`create_agent`, `@tool`) | `agent/*.py`, `tools/*.py` |
| Proveedor LLM | OpenRouter (`ChatOpenRouter`, `meta/muse-ember-1.1:free`) | [`graph/graph_manage.py`](../graph/graph_manage.py) |
| RAG / Vector Store | PostgreSQL 16 + `pgvector` + OpenRouter Embeddings (`nvidia/nemotron-3.5-embed-1b:free`) | [`RAG/manage_rag.py`](../RAG/manage_rag.py) |
| Observabilidad / Prompts | Langfuse (opcional, con fallback a prompts locales) | [`agent/__init__.py`](../agent/__init__.py) |
| Interfaz CLI | Rich (TrueColor, spinner en hilo, live panel) | [`main.py`](../main.py) |
| Infraestructura | Docker + Docker Compose | [`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml) |

---

## 2. Flujo del Grafo Multi-Agente

```mermaid
flowchart TD
    U["Usuario (CLI Rich)"] --> S["Supervisor (Plan / Dispatch / Synthesize)"]
    S -->|"plan vacío o FINISH"| D["Respuesta directa"]
    D --> U
    S -->|"step < len(plan)"| R{"Router condicional"}
    R --> M["math_agent (promedio_de_notas)"]
    R --> W["web_agent (fetch_url)"]
    R --> F["file_agent (listar / leer / explorar)"]
    R --> G["rag_agent (indexar / consultar)"]
    M --> S
    W --> S
    F --> S
    G --> S
    S -->|"1 agente: bypass directo"| U
    S -->|"2+ agentes: síntesis con <data>"| U
```

### Estado Compartido (`AgentState`)

Definido en [`graph/graph_manage.py`](../graph/graph_manage.py):

- `messages: Annotated[list[BaseMessage], operator.add]` — historial acumulado de la sesión.
- `next: str` — siguiente nodo a ejecutar o `"FINISH"`.
- `plan: List[str]` — secuencia de agentes planificada por el supervisor (ej. `["web_agent", "math_agent"]`).
- `step: int` — puntero del paso actual dentro de `plan`.

### Ciclo de 3 Fases del Supervisor

Implementado en [`agent/supervisor.py`](../agent/supervisor.py):

1. **Fase 1 — Planificación:** evalúa el último `HumanMessage` y decide qué sub-agentes invocar en orden, o responde directamente si no se necesitan herramientas.
2. **Fase 2 — Despacho:** avanza por `plan[step]` delegando de a un sub-agente por turno y devolviendo el control al supervisor al finalizar cada nodo.
3. **Fase 3 — Síntesis:**
   - **Optimización de latencia/costo:** si solo respondió 1 agente, devuelve su respuesta directamente sin realizar otra llamada al LLM.
   - **Aislamiento de datos:** si participaron varios agentes, encapsula cada salida dentro de `<data>...</data>` e instruye al modelo a tratarla como dato literal para mitigar *prompt injection*.

---

## 3. Agentes y Herramientas

| Agente | Archivo | Tools | Estado | Detalles |
|---|---|---|---|---|
| **Supervisor** | [`agent/supervisor.py`](../agent/supervisor.py) | — | Activo | Planifica, despacha y sintetiza; limpia bloques `<think>`. |
| **Math Agent** | [`agent/math_agent.py`](../agent/math_agent.py) | `promedio_de_notas` ([`tools/math_tools.py`](../tools/math_tools.py)) | Activo | Cálculo de promedios numéricos. |
| **Web Agent** | [`agent/web_agent.py`](../agent/web_agent.py) | `fetch_url` ([`tools/web_tools.py`](../tools/web_tools.py)) | Activo | `requests` + `BeautifulSoup`, texto limpio truncado a 4000 caracteres. |
| **File Agent** | [`agent/file_agent.py`](../agent/file_agent.py) | `listar_archivos`, `leer_archivo`, `explorar_directorio` ([`tools/file_tools.py`](../tools/file_tools.py)) | Activo | Sandbox anti *path traversal*, whitelist de extensiones de texto y hook `_pedir_confirmacion` para HITL. |
| **RAG Agent** | [`agent/rag_agent.py`](../agent/rag_agent.py) | `indexar_documento`, `consultar_documentos` ([`tools/rag_tool.py`](../tools/rag_tool.py)) | Activo | Embeddings vía OpenRouter (`nvidia/nemotron-3.5-embed-1b:free`) sobre `pgvector`; acepta rutas dentro de `workspace/` por chat. |

---

## 4. Prompts, Observabilidad y Memoria

- **Langfuse opcional ([`agent/__init__.py`](../agent/__init__.py)):** `langfuse_enabled()` comprueba si `LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY` están presentes. Si faltan o la API no responde, la app opera con prompts locales de respaldo sin bloquear el inicio.
- **Memoria conversacional:** `InMemorySaver` mantiene el historial en RAM por `thread_id` durante la sesión activa; cada ejecución de [`main.py`](../main.py) inicia un `thread_id` nuevo.
- **Log de herramientas ([`tool_log.py`](../tool_log.py)):** buffer en memoria que registra qué tools se ejecutaron durante el turno para mostrarlas sobre el panel de respuesta.

---

## 5. Ejecución con Docker

Variables requeridas en [`.env.example`](../.env.example).

```powershell
# Construir y levantar servicios en segundo plano
docker compose up -d --build

# Abrir una sesión interactiva limpia del CLI
docker compose run --rm app

# Ejecutar sin levantar PostgreSQL (mientras RAG esté desactivado)
docker compose run --rm --no-deps app
```
