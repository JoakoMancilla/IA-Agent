# Roadmap de Evolución para Portafolio — IA-Agent-CLI

Este documento recoge el diagnóstico actual del proyecto desde una perspectiva de ingeniería de IA y define los próximos pasos para llevarlo de un prototipo funcional multi-agente a un proyecto diferencial de portafolio.

---

## 1. Diagnóstico Actual

### Fortalezas ya implementadas
- Orquestación con estado real usando **LangGraph** (Plan → Execute → Synthesize).
- Detalles de ingeniería no triviales: sandbox anti *path traversal* en `file_tools.py`, aislamiento `<data>` contra *prompt injection*, bypass del supervisor cuando responde 1 solo agente, fallback sin Langfuse y contenedorización con Docker + pgvector.

### Brechas que limitan el impacto en portafolio
1. **Herramientas inconexas / de ejercicio:** `promedio_de_notas` no forma parte de un caso de uso cohesivo.
2. **Routing por texto libre:** el supervisor devuelve nombres separados por comas y todos los sub-agentes reciben el mensaje crudo del usuario sin descomposición en sub-tareas.
3. **Flujo estrictamente lineal:** sin paralelismo, sin auto-corrección ante fallos de tools y sin Human-in-the-Loop real.
4. **Streaming simulado y memoria volátil:** el tipeo usa `time.sleep` y `InMemorySaver` pierde el contexto al cerrar la app.
5. **Sin evaluaciones automatizadas ni tests:** en roles de AI Engineering, demostrar cómo se mide y valida el agente marca la diferencia.

---

## 2. Próximos Pasos Priorizados

### Fase 1 — Definir un Dominio Coherente (Reemplazar Tools "de Juguete")

Elegir **una narrativa clara** donde los agentes colaboren para resolver flujos complejos de principio a fin:

| Opción | Perfil objetivo | Agentes y Tools propuestos |
|---|---|---|
| **Opción A: Dev & Codebase Copilot CLI** *(Recomendada)* | Backend / AI Engineer | **Git Agent** (`git_status`, `git_diff`, `git_log`, análisis de cambios) + **File Agent** con búsqueda en código (`search_code`) y edición segura con *preview de diff* + **Web Docs Agent** (búsqueda web real + `fetch_url`) + **RAG** sobre documentación del repo. |
| **Opción B: Research & Data Analyst CLI** | Data / AI Engineer | **Data/SQL Agent** (análisis de CSV/JSON o consultas `SELECT` read-only sobre Postgres) + **Web Research Agent** (búsqueda + extracción multi-URL con citas `[1][2]`) + **Report Agent** (exportar informe en Markdown). |

**Ejemplo de flujo objetivo (Opción A):**
> *"Revisa mis últimos cambios en git, verifica en internet si la nueva versión de LangGraph cambió el método X y propón el parche en `graph_manage.py`"*
> → El supervisor divide la petición en tareas paralelas (`git_agent` + `web_agent`), delega la propuesta de cambio a `file_agent`, muestra el diff en Rich y **pausa el grafo pidiendo aprobación** antes de escribir el archivo.

---

### Fase 2 — Patrones Avanzados en LangGraph

1. **Planificación con Structured Outputs (Pydantic)**
   - Reemplazar la salida en texto plano del supervisor por `model.with_structured_output(ExecutionPlan)`:
     ```python
     class Task(BaseModel):
         agent: Literal["git_agent", "web_agent", "file_agent"]
         instruction: str  # sub-tarea específica para cada agente

     class ExecutionPlan(BaseModel):
         tasks: list[Task]
         parallel: bool
     ```
2. **Human-in-the-Loop (HITL) real con `interrupt()`**
   - Conectar `_pedir_confirmacion` de [`tools/file_tools.py`](../tools/file_tools.py) a `langgraph.types.interrupt()` + `Command(resume=...)` para pausar y aprobar acciones con impacto (escribir archivos, ejecutar comandos).
3. **Ejecución en paralelo (`Send` API)**
   - Ejecutar sub-agentes independientes de forma concurrente (*fan-out / fan-in*) para reducir latencia.
4. **Ciclo de reflexión / auto-corrección**
   - Agregar un nodo verificador o reintento controlado (máx. 2 intentos en el estado) cuando una tool falle o devuelva datos insuficientes.

---

### Fase 3 — Persistencia, Streaming Real y RAG Independiente

1. **Memoria persistente en PostgreSQL (`PostgresSaver`)**
   - Aprovechar el servicio `db` de [`docker-compose.yml`](../docker-compose.yml) y añadir comandos CLI: `/new`, `/sessions`, `/resume <id>`.
   - Compresión automática del historial (*summarization*) al superar un umbral de mensajes/tokens.
2. **Streaming real en Rich**
   - Reemplazar `type_panel` (`time.sleep`) por `grafo.stream(..., stream_mode=["updates", "messages"])` mostrando en vivo qué nodo/tool se ejecuta y los tokens en tiempo real.
3. **Reactivar RAG con búsqueda híbrida y citas**
   - Embeddings sin depender de Gemini (embeddings vía OpenRouter o `fastembed` local).
   - Búsqueda híbrida (`pgvector` + `tsvector` full-text de Postgres) devolviendo citas con archivo y fragmento/página.

---

### Fase 4 — Ingeniería de Producción y Presentación

1. **Suite de Evaluaciones (`evals/`)**
   - Dataset de ~20 casos en JSON midiendo: precisión de routing, invocación correcta de tools, resistencia a *prompt injection* en `<data>` y latencia media.
   - Publicar los resultados en una tabla verificable.
2. **Tests unitarios + CI (GitHub Actions)**
   - Tests deterministas del grafo con `FakeListChatModel` y tests de seguridad del sandbox en `file_tools.py`.
   - Pipeline CI con `pytest` y `ruff`.
3. **Demo visual en el `README.md`**
   - GIF corto (30–45s) mostrando un flujo multi-agente real con streaming y aprobación HITL, acompañado de una sección breve de **Decisiones de Arquitectura y Trade-offs**.

---

## 3. Plan Sugerido en 4 Sprints

| Sprint | Foco | Entregable principal |
|---|---|---|
| **1** | **Structured Output + Nuevo Dominio** | Planificador Pydantic + reemplazo de `math_agent` por `git_agent` (o `data_agent`) y búsqueda web real. |
| **2** | **HITL + Paralelismo + Streaming** | Aprobación con `interrupt()`, fan-out con `Send`, streaming real en Rich. |
| **3** | **Memoria Persistente + RAG Híbrido** | `PostgresSaver` con `/sessions` y `/resume`, más RAG con citas e independiente de Gemini. |
| **4** | **Evals + Tests + Demo** | `evals/` con métricas, `pytest` en GitHub Actions y GIF actualizado en `README.md`. |
