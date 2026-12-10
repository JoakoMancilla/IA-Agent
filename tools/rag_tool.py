from langchain.tools import tool

from agent.guardrails import envolver_datos_externos
from rag.manage_rag import EXTENSIONES_PERMITIDAS, get_vector_store, indexar_ruta
from tool_log import log_tool
from tools.file_tools import _resolver_path


@tool
def indexar_documento(ruta: str) -> str:
    """
    Indexa un archivo o carpeta dentro del workspace en la base vectorial (RAG).
    Parametro: ruta relativa dentro del workspace (ej: "cv.pdf", "apuntes/clase1.txt" o "" para todo el workspace).
    Formatos soportados: .pdf, .txt, .md, .py, .js, .json, .csv.
    """
    log_tool(f"⚙ TOOL: indexar_documento → {ruta or '/'}")

    try:
        destino = _resolver_path(ruta)
    except ValueError as e:
        return str(e)

    if not destino.exists():
        return f"La ruta '{ruta}' no existe dentro del workspace."

    if destino.is_file() and destino.suffix.lower() not in EXTENSIONES_PERMITIDAS:
        soportadas = ", ".join(sorted(EXTENSIONES_PERMITIDAS))
        return f"Formato '{destino.suffix}' no soportado para RAG. Soportados: {soportadas}."

    try:
        chunks = indexar_ruta(destino)
    except Exception as e:
        return f"Error al indexar '{ruta}': {e}"

    if chunks == 0:
        return f"No se encontraron archivos compatibles en '{ruta or '/'}'."

    return f"Indexación completada: {chunks} fragmentos agregados desde '{ruta or '/'}'."


@tool
def consultar_documentos(query: str) -> str:
    """
    Busca información en los documentos indexados en la base vectorial (Postgres + pgvector).
    """
    log_tool("⚙ TOOL: consultar_documentos (Postgres)")

    vector_store = get_vector_store()
    if vector_store is None:
        return "Error: La base vectorial no está conectada."

    retrieved_docs = vector_store.similarity_search(query, k=6)
    if not retrieved_docs:
        return "No encontré información relevante en los documentos indexados."

    partes = []
    for doc in retrieved_docs:
        fuente = doc.metadata.get("source", "Desconocido")
        pagina = doc.metadata.get("page")
        etiqueta = f"{fuente} (pág. {pagina + 1})" if isinstance(pagina, int) else fuente
        partes.append(f"--- Fuente: {etiqueta} ---\n{doc.page_content}")

    return envolver_datos_externos("\n\n".join(partes), origen="rag")
