import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.embeddings import Embeddings
from langchain_postgres.vectorstores import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

EMBEDDING_MODEL = "perplexity/pplx-embed-v1-0.6b"
COLLECTION_NAME = "ia_agent_docs"
EXTENSIONES_PERMITIDAS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".py": TextLoader,
    ".js": TextLoader,
    ".json": TextLoader,
    ".csv": TextLoader,
}
DIRECTORIOS_IGNORADOS = {"node_modules", ".git", ".venv", "venv", "__pycache__", "build", "dist"}

_vector_store = None


class OpenRouterEmbeddings(Embeddings):
    def __init__(self, model: str = EMBEDDING_MODEL):
        self.model = model
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = requests.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model, "input": texts},
            timeout=30,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # ponytail: batching fijo de 32 textos; ajustar si un proveedor impone limite menor
        vectors = []
        for i in range(0, len(texts), 32):
            vectors.extend(self._embed_batch(texts[i : i + 32]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


def conectar_vector_store():
    """Conecta con PostgreSQL + pgvector usando embeddings de OpenRouter."""
    global _vector_store
    database_url = os.getenv("DATABASE_URL")
    if not database_url or not os.getenv("OPENROUTER_API_KEY"):
        return None

    _vector_store = PGVector(
        embeddings=OpenRouterEmbeddings(),
        collection_name=COLLECTION_NAME,
        connection=database_url,
        use_jsonb=True,
    )
    return _vector_store


def get_vector_store():
    return _vector_store or conectar_vector_store()


def _cargar_archivo(ruta_archivo: Path) -> list:
    loader_class = EXTENSIONES_PERMITIDAS.get(ruta_archivo.suffix.lower())
    if not loader_class:
        return []
    return loader_class(str(ruta_archivo)).load()


def indexar_ruta(ruta: Path) -> int:
    """Indexa un archivo o directorio en pgvector y devuelve el numero de fragmentos."""
    store = get_vector_store()
    if store is None:
        raise RuntimeError("Falta DATABASE_URL u OPENROUTER_API_KEY para conectar pgvector.")

    documentos = []
    if ruta.is_file():
        documentos.extend(_cargar_archivo(ruta))
    elif ruta.is_dir():
        for root, dirs, files in os.walk(ruta):
            dirs[:] = [d for d in dirs if d not in DIRECTORIOS_IGNORADOS]
            for file in files:
                documentos.extend(_cargar_archivo(Path(root) / file))
    else:
        raise FileNotFoundError(f"La ruta '{ruta}' no existe.")

    if not documentos:
        return 0

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=150)
    splits = splitter.split_documents(documentos)
    store.add_documents(splits)
    return len(splits)


def inicializar_rag(rutas: list[str]) -> int:
    """Compatibilidad con scripts de indexacion por lotes."""
    return sum(indexar_ruta(Path(r)) for r in rutas)
