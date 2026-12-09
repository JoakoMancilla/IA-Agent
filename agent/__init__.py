import os

_langfuse = None


def langfuse_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def get_prompt(name: str, fallback: str) -> str:
    global _langfuse
    if not langfuse_enabled():
        return fallback
    try:
        if _langfuse is None:
            from langfuse import Langfuse
            _langfuse = Langfuse()
        return _langfuse.get_prompt(name).compile() or fallback
    except Exception as e:
        print(f"[langfuse] No se pudo cargar '{name}' ({e}); usando prompt local.")
        return fallback
