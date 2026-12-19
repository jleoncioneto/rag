"""Configuração central do RAG da Xperiun.

Os valores de chunking, embedding, top-K e modelo vêm do SPEC.md e podem ser
sobrescritos pelo .env (veja .env.example).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


# Chaves de API (preenchidas no .env)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Onda 2 - Chunking e embeddings
DOCS_DIR = ROOT_DIR / os.getenv("DOCS_DIR", "docs")
CHUNK_SIZE = _int("CHUNK_SIZE", 350)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 40)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Onda 4 - Busca semântica (Chroma em memória)
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "xperiun_docs")
TOP_K = _int("TOP_K", 3)

# Onda 5 - Geração com Claude
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_MAX_TOKENS = _int("CLAUDE_MAX_TOKENS", 16000)
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")
