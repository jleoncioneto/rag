"""Onda 2 - Leitura dos documentos de docs/ e geração dos chunks."""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import config

SUPPORTED = {".pdf", ".md", ".txt"}


def list_source_files(docs_dir: Path = config.DOCS_DIR) -> list[Path]:
    return sorted(p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)


def load_documents(docs_dir: Path = config.DOCS_DIR) -> list[Document]:
    """Carrega cada arquivo de docs/. PDFs viram um Document por página."""
    pages: list[Document] = []
    for path in list_source_files(docs_dir):
        if path.suffix.lower() == ".pdf":
            loaded = PyPDFLoader(str(path)).load()
        else:
            loaded = TextLoader(str(path), encoding="utf-8").load()
        for doc in loaded:
            doc.metadata["source"] = path.name
            # PyPDFLoader numera as páginas a partir de 0
            doc.metadata["page"] = int(doc.metadata.get("page", 0)) + 1
        pages.extend(loaded)
    return pages


def split_documents(
    pages: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Quebra as páginas em chunks (350 caracteres / overlap 40 por padrão)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        stem = Path(chunk.metadata["source"]).stem.replace(" ", "_")
        chunk.metadata["chunk_id"] = f"{stem}-p{chunk.metadata['page']}-{i:04d}"
        chunk.metadata["chunk_index"] = i
        chunk.metadata["n_chars"] = len(chunk.page_content)
    return chunks
