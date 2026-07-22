# Ingestion del pipeline: 
# 1. Cargamos el documento
# 2. Lo dividimos en chunks
# 3. Juntamos los chunks
# 4. Mostramos el resultado como vector dentro de PgVector como coleccion
import sys
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings
from src.vectorstore import get_vector_store

LOADERS_BY_EXTENSION = {
    ".txt": TextLoader,
    ".md": TextLoader,
    ".pdf": PyPDFLoader,
}


def _load_single_file(path: Path) -> List[Document]:
    loader_cls = LOADERS_BY_EXTENSION.get(path.suffix.lower())
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {path.suffix} ({path})")
    loader = loader_cls(str(path))
    return loader.load()


def load_documents(source_path: str) -> List[Document]:
    """Loads documents from a single file or every supported file in a directory."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"No such file or directory: {source_path}")

    documents: List[Document] = []

    if path.is_file():
        documents.extend(_load_single_file(path))
    else:
        for ext in LOADERS_BY_EXTENSION:
            loader = DirectoryLoader(
                str(path),
                glob=f"**/*{ext}",
                loader_cls=LOADERS_BY_EXTENSION[ext],
                show_progress=False,
            )
            documents.extend(loader.load())

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


# Pipeline para la ingestion completa
def ingest(source_path: str) -> int:
    print(f"[ingest] Loading documents from: {source_path}")
    raw_docs = load_documents(source_path)
    print(f"[ingest] Loaded {len(raw_docs)} source document(s)")

    chunks = split_documents(raw_docs)
    print(f"[ingest] Split into {len(chunks)} chunk(s) "
          f"(chunk_size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP})")

    if not chunks:
        print("[ingest] Nothing to store — no chunks produced.")
        return 0

    store = get_vector_store()
    ids = store.add_documents(chunks)
    print(f"[ingest] Stored {len(ids)} vector(s) in collection "
          f"'{settings.COLLECTION_NAME}'")
    return len(ids)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m src.ingestion <file_or_directory_path>")
        sys.exit(1)

    ingest(sys.argv[1])
