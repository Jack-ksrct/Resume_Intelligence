from pathlib import Path
from langchain_community.vectorstores import FAISS
from .embeddings import get_embeddings
from .text_splitter import split_documents
def build_index(docs, index_dir="models/resume_faiss", embeddings=None):
    chunks=split_documents(docs)
    if not chunks: raise ValueError("No resume text to index")
    store=FAISS.from_documents(chunks,embeddings if embeddings is not None else get_embeddings()); store.save_local(index_dir); return store
def load_index(index_dir="models/resume_faiss"):
    try:
        return FAISS.load_local(index_dir,get_embeddings())
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load the FAISS index at {index_dir!r} without unsafe pickle "
            "deserialization. Rebuild the index with build_index(...) and save it again."
        ) from exc
