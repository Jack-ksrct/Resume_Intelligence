from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path
MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
def get_embeddings():
    local=Path("models/embeddings/all-MiniLM-L6-v2")
    model_name=str(local) if (local/"config.json").exists() else MODEL_ID
    return HuggingFaceEmbeddings(model_name=model_name,model_kwargs={"device":"cpu"},encode_kwargs={"normalize_embeddings":True})
