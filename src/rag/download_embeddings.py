"""Download the small local Hugging Face embedding model used by FAISS RAG."""
from pathlib import Path
from huggingface_hub import snapshot_download
MODEL="sentence-transformers/all-MiniLM-L6-v2"; DEST=Path("models/embeddings/all-MiniLM-L6-v2")
# Recorded from https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2 on 2026-11-27.
REVISION="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
def main():
    snapshot_download(MODEL,local_dir=str(DEST),revision=REVISION)
    if not (DEST/"config.json").exists() or not any(p.stat().st_size for p in DEST.glob("*.safetensors")):
        raise RuntimeError("Embedding model config or weight verification failed")
    print(f"Verified local embeddings {MODEL} at {DEST} (revision {REVISION})")
if __name__=="__main__": main()
