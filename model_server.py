"""Local model service for the Streamlit Cloud UI.

Runs only on the laptop, binds to loopback, and is exposed through a Cloudflare
tunnel. Every generation route requires MODEL_API_TOKEN as a bearer token.
"""
import hmac
import os

from dotenv import load_dotenv

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.inference.finetuned_inference import active_adapter_dir, generate, load_finetuned
from src.rag.answer_guard import NOT_FOUND_MESSAGE, guard_answer

load_dotenv()

app = FastAPI(title="Resume Intelligence model service")
MODEL = None
TOKENIZER = None


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = Field(default=512, ge=1, le=1024)
    system_prompt: str = "You are a resume intelligence assistant. Extract only supported facts."
    max_seconds: float | None = Field(default=None, ge=1, le=600)


class AnswerRequest(BaseModel):
    question: str
    resume_text: str
    max_new_tokens: int = Field(default=256, ge=1, le=1024)
    max_seconds: float = Field(default=90, ge=1, le=600)


def authorize(authorization: str | None = Header(default=None)):
    expected = os.environ.get("MODEL_API_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="MODEL_API_TOKEN is not configured")
    if not authorization or not hmac.compare_digest(authorization, f"Bearer {expected}"):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.on_event("startup")
def startup():
    global MODEL, TOKENIZER
    for key in ("MODEL_API_URL", "HF_MODEL_ID"):
        if os.environ.get(key, "").strip():
            print(f"Ignoring {key} on the local model server")
            os.environ[key] = ""
    if not os.environ.get("MODEL_API_TOKEN", "").strip():
        raise RuntimeError("Set MODEL_API_TOKEN before starting the model server")
    MODEL, TOKENIZER = load_finetuned()


@app.get("/health")
def health():
    return {
        "status": "ok" if MODEL is not None else "starting",
        "adapter": active_adapter_dir(),
        "auth_required": True,
    }


@app.post("/generate", dependencies=[Depends(authorize)])
def generate_text(request: GenerateRequest):
    text = generate(
        request.prompt,
        MODEL,
        TOKENIZER,
        max_new_tokens=request.max_new_tokens,
        system_prompt=request.system_prompt,
        max_seconds=request.max_seconds,
    )
    return {"text": text}


@app.post("/answer", dependencies=[Depends(authorize)])
def answer_question(request: AnswerRequest):
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    from src.rag.embeddings import get_embeddings
    from src.rag.text_splitter import split_documents

    resume_text = request.resume_text.strip()
    if not resume_text:
        # FAISS cannot embed an empty document; an empty upload is not a server
        # error and must never produce an answer.
        return {"answer": NOT_FOUND_MESSAGE, "passages": []}
    documents = split_documents(
        [Document(page_content=resume_text, metadata={"source": "uploaded resume"})]
    )
    store = FAISS.from_documents(documents, get_embeddings())
    passages = store.similarity_search(request.question, k=4)
    context = "\n\n".join(item.page_content for item in passages)
    prompt = (
        "Answer only from this retrieved resume evidence. Quote the exact resume "
        "sentence(s) that support the answer. If the fact is absent, reply exactly "
        f"'Not found'.\nQUESTION: {request.question}\nRETRIEVED RESUME TEXT:\n{context}"
    )
    answer = generate(
        prompt,
        MODEL,
        TOKENIZER,
        max_new_tokens=request.max_new_tokens,
        max_seconds=request.max_seconds,
    )
    passage_texts = [item.page_content for item in passages]
    answer = guard_answer(answer, request.question, passage_texts)
    return {"answer": answer, "passages": passage_texts}


if __name__ == "__main__":
    host = os.environ.get("MODEL_SERVER_HOST", "127.0.0.1")
    port = int(os.environ.get("MODEL_SERVER_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
