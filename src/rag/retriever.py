from .vector_store import build_index
def answer_question(docs, question, model, tokenizer, k=4, embeddings=None, return_details=False, max_new_tokens=512):
    store=build_index(docs,embeddings=embeddings); snippets=store.similarity_search(question,k=k)
    context="\n\n".join(d.page_content for d in snippets)
    from ..inference.finetuned_inference import generate
    prompt=f"Answer only from the retrieved evidence. If absent, say not found. Cite short evidence.\nQUESTION: {question}\nRETRIEVED RESUME TEXT:\n{context}"
    answer=generate(prompt,model=model,tokenizer=tokenizer,max_new_tokens=max_new_tokens)
    return {"answer":answer,"context":context} if return_details else answer
