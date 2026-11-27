"""Compare base, adapter and adapter+retrieval on same held-out examples."""
import json
from pathlib import Path
from collections import defaultdict
import random
import argparse
from ..training.load_model import load_base
from ..inference.finetuned_inference import load_finetuned, generate as ft_generate
from .extraction_metrics import field_scores, json_validity_rate
from .bleu import corpus_bleu
from .perplexity import conditional_perplexity
from .bias_evaluation import category_metrics
from ..preprocessing.text_cleaner import clean_text

def main(max_samples=24, max_new_tokens=256):
    test=Path("datasets/final/test.jsonl")
    if not test.exists() or not test.stat().st_size: raise RuntimeError("No preserved held-out test records available")
    # str.splitlines() also treats Unicode separators inside resume text as row
    # boundaries. JSONL records are delimited by physical LF lines only.
    with test.open(encoding="utf-8") as handle:
        rows=[json.loads(line) for line in handle if line.strip()]
    # Attach only unambiguous source categories by exact normalized test-resume text.
    category_sets=defaultdict(set)
    raw_test=Path("datasets/raw/resume_parser/curated/test.jsonl")
    if raw_test.exists():
        for line in raw_test.read_text(encoding="utf-8").splitlines():
            try: source=json.loads(line)
            except Exception: continue
            text=source.get("resume_text",""); category=source.get("category")
            if text and category is not None: category_sets[clean_text(text)].add(str(category))
    for row in rows:
        user=next(m["content"] for m in row["messages"] if m["role"]=="user")
        resume=user.split("RESUME:\n",1)[-1]
        cats=category_sets.get(clean_text(resume),set())
        if len(cats)==1: row["category"]=next(iter(cats))
    # Deterministically stratify the common evaluation subset across available resume categories.
    grouped=defaultdict(list)
    for row in rows: grouped[str(row.get("category","unknown"))].append(row)
    rng=random.Random(42)
    for values in grouped.values(): rng.shuffle(values)
    sampled=[]
    while len(sampled)<max_samples and any(grouped.values()):
        for category in sorted(grouped):
            if grouped[category] and len(sampled)<max_samples: sampled.append(grouped[category].pop())
    rows=sampled
    base,tok=load_base(quantized=True); ft,ftok=load_finetuned()
    results={}
    for name,model,tokenizer in [("base",base,tok),("qlora",ft,ftok)]:
        preds=[]; refs=[]; prompts=[]
        for idx,row in enumerate(rows,1):
            msgs=row["messages"]; user=next(m["content"] for m in msgs if m["role"]=="user"); ref=next(m["content"] for m in msgs if m["role"]=="assistant")
            from ..inference.finetuned_inference import generate
            preds.append(generate(user,model,tokenizer,max_new_tokens=max_new_tokens)); refs.append(ref); prompts.append(user)
            print(f"{name} generation {idx}/{len(rows)}",flush=True)
        results[name]={"metrics":field_scores(preds,refs),"json_validity":json_validity_rate(preds),"bleu":corpus_bleu(preds,refs),"perplexity":conditional_perplexity(model,tokenizer,prompts,refs),"category_fairness":category_metrics(rows,preds,refs),"n":len(rows)}
    # Per-item RAG uses the same held-out resume content as its retrieval corpus.
    from langchain_core.documents import Document
    from ..rag.retriever import answer_question
    from ..rag.embeddings import get_embeddings
    rag_embeddings=get_embeddings()
    rag_preds=[]; rag_refs=[]; rag_prompts=[]
    for idx,row in enumerate(rows,1):
        msgs=row["messages"]; user=next(m["content"] for m in msgs if m["role"]=="user"); ref=next(m["content"] for m in msgs if m["role"]=="assistant")
        # The source resume text is after the final RESUME marker in task prompts.
        doc_text=user.split("RESUME:",1)[-1].strip()
        retrieved=answer_question([Document(page_content=doc_text,metadata={"source":"held-out-test"})],user,ft,ftok,embeddings=rag_embeddings,return_details=True,max_new_tokens=max_new_tokens)
        rag_preds.append(retrieved["answer"]); rag_refs.append(ref); rag_prompts.append(user+"\nRETRIEVED CONTEXT:\n"+retrieved["context"])
        print(f"qlora_rag generation {idx}/{len(rows)}",flush=True)
    results["qlora_rag"]={"metrics":field_scores(rag_preds,rag_refs),"json_validity":json_validity_rate(rag_preds),"bleu":corpus_bleu(rag_preds,rag_refs),"perplexity":conditional_perplexity(ft,ftok,rag_prompts,rag_refs),"category_fairness":category_metrics(rows,rag_preds,rag_refs),"n":len(rows),"retrieval_k":4}
    results["evaluation_config"]={"held_out_test_subset":len(rows),"max_new_tokens":max_new_tokens,"seed":42}
    Path("evaluation_results/metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    import csv
    with open("evaluation_results/comparison.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["system","precision","recall","f1","exact_sample_match","json_validity","bleu","perplexity"])
        for name,r in results.items():
            if name=="evaluation_config": continue
            m=r.get("metrics") or {}; w.writerow([name,m.get("precision"),m.get("recall"),m.get("f1"),m.get("exact_sample_match"),r.get("json_validity"),r.get("bleu"),r.get("perplexity")])
    print(json.dumps(results,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples",type=int,default=8,help="Category-stratified held-out test subset size (default: 8)")
    parser.add_argument("--max-new-tokens",type=int,default=128,help="Maximum generated answer length (default: 128)")
    args=parser.parse_args()
    main(max_samples=args.max_samples,max_new_tokens=args.max_new_tokens)
