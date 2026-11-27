import math, torch
def perplexity(model, tokenizer, texts, max_items=200):
    losses=[]
    for text in texts[:max_items]:
        x=tokenizer(text,return_tensors="pt",truncation=True,max_length=512).input_ids.to(model.device)
        if x.shape[1]<2: continue
        with torch.no_grad(): losses.append(float(model(input_ids=x,labels=x).loss))
    return math.exp(sum(losses)/len(losses)) if losses else None

def conditional_perplexity(model, tokenizer, prompts, references, max_length=1024):
    """Score reference response tokens only, conditioned on each supplied prompt/context."""
    losses=[]
    for prompt,reference in zip(prompts,references):
        prefix=tokenizer.apply_chat_template([{"role":"system","content":"You are a resume intelligence assistant. Use only supported evidence."},{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True)
        target=tokenizer(reference,add_special_tokens=False)["input_ids"]+[tokenizer.eos_token_id]
        if len(target)>=max_length: continue
        if len(prefix)+len(target)>max_length:
            prefix=prefix[-(max_length-len(target)):]
        ids=torch.tensor([prefix+target],dtype=torch.long,device=model.device)
        labels=ids.clone(); labels[:,:len(prefix)]=-100
        with torch.no_grad(): loss=model(input_ids=ids,labels=labels).loss
        if torch.isfinite(loss): losses.append(float(loss))
    return math.exp(sum(losses)/len(losses)) if losses else None
