from ..training.load_model import load_base

def generate(prompt, max_new_tokens=512, model=None, tokenizer=None):
    if model is None: model,tokenizer=load_base(quantized=True)
    messages=[{"role":"system","content":"You are a careful resume intelligence assistant. Use only evidence supplied by the user."},{"role":"user","content":prompt}]
    inputs=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors="pt").to(model.device)
    out=model.generate(inputs,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs.shape[-1]:],skip_special_tokens=True)
