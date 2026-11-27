"""Load the downloaded base model and run a short generation before training."""
import json
from pathlib import Path
from .load_model import load_base
def main():
    model,tok=load_base(quantized=True)
    messages=[{"role":"user","content":"Return JSON listing the skill Python from this evidence: 'Used Python for scripting.'"}]
    inputs=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_tensors="pt").to(model.device)
    output=model.generate(inputs,max_new_tokens=80,do_sample=False)
    text=tok.decode(output[0][inputs.shape[-1]:],skip_special_tokens=True)
    print(text)
    Path("logs").mkdir(exist_ok=True)
    Path("logs/base_model_smoke_test.json").write_text(json.dumps({"model":"Qwen/Qwen2.5-1.5B-Instruct","test":"explicitly supplied Python skill evidence","output":text},indent=2),encoding="utf-8")
if __name__=="__main__": main()
