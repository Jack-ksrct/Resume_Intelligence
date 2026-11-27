"""QLoRA 4-bit NF4 configuration helpers."""
import torch
from transformers import BitsAndBytesConfig

def qlora_config():
    return BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
