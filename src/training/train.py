"""Run actual QLoRA SFT; requires CUDA and validated final JSONL files."""
import json, logging, os, time, random, hashlib
from collections import defaultdict
from pathlib import Path
import subprocess
os.environ.setdefault("HF_HOME",str(Path("datasets/cache/hf_home").resolve()))
os.environ.setdefault("HF_DATASETS_CACHE",str(Path("datasets/cache/datasets").resolve()))
import torch, yaml
from datasets import load_dataset
from peft import prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, TrainerCallback
from trl import SFTTrainer, SFTConfig
from .lora_config import get_lora_config
from .load_model import _local_model_path
from ..prompting.extraction_tasks import truncate_resume

class GpuLog(TrainerCallback):
    def on_log(self,args,state,control,logs=None,**kwargs):
        if logs: logging.info("trainer_step=%s metrics=%s",state.global_step,json.dumps(logs,sort_keys=True))
        if torch.cuda.is_available(): logging.info("gpu_mem_allocated_mb=%.1f",torch.cuda.memory_allocated()/1048576)
        try:
            stats=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).strip()
            logging.info("gpu_utilization_percent,memory_used_mb=%s",stats)
        except Exception: logging.info("nvidia-smi telemetry unavailable")

def main(sequence_override=None, config_path="config/training_config.yaml"):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; refusing to claim GPU QLoRA training.")
    config=yaml.safe_load(Path(config_path).read_text())
    logging.basicConfig(filename=config.get("log_file","logs/training.log"),level=logging.INFO,format="%(asctime)s %(message)s")
    if sequence_override is not None: config["max_seq_length"]=sequence_override
    train=Path(config.get("train_file", "datasets/final/train.jsonl"))
    val=Path(config.get("validation_file", "datasets/final/validation.jsonl"))
    if not train.exists() or not val.exists(): raise FileNotFoundError("Run preprocessing first.")
    if train.stat().st_size==0 or val.stat().st_size==0: raise ValueError("Training and validation JSONL must both be non-empty; no fabricated fallback data is allowed.")
    torch.manual_seed(config["seed"]); torch.cuda.reset_peak_memory_stats()
    logging.info("config=%s",json.dumps(config)); logging.info("gpu=%s",torch.cuda.get_device_name(0))
    model_dir=_local_model_path(config["base_model_dir"])
    tok=AutoTokenizer.from_pretrained(model_dir); tok.pad_token=tok.pad_token or tok.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    model=AutoModelForCausalLM.from_pretrained(model_dir,device_map="auto",torch_dtype=torch.float16,quantization_config=quant)
    model.config.use_cache=False; model=prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    ds=load_dataset("json",data_files={"train":str(train),"validation":str(val)})
    def cap_tasks(dataset, cap, split):
        if not cap or "task" not in dataset.column_names: return dataset
        buckets=defaultdict(list)
        for i,task in enumerate(dataset["task"]): buckets[str(task)].append(i)
        chosen=[]
        for task,indices in sorted(buckets.items()):
            task_seed=config["seed"]+int(hashlib.sha256(task.encode()).hexdigest()[:8],16)
            random.Random(task_seed).shuffle(indices)
            chosen.extend(indices[:cap])
        selected=dataset.select(sorted(chosen))
        logging.info("%s deterministic task cap: %s -> %s",split,len(dataset),len(selected))
        return selected
    ds["train"]=cap_tasks(ds["train"],config.get("max_train_examples_per_task"),"train")
    ds["validation"]=cap_tasks(ds["validation"],config.get("max_eval_examples_per_task"),"validation")
    def textify(row):
        messages=[dict(m) for m in row["messages"]]
        user_index=next(i for i,m in enumerate(messages) if m["role"]=="user")
        user=messages[user_index]["content"]
        marker="RESUME:\n"
        if marker in user:
            prefix,resume=user.split(marker,1)
            if config.get("max_resume_tokens"):
                # Fixed, task-independent context budget shared with inference/evaluation.
                # The response must fit in max_seq_length; overlong rows are filtered below.
                resume=truncate_resume(resume,tok,config["max_resume_tokens"])
            else:
                # Legacy behavior. This derived the resume window from the *full* rendered
                # assistant response, which left only ~260 tokens for most resumes.
                fixed=[dict(m) for m in messages]; fixed[user_index]["content"]=prefix+marker
                fixed_len=len(tok.apply_chat_template(fixed,tokenize=True,add_generation_prompt=False))
                room=max(0,config["max_seq_length"]-fixed_len)
                resume_ids=tok(resume,add_special_tokens=False)["input_ids"]
                if len(resume_ids)>room:
                    head=room//2; tail=room-head
                    kept=resume_ids[:head]+(resume_ids[-tail:] if tail else [])
                    resume=tok.decode(kept,skip_special_tokens=True)
            messages[user_index]["content"]=prefix+marker+resume
        rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
        token_count=len(tok(rendered,add_special_tokens=False)["input_ids"])
        return {"text":rendered,"token_count":token_count}
    ds=ds.map(textify,remove_columns=ds["train"].column_names)
    before={split:len(ds[split]) for split in ds}
    ds=ds.filter(lambda row: row["token_count"]<=config["max_seq_length"])
    filtered={split:before[split]-len(ds[split]) for split in ds}
    logging.info("sequence_filter_dropped=%s remaining=%s",filtered,{split:len(ds[split]) for split in ds})
    if len(ds["train"])==0 or len(ds["validation"])==0:
        raise ValueError("Sequence filter removed all examples; increase max_seq_length or reduce max_resume_tokens.")
    ds=ds.remove_columns("token_count")
    # FP16 is still the quantized layer compute dtype. Trainer AMP is disabled because this
    # Windows CUDA/PyTorch build's GradScaler foreach unscale rejects BF16 intermediate gradients.
    logging.info("trainer_amp=off; bnb_compute_dtype=float16")
    args=SFTConfig(output_dir=config["checkpoint_dir"],num_train_epochs=config["epochs"],per_device_train_batch_size=config.get("per_device_train_batch_size",1),per_device_eval_batch_size=config.get("per_device_eval_batch_size",1),gradient_accumulation_steps=config["gradient_accumulation_steps"],learning_rate=config["learning_rate"],warmup_ratio=config["warmup_ratio"],logging_steps=config["logging_steps"],save_strategy=config.get("save_strategy","epoch"),eval_strategy=config.get("evaluation_strategy","epoch"),gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},optim=config.get("optimizer","paged_adamw_8bit"),fp16=False,bf16=False,max_length=config["max_seq_length"],dataset_text_field="text",packing=False,report_to="none",seed=config["seed"],save_total_limit=config.get("save_total_limit",2))
    trainer=SFTTrainer(model=model,args=args,train_dataset=ds["train"],eval_dataset=ds["validation"],processing_class=tok,peft_config=get_lora_config(config),callbacks=[GpuLog()])
    t=time.time()
    try: result=trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint") or None)
    except Exception as exc:
        logging.exception("Training run failed at max_seq_length=%s",config["max_seq_length"])
        if isinstance(exc,torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
            logging.exception("CUDA OOM at max_seq_length=%s",config["max_seq_length"])
            raise torch.cuda.OutOfMemoryError(str(exc)) from exc
        raise
    metrics=trainer.evaluate(); elapsed=time.time()-t
    trainer.save_model(config["output_dir"]); tok.save_pretrained(config["output_dir"])
    record={"gpu":torch.cuda.get_device_name(0),"epochs_completed":config["epochs"],"training_examples":len(ds["train"]),"validation_examples":len(ds["validation"]),"sequence_filter_dropped":filtered,"train_metrics":result.metrics,"validation_metrics":metrics,"elapsed_seconds":elapsed,"peak_vram_mb":torch.cuda.max_memory_allocated()/1048576,"adapter":config["output_dir"],"max_resume_tokens":config.get("max_resume_tokens"),"train_file":str(train),"validation_file":str(val),"hyperparameters":config}
    results_path=Path(config.get("results_path","logs/training_results.json"))
    results_path.parent.mkdir(parents=True,exist_ok=True)
    results_path.write_text(json.dumps(record,indent=2),encoding="utf-8"); logging.info("RESULT %s",json.dumps(record)); print(json.dumps(record,indent=2))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config/training_config.yaml")
    cli=parser.parse_args()
    configured=yaml.safe_load(Path(cli.config).read_text()).get("max_seq_length",512)
    attempts=[]
    for seq in (configured,1024,768,512,384,256):
        if seq not in attempts and seq<=configured: attempts.append(seq)
    for index,seq in enumerate(attempts):
        try:
            main(sequence_override=seq,config_path=cli.config); break
        except torch.cuda.OutOfMemoryError:
            import gc
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            if index==len(attempts)-1: raise
            print(f"CUDA OOM; retrying with max sequence length {attempts[index+1]}")
