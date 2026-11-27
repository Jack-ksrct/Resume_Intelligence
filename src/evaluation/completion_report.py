"""Print factual project execution status from generated artifacts."""
import json, subprocess
from pathlib import Path
def read(path):
    p=Path(path)
    try: return json.loads(p.read_text(encoding="utf-8"))
    except Exception: return None
def main():
    try: gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True,timeout=5).strip()
    except Exception: gpu="unavailable"
    downloads=read("datasets/download_report.json") or {"datasets":{}}
    training=read("logs/training_results.json") or {}
    prep=read("datasets/processed/preprocessing_report.json") or {}
    evaluation=read("evaluation_results/metrics.json") or {}
    job_evaluation=read("evaluation_results/job_matching_metrics.json") or {}
    base=Path("models/base/Qwen2.5-1.5B-Instruct")
    weights=[p for p in base.glob("*.safetensors") if p.stat().st_size>0]
    model_status=str(base) if (base/"config.json").exists() and weights else "download incomplete; weights not verified"
    report={"gpu":gpu,"base_model":model_status,"base_weight_shards_verified":len(weights),"datasets":{k:{"status":v.get("download_status"),"counts":v.get("counts"),"error":v.get("error")} for k,v in downloads.get("datasets",{}).items()},"processed_counts":prep.get("final_counts"),"training_examples":training.get("training_examples"),"validation_examples":training.get("validation_examples"),"epochs_completed":training.get("epochs_completed"),"final_training_loss":training.get("train_metrics",{}).get("train_loss"),"final_validation_loss":training.get("validation_metrics",{}).get("eval_loss"),"elapsed_seconds":training.get("elapsed_seconds"),"peak_vram_mb":training.get("peak_vram_mb"),"adapter":training.get("adapter") if Path(training.get("adapter","__missing__")).exists() else "not trained","model_evaluation":evaluation,"job_matching_evaluation":job_evaluation,"cli":"Use the Python executable documented in README: & $PY -m src.application.main --help"}
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
