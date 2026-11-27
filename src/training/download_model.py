"""Download and verify the exact base model without merging or overwriting an adapter."""
from pathlib import Path
from datetime import datetime, timezone
import json
from huggingface_hub import snapshot_download, HfApi
MODEL="Qwen/Qwen2.5-1.5B-Instruct"; DEST=Path("models/base/Qwen2.5-1.5B-Instruct")
def main():
    info=HfApi().model_info(MODEL,files_metadata=True)
    snapshot_download(MODEL,revision=info.sha,local_dir=str(DEST))
    required=("config.json","tokenizer_config.json","tokenizer.json")
    missing=[name for name in required if not (DEST/name).exists()]
    weights=list(DEST.glob("*.safetensors"))+list(DEST.glob("*.safetensors.index.json"))
    if missing or not weights: raise RuntimeError(f"Model verification failed; missing={missing}, weights={len(weights)}")
    card=info.card_data or {}
    if hasattr(card,"to_dict"): card=card.to_dict()
    metadata={"model_id":MODEL,"revision":info.sha,"license":card.get("license"),"source_url":f"https://huggingface.co/{MODEL}","downloaded_at_utc":datetime.now(timezone.utc).isoformat(),"weight_files":[{"name":p.name,"bytes":p.stat().st_size} for p in weights]}
    (DEST/"model_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Verified {MODEL} at {DEST}; revision={info.sha}; weight files={len(weights)}")
if __name__=="__main__": main()
