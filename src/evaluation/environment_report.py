"""Record hardware/runtime facts without assuming CUDA training libraries."""
import json, platform, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
def main():
    result={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"platform":platform.platform(),"python_version":sys.version,"python_executable":sys.executable,"torch_installed":False,"torch_cuda_available":False,"gpu":None,"nvidia_smi":None,"disk_free_bytes_d_project":shutil.disk_usage(Path.cwd()).free}
    try:
        import torch
        result["torch_installed"]=True; result["torch_version"]=torch.__version__; result["torch_cuda_available"]=torch.cuda.is_available()
        if result["torch_cuda_available"]: result["gpu"]=torch.cuda.get_device_name(0); result["gpu_memory_bytes"]=torch.cuda.get_device_properties(0).total_memory
    except Exception as exc: result["torch_import_error"]=f"{type(exc).__name__}: {exc}"
    try: result["nvidia_smi"]=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True,timeout=5).strip()
    except Exception as exc: result["nvidia_smi_error"]=str(exc)
    Path("logs").mkdir(exist_ok=True); Path("logs/environment_report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
