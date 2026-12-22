
import os
import torch
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

DEVICE = torch.device(
    os.environ.get("TEACHING_DEVICE", "cpu")
)

if DEVICE.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

ROOT = Path(__file__).resolve().parent

RUN_ROOT = Path(
    os.environ.get("TEACHING_RUN_DIR", str(ROOT))
).resolve()

# Prevent GPU experiments from overwriting CPU experiments.
if DEVICE.type == "cuda" and RUN_ROOT == ROOT:
    raise RuntimeError("A separate GPU output directory is required.")

RUN_ROOT.mkdir(parents=True, exist_ok=True)

torch.use_deterministic_algorithms(True)

if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


def cpu_state_dict(model):
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }


def runtime_info():
    return {
        "device": str(DEVICE),
        "torch_version": str(torch.__version__),
        "gpu_name": (
            torch.cuda.get_device_name(DEVICE)
            if DEVICE.type == "cuda"
            else None
        ),
        "cuda_version": (
            torch.version.cuda
            if DEVICE.type == "cuda"
            else None
        ),
        "cpu_threads": torch.get_num_threads()
    }
    
