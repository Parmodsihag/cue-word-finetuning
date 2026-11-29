# Cell 1 - environment (Kaggle). In the notebook settings choose Accelerator "GPU T4 x2" and Internet "On".
import importlib, importlib.util, os, subprocess, sys

# These must be set before torch starts. The first lets the GPU memory pool give memory back, which full
# fine-tuning needs when it runs close to the limit of the two GPUs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Install only what is missing: re-installing on Kaggle can upgrade packages under the running kernel.
missing = [p for p in ["transformers", "datasets", "peft", "accelerate"] if importlib.util.find_spec(p) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    importlib.invalidate_caches()

import urllib.request
try:
    urllib.request.urlopen("https://huggingface.co", timeout=20)
except Exception as err:
    raise SystemExit(f"No internet access ({err}). Turn Internet on in the notebook settings, then run this cell again.")

# peft refuses to add adapters next to a torchao that is too old for it (this happened on Colab).
# Nothing in this notebook uses torchao, so it is removed only if peft objects to it.
try:
    from peft.import_utils import is_torchao_available
    is_torchao_available()
except ImportError as err:
    print("removing torchao:", err)
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    importlib.invalidate_caches()

import torch, transformers, peft, datasets, accelerate
assert torch.cuda.is_available(), "No GPU: choose Accelerator 'GPU T4 x2' in the notebook settings, then run again"
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name}, {props.total_memory / 2**30:.0f} GB")
if torch.cuda.device_count() < 2:
    print("Only one GPU. The LoRA runs work on one GPU, but full fine-tuning needs two: "
          "choose Accelerator 'GPU T4 x2' and restart, or the full fine-tuning runs are left out.")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| datasets", datasets.__version__, "| accelerate", accelerate.__version__)
