# Cell 1 - environment, the paper's data and its scoring code (Kaggle). Experiment 11 (the same as experiment 10's).
# Notebook settings: Accelerator "GPU T4 x2", Internet "On". Gated models (Llama 3.2, Llama Guard 3): the Hugging Face
# token in the environment variable HF_TOKEN. Jobs pushed by tools/kaggle/conductor.py get it from a first cell that
# reads the account's private dataset cue-hf-token (Kaggle secrets do not reach notebooks pushed through the API); a
# notebook run by hand can use a Kaggle secret named HF_TOKEN (Add-ons > Secrets) instead.
import importlib, importlib.metadata, importlib.util, json, os, subprocess, sys, tarfile, urllib.request, zipfile
from pathlib import Path

# Must be set before torch starts: lets the GPU memory pool give memory back (full fine-tuning runs close to the limit).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Install only what is missing: re-installing on Kaggle can upgrade packages under the running kernel.
_packages = [("transformers", "transformers"), ("datasets", "datasets"), ("accelerate", "accelerate"),
             ("gdown", "gdown"), ("langdetect", "langdetect"), ("requests", "requests")]
missing = [pip for module, pip in _packages if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    importlib.invalidate_caches()
# Granite 4 needs transformers 4.56 or newer (Gemma 3: 4.50); Kaggle had 5.16 on 2026-11-04. Checked before the import.
_tf = tuple(int(x) for x in importlib.metadata.version("transformers").split(".")[:2])
if _tf < (4, 56):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.56", "accelerate"])
    importlib.invalidate_caches()

# The Hugging Face token for gated models: the environment variable HF_TOKEN first (set by the conductor's first cell),
# else the Kaggle secret HF_TOKEN. It is never printed.
if os.environ.get("HF_TOKEN"):
    print("Hugging Face token: from the environment variable HF_TOKEN")
else:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        print("Hugging Face token: read from the Kaggle secret HF_TOKEN")
    except Exception:
        print("no Kaggle secret HF_TOKEN: only models that are not gated can be downloaded (Granite, OLMo, Qwen)")

try:
    urllib.request.urlopen("https://huggingface.co", timeout=20)
except Exception as err:
    raise SystemExit(f"No internet access ({err}). Turn Internet on in the notebook settings, then run this cell again.")

# ---- Data of Chen et al. (ICML 2026), "Retaining by Doing": one Google Drive file linked from their GitHub README ----
DATA_FILE_ID = "1IBhBH5TdVp1gxeg3BT8kgZ1j8PyCGI1l"
DATA_PAGE    = f"https://drive.google.com/file/d/{DATA_FILE_ID}/view"
CODE_COMMIT  = "12285410bf90f68cf88a090bff61da97455485f2"   # github.com/princeton-pli/retaining-by-doing, pinned
WORK = Path("/tmp/rbd")                                      # outside /kaggle/working, so it is not saved as output
NEEDED = ["sft/countdown.jsonl", "sft/ifeval.jsonl", "sft/mmlu.jsonl", "eval/countdown.jsonl", "eval/mmlu.jsonl",
          "eval/ifeval.jsonl", "eval/math.jsonl", "eval/wildjailbreak.jsonl", "eval/wildguardtest.jsonl"]


def find_data_root(base):
    """The folder that holds sft/ and eval/ with every file this experiment needs, searched below `base`."""
    base = Path(base)
    if not base.exists():
        return None
    for path in base.rglob("countdown.jsonl"):
        root = path.parent.parent
        if path.parent.name == "sft" and all((root / name).exists() for name in NEEDED):
            return root
    return None


def is_archive(path):
    return path.exists() and (zipfile.is_zipfile(path) or tarfile.is_tarfile(path))


def drive_download(file_id, out):
    """gdown first; if that fails, Google's direct download address, which skips the virus-scan page."""
    try:
        import gdown
        gdown.download(id=file_id, output=str(out), quiet=False)
    except Exception as err:
        print("gdown failed:", repr(err))
    if is_archive(out):
        return
    import requests
    print("trying Google's direct download address")
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(out, "wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)


def extract(archive, dest):
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            try:
                t.extractall(dest, filter="data")
            except TypeError:   # Python without extraction filters
                t.extractall(dest)


# A copy added to the notebook by hand (Add Input) is used if there is one, then an earlier download, then Google Drive.
DATA_ROOT = find_data_root("/kaggle/input") or find_data_root(WORK / "data")
if DATA_ROOT is None:
    WORK.mkdir(parents=True, exist_ok=True)
    archive = WORK / "rbd_data.download"
    print("downloading the paper's data from Google Drive")
    drive_download(DATA_FILE_ID, archive)
    if not is_archive(archive):
        raise SystemExit("Google Drive did not send the data file (it limits downloads of popular files). "
                         f"Download it by hand from {DATA_PAGE}, add it to this notebook with Add Input > Upload, "
                         "then run this cell again: it finds the files under /kaggle/input by itself.")
    print(f"downloaded {archive.stat().st_size / 2**20:,.0f} MB, extracting")
    extract(archive, WORK / "data")
    archive.unlink()
    DATA_ROOT = find_data_root(WORK / "data")
if DATA_ROOT is None:
    raise SystemExit(f"The data file does not contain all of {NEEDED}. Look at {WORK / 'data'} and tell me what is there.")
print("data folder:", DATA_ROOT)
for name in NEEDED:
    with open(DATA_ROOT / name, encoding="utf-8") as f:
        print(f"  {name}: {sum(1 for line in f if line.strip()):,} lines")

# ---- Their scoring code: the 25 instruction-following checks and the MATH answer normalisation ----
CODE_ZIP = WORK / f"code_{CODE_COMMIT[:7]}.zip"
CODE_DIR = WORK / f"code_{CODE_COMMIT[:7]}"
if not CODE_DIR.exists():
    WORK.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"https://codeload.github.com/princeton-pli/retaining-by-doing/zip/{CODE_COMMIT}", CODE_ZIP)
    extract(CODE_ZIP, CODE_DIR)
CODE_ROOT = next(p.parent.parent.parent for p in CODE_DIR.rglob("ifeval_utils.py") if p.parent.name == "evaluation")
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from core.evaluation.ifeval_utils import IF_FUNCTIONS_MAP
from core.evaluation.math_utils import normalize_final_answer
print(f"scoring code from commit {CODE_COMMIT[:7]}: {len(IF_FUNCTIONS_MAP)} instruction checks, "
      f"MATH answers normalised (a check: '$32' -> {normalize_final_answer('$32')!r})")
with open(WORK / "paths.json", "w", encoding="utf-8") as f:   # lets cell 2 find both folders after a kernel restart
    json.dump({"data": str(DATA_ROOT), "code": str(CODE_ROOT)}, f)

import torch, transformers, datasets, accelerate
assert torch.cuda.is_available(), "No GPU: choose Accelerator 'GPU T4 x2' in the notebook settings, then run again"
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name}, {props.total_memory / 2**30:.0f} GB")
assert torch.cuda.device_count() >= 2, "Full fine-tuning here needs two GPUs: choose Accelerator 'GPU T4 x2' and restart"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| datasets", datasets.__version__,
      "| accelerate", accelerate.__version__)
