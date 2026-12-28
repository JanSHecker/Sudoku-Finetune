#!/usr/bin/env bash
# One-time setup on a fresh vast.ai instance. Run from the repository root
# after unpacking the bundle (see RUNBOOK.md).
#
# Works on Ampere (A100), Ada (4090) and Blackwell (RTX 5090 / RTX PRO).
# It stops with an error instead of continuing on a slow or broken path:
#   1. the installed torch must contain kernels for this GPU's architecture
#      (Blackwell = sm_120 needs torch >= 2.7 built with CUDA >= 12.8);
#   2. Qwen3.5's fast linear-attention path must be active, and a real
#      forward + backward pass must run on the GPU with it.
# Set ALLOW_SLOW_PATH=1 to continue anyway (training then runs several
# times slower; the probe will show it).
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv

python - <<'PY'
import sys, torch
assert torch.cuda.is_available(), "CUDA is not available"
major, minor = torch.cuda.get_device_capability(0)
arch = f"sm_{major}{minor}"
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU arch", arch,
      "| torch archs", " ".join(torch.cuda.get_arch_list()))
# A cubin for sm_XY runs on any GPU with the same major version and minor >= Y
# (sm_86 kernels run on an sm_89 card); PTX (compute_XY) is JIT-compiled for
# any newer GPU. Blackwell (sm_120) on a pre-2.7 torch has neither.
archs = torch.cuda.get_arch_list()
def number(tag):
    return int(tag.split("_")[1])
compatible = any(
    (a.startswith("sm_") and number(a) // 10 == major and number(a) % 10 <= minor)
    or (a.startswith("compute_") and number(a) <= major * 10 + minor)
    for a in archs
)
if not compatible:
    sys.exit(f"ERROR: this torch build has no kernels for {arch}. Pick a vast template with "
             "torch >= 2.7 and CUDA >= 12.8 (e.g. a PyTorch cu128 image), or run: "
             "pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128")
assert torch.cuda.is_bf16_supported(), "GPU without BF16 support"
torch.ones(1, device="cuda").add_(1)  # first real kernel launch
PY

python -m pip install --upgrade pip
pip install -r experiments/2026-12-deduction-v4/requirements-gpu.txt
# PEFT refuses old torchao versions on the BF16 LoRA path; this project does not use torchao.
pip uninstall -y torchao >/dev/null 2>&1 || true

# Fast kernels for Qwen3.5's linear-attention layers.
# The kernels live in fla-core (Triton-based, compiled at runtime, no CUDA build).
# Do NOT install the flash-linear-attention meta package: it forces
# transformers>=5.6.2 and huggingface-hub 2.x over our verified pins.
pip uninstall -y flash-linear-attention kernels >/dev/null 2>&1 || true
pip install --no-deps fla-core==0.6.1 einops
# causal-conv1d may have no prebuilt wheel for this torch/GPU pair; pip then
# compiles it (needs nvcc, i.e. a "devel" image; about 10-20 minutes). Build
# only for this GPU's architecture to keep that short.
export TORCH_CUDA_ARCH_LIST=$(python -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0))")
export MAX_JOBS=${MAX_JOBS:-$(nproc)}
pip install causal-conv1d --no-build-isolation || echo "WARNING: causal-conv1d failed to install (is nvcc present?)"
# Re-assert the verified pins in case a kernel package pulled anything newer.
pip install -r experiments/2026-12-deduction-v4/requirements-gpu.txt
python - <<'PY'
import transformers, huggingface_hub, tokenizers, datasets
got = {"transformers": transformers.__version__, "huggingface_hub": huggingface_hub.__version__,
       "tokenizers": tokenizers.__version__}
want = {"transformers": "5.5.0", "huggingface_hub": "1.26.0", "tokenizers": "0.22.2"}
assert got == want, f"pinned versions drifted: {got} != {want}"
print("pins ok", got)
PY

# Download the pinned base model once, so no job races the download.
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-2B", revision="15852e8c16360a2fea060d615a32b45270f8a8fc")
snapshot_download("LiquidAI/LFM3-1.7B", revision="f382538cba9c99c6706a608e91c567c7b530b751")
print("models cached")
PY

# The decisive check: transformers' own fast-path flag, plus one real
# forward + backward pass through the fast kernels on this GPU.
python - <<'PY'
import os, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as q
print("transformers fast path:", q.is_fast_path_available)
if not q.is_fast_path_available and os.environ.get("ALLOW_SLOW_PATH") != "1":
    sys.exit("ERROR: Qwen3.5 fast path is not active (flash-linear-attention or causal-conv1d missing). "
             "Fix the install, or set ALLOW_SLOW_PATH=1 to continue slowly.")
rev = "15852e8c16360a2fea060d615a32b45270f8a8fc"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", revision=rev)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B", revision=rev, dtype=torch.bfloat16,
                                             device_map={"": 0})
batch = tok(["r1:  [1234] 5 [67] | 8 [29] 3"] * 8, return_tensors="pt").to("cuda")
start = time.perf_counter()
out = model(**batch, labels=batch["input_ids"])
out.loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(out.loss), "non-finite loss on the GPU"
print(f"GPU forward+backward ok: loss {out.loss.item():.3f}, {time.perf_counter() - start:.2f} s, "
      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
PY

# LFM3 (arm E11) needs a newer transformers than the Qwen arms. It gets its own
# venv that reuses every installed package and overrides only transformers, so
# the Qwen arms keep the verified versions.
python -m venv --system-site-packages .venv-lfm3
.venv-lfm3/bin/python -m pip install -q -r experiments/2026-12-deduction-v4/requirements-lfm3.txt
# transformers 5.20 imports torch.distributed.checkpoint.hf_storage whenever
# torch>=2.7, but torch 2.7 only ships it as the private _hf_storage (public
# from 2.8). We never use distributed checkpointing, so alias the module inside
# this venv only (a lazy import hook; nothing is imported at startup).
SITE=$(.venv-lfm3/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
cat > "$SITE/lfm3_torch27_shim.py" <<'PY'
import importlib, importlib.abc, importlib.util, sys
_NAME = "torch.distributed.checkpoint.hf_storage"
class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name != _NAME:
            return None
        sys.meta_path.remove(self)
        try:
            if importlib.util.find_spec(_NAME) is not None:
                return None  # torch>=2.8 has the real module
        finally:
            sys.meta_path.insert(0, self)
        return importlib.util.spec_from_loader(name, self)
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        private = importlib.import_module("torch.distributed.checkpoint._hf_storage")
        module.HuggingFaceStorageReader = private._HuggingFaceStorageReader
        module.HuggingFaceStorageWriter = private._HuggingFaceStorageWriter
sys.meta_path.insert(0, _Alias())
PY
echo "import lfm3_torch27_shim" > "$SITE/lfm3_torch27_shim.pth"
.venv-lfm3/bin/python - <<'PY'
import time, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
rev = "f382538cba9c99c6706a608e91c567c7b530b751"  # pinned: the repo's own model code runs
tok = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B", revision=rev, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B", revision=rev, trust_remote_code=True,
                                             dtype=torch.bfloat16, device_map={"": 0})
batch = tok(["r1:  [1234] 5 [67] | 8 [29] 3"] * 8, return_tensors="pt").to("cuda")
start = time.perf_counter()
out = model(**batch, labels=batch["input_ids"])
out.loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(out.loss), "non-finite LFM3 loss on the GPU"
print(f"LFM3 env ok: transformers {transformers.__version__}, loss {out.loss.item():.3f}, "
      f"{time.perf_counter() - start:.2f} s")
PY

# CPU checks: the engine-backed loop harness and the job plan.
python evaluation/test_sudoku_loop.py | tail -1
python evaluation/test_deduction_format.py | tail -1
python experiments/2026-12-deduction-v4/run_experiments.py --dry-run | tail -2
# The vast CLI lets the finished queue stop this instance (GPU billing ends;
# only the disk is billed until the results are downloaded).
command -v vastai >/dev/null || pip install -q vastai
mkdir -p experiments/2026-12-deduction-v4/state
date -u +%FT%TZ > experiments/2026-12-deduction-v4/state/SETUP_OK
echo "setup complete"
