#!/usr/bin/env bash
# =============================================================================
# BankChat AI - one-shot setup of a Vast.ai GPU instance
#   BAN-48 : checks GPU/disk, installs uv, clones/updates the repo, uv sync
#   BAN-49 : creates the separate vLLM environment (.venv-vllm)
#
# Usage (on the instance):
#   bash scripts/setup_vastai.sh              # full setup
#   SKIP_VLLM=1 bash scripts/setup_vastai.sh  # training env only
#
# Safe to run again: steps already done are skipped or just updated.
# =============================================================================
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Ismail-Dakhlani1440/BankChat-AI.git}"
BRANCH="${BRANCH:-develop}"
PYTHON_VERSION="3.12"
MIN_DISK_GB=40

# If the script lives inside the repo, use that repo; otherwise clone into /workspace
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/../pyproject.toml" ]; then
  PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  PROJECT_DIR="${PROJECT_DIR:-/workspace/BankChat-AI}"
fi

step() { echo; echo "==================== $* ===================="; }

# -----------------------------------------------------------------------------
step "1/5 System checks (GPU, disk, RAM)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
DISK_DIR="$(dirname "$PROJECT_DIR")"
df -h "$DISK_DIR" | tail -n 1
AVAIL_GB=$(df --output=avail -BG "$DISK_DIR" | tail -n 1 | tr -dc '0-9')
if [ "$AVAIL_GB" -lt "$MIN_DISK_GB" ]; then
  echo "WARNING: only ${AVAIL_GB} GB free on disk (cahier asks for >= ${MIN_DISK_GB} GB)"
else
  echo "Disk OK: ${AVAIL_GB} GB free"
fi
free -h | head -n 2

# -----------------------------------------------------------------------------
step "2/5 uv"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

# -----------------------------------------------------------------------------
step "3/5 Repository ($BRANCH)"
if [ -d "$PROJECT_DIR/.git" ]; then
  echo "Repo already present -> git pull"
  git -C "$PROJECT_DIR" pull --ff-only
else
  git clone -b "$BRANCH" "$REPO_URL" "$PROJECT_DIR"
fi
cd "$PROJECT_DIR"
echo "Project dir: $(pwd)"

# -----------------------------------------------------------------------------
step "4/5 Training environment (.venv)"
uv sync
uv run python -c "
import torch
assert torch.cuda.is_available(), 'CUDA NOT available in .venv'
print('torch', torch.__version__, '| cuda True |', torch.cuda.get_device_name(0))
"

# -----------------------------------------------------------------------------
step "5/5 vLLM environment (.venv-vllm)"
if [ "${SKIP_VLLM:-0}" = "1" ]; then
  echo "Skipped (SKIP_VLLM=1)"
else
  # Separate venv: vLLM pins its own torch/transformers, must not touch .venv
  if [ ! -x .venv-vllm/bin/python ]; then
    uv venv .venv-vllm --python "$PYTHON_VERSION"
  fi
  # uv pip install = outside pyproject.toml / uv.lock (on purpose)
  uv pip install --python .venv-vllm vllm
  .venv-vllm/bin/python -c "
import vllm, torch
assert torch.cuda.is_available(), 'CUDA NOT available in .venv-vllm'
print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda True')
"
fi

step "DONE"
echo "Training : uv run python -m src.training.train"
echo "Serving  : .venv-vllm/bin/vllm serve <model> --served-model-name bankchat --port 8001"
