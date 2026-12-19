#!/usr/bin/env bash
# Prepare a rented GPU machine: two Python environments, model weights, nuScenes mini.
#
#   bash infra/bootstrap.sh                 # everything
#   bash infra/bootstrap.sh --skip-data     # environments and weights only
#   bash infra/bootstrap.sh --skip-weights  # environments and data only
#
# Start the machine from the image  nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04
# (Python 3.8 and the CUDA 11.3 compiler, which DrivingForward's torch 1.12 needs) on an
# RTX A6000 or RTX 3090. Newer cards (RTX 40/50 series) are not supported by torch 1.12.
#
# Safe to run again: finished steps are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SKIP_DATA=0
SKIP_WEIGHTS=0
for arg in "$@"; do
  case "$arg" in
    --skip-data) SKIP_DATA=1 ;;
    --skip-weights) SKIP_WEIGHTS=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

DF_WEIGHTS_URL="https://drive.google.com/drive/folders/1IASOPK1RQeP-nLQvJUn7WQUtb_fwGlVS"
NUSCENES_MINI_URL="https://motional-nuscenes.s3.amazonaws.com/public/v1.0/v1.0-mini.tgz"
NUSCENES_MINI_BYTES=4168148189

# ---------------------------------------------------------------- 0. machine
step "Checking the machine"
IMAGE="nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04"
OS_NAME="$( (. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-unknown}") || echo unknown)"
OS_ID="$( (. /etc/os-release 2>/dev/null && echo "${ID:-}-${VERSION_ID:-}") || true)"
echo "system: $OS_NAME"
command -v nvidia-smi >/dev/null || die "no NVIDIA driver (nvidia-smi not found)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# An SSH session into a container (Vast.ai, RunPod) does not inherit the image's PATH.
if ! command -v nvcc >/dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi
command -v nvcc >/dev/null || die "CUDA compiler (nvcc) not found on $OS_NAME: start the machine from $IMAGE (a -devel image, not -runtime)"
NVCC_VERSION="$(nvcc --version)"
case "$NVCC_VERSION" in
  *"release 11."*) ;;
  *) die "need CUDA 11.x to build for torch 1.12, found: $(printf '%s\n' "$NVCC_VERSION" | grep -i release || true). Start the machine from $IMAGE" ;;
esac
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
echo "CUDA compiler: $(printf '%s\n' "$NVCC_VERSION" | grep -i release) in $CUDA_HOME"
# Python 3.8 is installed below from Ubuntu 20.04's own packages (the CUDA image ships no Python).
if ! command -v python3.8 >/dev/null && [ "$OS_ID" != "ubuntu-20.04" ]; then
  die "this machine runs $OS_NAME, which has no python3.8 package. Start the machine from $IMAGE"
fi

# ---------------------------------------------------------------- 1. system packages
step "Installing system packages"
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends \
  git wget unzip ffmpeg ca-certificates build-essential libgl1 libglib2.0-0
if [ "$OS_ID" = "ubuntu-20.04" ]; then
  $SUDO apt-get install -y --no-install-recommends python3.8 python3.8-venv python3.8-dev
fi
command -v python3.8 >/dev/null || die "python3.8 is still missing after installing packages"
python3.8 -c "import venv, ensurepip" 2>/dev/null || die "python3.8 has no venv module: install the python3.8-venv package"

# ---------------------------------------------------------------- 2. model source code
step "Fetching DrivingForward and Difix3D sources"
git submodule update --init third_party/DrivingForward third_party/Difix3D
# Only what inference needs: the Gaussian rasterizer (with glm) and the ResNet encoder.
# DrivingForward's other submodules (dgp, SIBR viewer, simple-knn) are large and unused.
git -C third_party/DrivingForward submodule update --init models/gaussian/gaussian-splatting external/packnet_sfm
GS="third_party/DrivingForward/models/gaussian/gaussian-splatting"
git -C "$GS" submodule update --init --recursive submodules/diff-gaussian-rasterization

# ---------------------------------------------------------------- 3. splat environment
step "Building envs/splat (torch 1.12 + CUDA 11.3, DrivingForward)"
if [ ! -x envs/splat/bin/python ]; then python3.8 -m venv envs/splat; fi
envs/splat/bin/python -m pip install --quiet --upgrade pip wheel "setuptools<70"
envs/splat/bin/pip install --quiet torch==1.12.0 torchvision==0.13.0 --index-url https://download.pytorch.org/whl/cu113
envs/splat/bin/pip install --quiet -r requirements/splat.txt
if ! envs/splat/bin/python -c "import diff_gaussian_rasterization" 2>/dev/null; then
  # The build script imports torch, so it has to see this environment's packages.
  envs/splat/bin/pip install --no-build-isolation "$GS/submodules/diff-gaussian-rasterization"
fi
envs/splat/bin/python - <<'PY'
import torch, diff_gaussian_rasterization
assert torch.cuda.is_available(), "torch 1.12 cannot see the GPU"
name = torch.cuda.get_device_name(0)
torch.zeros(1, device="cuda") + 1   # fails here on cards torch 1.12 has no kernels for
print("envs/splat ok: torch %s on %s, rasterizer built" % (torch.__version__, name))
PY

# ---------------------------------------------------------------- 4. repaint environment
step "Building envs/repaint (torch 2.4, Difix, server)"
if [ ! -x envs/repaint/bin/python ]; then python3.8 -m venv envs/repaint; fi
envs/repaint/bin/python -m pip install --quiet --upgrade pip wheel
envs/repaint/bin/pip install --quiet torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
envs/repaint/bin/pip install --quiet -r requirements/repaint.txt
envs/repaint/bin/python - <<'PY'
import torch, diffusers, cv2, aiohttp
assert torch.cuda.is_available(), "torch 2.4 cannot see the GPU (driver too old for CUDA 12.1?)"
print("envs/repaint ok: torch %s, diffusers %s" % (torch.__version__, diffusers.__version__))
PY

# ---------------------------------------------------------------- 5. weights
if [ "$SKIP_WEIGHTS" -eq 0 ]; then
  step "Downloading DrivingForward weights"
  if [ ! -f weights/drivingforward/depth_net.pth ] || [ ! -f weights/drivingforward/gs_net.pth ]; then
    mkdir -p weights/download
    envs/splat/bin/gdown --folder "$DF_WEIGHTS_URL" -O weights/download
    find weights/download -name '*.zip' -print0 | while IFS= read -r -d '' archive; do
      unzip -q -o "$archive" -d "$(dirname "$archive")"
    done
    # The single-frame ("SF") model is the one this project runs. Take the newest epoch.
    FOUND="$(find weights/download -name depth_net.pth -path '*SF*' | sort -V | tail -n 1 || true)"
    [ -n "$FOUND" ] || FOUND="$(find weights/download -name depth_net.pth | sort -V | tail -n 1 || true)"
    [ -n "$FOUND" ] || die "no depth_net.pth in the downloaded folder; get the weights by hand from $DF_WEIGHTS_URL"
    SRC="$(cd "$(dirname "$FOUND")" && pwd)"
    [ -f "$SRC/gs_net.pth" ] || die "found $FOUND but no gs_net.pth next to it"
    ln -sfn "$SRC" weights/drivingforward
  fi
  echo "DrivingForward weights: $(readlink -f weights/drivingforward)"

  step "Downloading Difix weights (NVIDIA non-commercial licence)"
  envs/repaint/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("nvidia/difix", "nvidia/difix_ref"):
    print(repo, "->", snapshot_download(repo))
PY
fi

# ---------------------------------------------------------------- 6. data
if [ "$SKIP_DATA" -eq 0 ]; then
  step "nuScenes v1.0-mini"
  if [ -f data/nuscenes/v1.0-mini/scene.json ]; then
    echo "already in data/nuscenes"
  elif [ "${NUSCENES_TERMS_ACCEPTED:-0}" != "1" ]; then
    cat <<EOF
Not downloaded. nuScenes is free for non-commercial use only, under terms you have to
accept yourself: https://www.nuscenes.org/terms-of-use
Once you have an account and agree to them, run:

    NUSCENES_TERMS_ACCEPTED=1 bash infra/bootstrap.sh

or put an existing copy in data/nuscenes (it must contain v1.0-mini/, samples/, sweeps/).
EOF
  else
    mkdir -p data/nuscenes
    wget --continue --progress=dot:giga -O data/nuscenes/v1.0-mini.tgz "$NUSCENES_MINI_URL"
    SIZE="$(stat -c %s data/nuscenes/v1.0-mini.tgz)"
    [ "$SIZE" -eq "$NUSCENES_MINI_BYTES" ] || die "download is $SIZE bytes, expected $NUSCENES_MINI_BYTES; run again to resume"
    tar -xzf data/nuscenes/v1.0-mini.tgz -C data/nuscenes
    rm data/nuscenes/v1.0-mini.tgz
  fi
fi

step "Done"
cat <<EOF
Next:
  envs/repaint/bin/python scripts/offline_clip.py --scene 0 --seconds 20 --out runs/proof
  envs/repaint/bin/python -m car_render.serve.server --scene 0
EOF
