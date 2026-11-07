#!/usr/bin/env bash
set -eo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${P2SP_ENV_NAME:-p2sp}"
MAX_JOBS="${MAX_JOBS:-1}"
export MAX_JOBS

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "This installer currently supports Linux x86_64 only." >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    for conda_sh in \
        "$HOME/miniconda3/etc/profile.d/conda.sh" \
        "$HOME/anaconda3/etc/profile.d/conda.sh" \
        "/opt/conda/etc/profile.d/conda.sh"; do
        if [[ -f "$conda_sh" ]]; then
            # shellcheck disable=SC1090
            source "$conda_sh"
            break
        fi
    done
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda was not found. Install Miniconda/Anaconda first, then rerun this script." >&2
    exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    echo "Reusing existing Conda environment: $ENV_NAME"
else
    conda create -y -n "$ENV_NAME" -c conda-forge python=3.12 pip setuptools wheel
fi

conda activate "$ENV_NAME"

# Install the compiler toolchain inside the environment so that the build does
# not depend on the new machine's system CUDA/GCC versions.
conda install -y --override-channels \
    -c nvidia/label/cuda-11.8.0 cuda-toolkit=11.8.0
conda install -y -c conda-forge \
    ninja cmake openjdk=17 sparsehash \
    gcc_linux-64=11 gxx_linux-64=11

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
hash -r

if [[ ! -x "$CUDACXX" ]]; then
    echo "CUDA Toolkit installation completed, but $CUDACXX does not exist." >&2
    exit 1
fi

CUDA_TOOLKIT_VERSION="$("$CUDACXX" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
if [[ "$CUDA_TOOLKIT_VERSION" != "11.8" ]]; then
    echo "Expected CUDA Toolkit 11.8, but $CUDACXX reports ${CUDA_TOOLKIT_VERSION:-unknown}." >&2
    exit 1
fi

if [[ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" ]]; then
    export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
    export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
fi

python -m pip install \
    pip==25.3 setuptools==80.9.0 wheel==0.45.1

python -m pip install \
    --index-url https://download.pytorch.org/whl/cu118 \
    torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118

python -m pip install \
    torch-scatter==2.1.2 torch-sparse==0.6.18 torch-cluster==1.6.3 \
    -f https://data.pyg.org/whl/torch-2.6.0+cu118.html
python -m pip install torch-geometric==2.7.0
python -m pip install -r "$PROJECT_DIR/requirements.txt"

echo "Building grid_graph..."
(
    cd "$PROJECT_DIR/libs/spt/dependencies/grid_graph/python"
    python setup.py build_ext --inplace --force
)
GRID_GRAPH_SO="$(find "$PROJECT_DIR/libs/spt/dependencies/grid_graph/python" \
    -maxdepth 1 -type f -name 'grid_graph*.so' -print -quit)"
if [[ -z "$GRID_GRAPH_SO" ]]; then
    echo "grid_graph compilation completed without producing a shared library." >&2
    exit 1
fi
SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"
cp -f "$GRID_GRAPH_SO" "$SITE_PACKAGES/"

echo "Installing prefix_sum and FRNN..."
python -m pip install --no-build-isolation --force-reinstall --no-deps \
    "$PROJECT_DIR/libs/spt/dependencies/FRNN/external/prefix_sum"
python -m pip install --no-build-isolation --force-reinstall --no-deps \
    "$PROJECT_DIR/libs/spt/dependencies/FRNN"

echo "Installing the project-local TorchSparse extension..."
FORCE_CUDA=1 python -m pip install -v --no-build-isolation --force-reinstall --no-deps \
    "$PROJECT_DIR/libs/spt/dependencies/torchsparse"

cd "$PROJECT_DIR"
python - <<'PY'
import torch

if torch.version.cuda != "11.8":
    raise RuntimeError(f"Expected PyTorch CUDA 11.8, got {torch.version.cuda}")
if not torch.cuda.is_available():
    raise RuntimeError("PyTorch cannot access an NVIDIA GPU. Check the NVIDIA driver and CUDA setup.")

import frnn
import prefix_sum
import pycut_pursuit
import torch_cluster
import torch_geometric
import torch_scatter
import torch_sparse
import torchsparse
import transformers
import peft
from models.p2sp.detector import P2SPEncoder
from libs.spt.utils import neighbors
from libs.spt.utils.neighbors import knn_1
import grid_graph

if neighbors.frnn is None:
    raise RuntimeError(
        "FRNN was imported but is not usable by P2SP. Rebuild the project-local "
        "FRNN CUDA extension for this GPU before training."
    )
print(f"FRNN: {neighbors.frnn.__file__}")

# Import success alone does not prove that FRNN returns a usable graph on this
# machine.  Exercise the exact neighbor wrapper used by P2SP and reject a
# self-loop-only result before a long training job is started.
xyz = torch.rand(128, 3, device="cuda")
neighbor, _ = knn_1(xyz, 8)
if neighbor.shape != (128, 8):
    raise RuntimeError(f"P2SP KNN verification returned shape {tuple(neighbor.shape)}")
if not ((neighbor >= 0) & (
        neighbor != torch.arange(128, device="cuda")[:, None]
)).any():
    raise RuntimeError("P2SP KNN verification produced only self-neighbors")

print(f"PyTorch: {torch.__version__}; CUDA: {torch.version.cuda}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print("P2SP dependency verification passed.")
PY

echo
echo "Installation completed. Activate the environment with: conda activate $ENV_NAME"
