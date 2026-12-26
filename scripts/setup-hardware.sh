#!/usr/bin/env bash
# Linux counterpart of setup-hardware.ps1. Builds .venv-<profile> in this
# checkout. Never touches .venv or uv.lock; never run `uv sync`/`uv run` with it.
set -euo pipefail

profile="${1:-}"
case "$profile" in
  p600|b580) ;;
  *) echo "Usage: $0 p600|b580" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
venv=".venv-$profile"
py="$venv/bin/python"

if [[ ! -x "$py" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --seed --python 3.12 "$venv"
  elif command -v python3.12 >/dev/null 2>&1; then
    python3.12 -m venv "$venv"
  else
    echo "Python 3.12 is required (install uv or python3.12)." >&2
    exit 1
  fi
fi

pip() { "$py" -m pip "$@"; }

pip install 'pip==25.1.1' 'setuptools==78.1.0' 'wheel==0.45.1'
if [[ "$profile" == p600 ]]; then
  torch_index=https://download.pytorch.org/whl/cu126
  torch_pins=('torch==2.6.0' 'torchvision==0.21.0')
  ort_package='onnxruntime-gpu==1.20.2'
else
  # Intel XPU build: restoration/upscaling run on the Arc GPU. Same Torch
  # release as upstream's uv.lock.
  torch_index=https://download.pytorch.org/whl/xpu
  torch_pins=('torch==2.13.0' 'torchvision==0.28.0')
  ort_package='onnxruntime-openvino==1.23.0'
fi
pip install "${torch_pins[@]}" --index-url "$torch_index"
pip install 'numpy==1.26.4' 'Cython==3.0.12'
# BasicSR's build isolation otherwise downloads another, unpinned Torch stack.
pip install --no-build-isolation -r "requirements/$profile.txt"
# These distributions all install the same onnxruntime module. Never leave two
# of them sharing module files.
for dist in onnxruntime onnxruntime-gpu onnxruntime-openvino; do
  if pip show "$dist" >/dev/null 2>&1 && [[ "$ort_package" != "$dist=="* ]]; then
    pip uninstall -y "$dist"
  fi
done
pip install --force-reinstall --no-deps "$ort_package"

echo "Installed $profile. Run: scripts/run-hardware.sh $profile --verify"
