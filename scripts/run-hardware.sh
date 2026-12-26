#!/usr/bin/env bash
# Linux counterpart of run-hardware.ps1.
#   scripts/run-hardware.sh b580 --verify --output-dir outputs/b580-validation
#   scripts/run-hardware.sh b580 --source face.jpg --target clip.mp4
#   scripts/run-hardware.sh b580 --ui        # Gradio UI (main.py) on this profile
# Uses the profile venv directly so `uv run` cannot re-sync the CUDA stack.
set -euo pipefail

profile="${1:-}"
case "$profile" in
  p600|b580) shift ;;
  *) echo "Usage: $0 p600|b580 [--ui | faceoff_local.py options]" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
py=".venv-$profile/bin/python"
if [[ ! -x "$py" ]]; then
  echo "Run scripts/setup-hardware.sh $profile first." >&2
  exit 1
fi

export FACEOFF_PROFILE="$profile"
# Mesa Rusticl shows the B580 twice to OpenCL; OpenVINO crashes on the duplicate.
[[ "$profile" == b580 ]] && unset RUSTICL_ENABLE
export PYTHONUTF8=1
if [[ "${1:-}" == --ui ]]; then
  shift
  exec "$py" main.py "$@"
fi
exec "$py" scripts/faceoff_local.py --profile "$profile" "$@"
