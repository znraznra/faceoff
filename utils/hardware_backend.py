"""Hardware identity and strict provider selection for opt-in portable profiles.

ONNX inference uses CUDA or OpenVINO. Intel frames stay in host memory;
CUDA-only frame retention and enhancement are deliberately excluded there.
"""

import json
import logging
import os
import subprocess
import sys
from functools import lru_cache

from utils.config_manager import config

logger = logging.getLogger("FaceOff")

_GPU_NAMES_SCRIPT = (
    "import json, openvino as ov; c = ov.Core(); "
    "print(json.dumps({d: c.get_property(d, 'FULL_DEVICE_NAME') "
    "for d in c.available_devices if d.startswith('GPU')}))"
)


def backend_name():
    name = config.get("runtime", "backend", default="cuda")
    if name not in ("cuda", "openvino"):
        raise ValueError(f"Unsupported inference backend: {name}")
    return name


def uses_cuda():
    return backend_name() == "cuda"


def disable_rusticl():
    """Hide Mesa Rusticl from OpenCL for the Intel backend (Linux).

    Rusticl re-exposes the same card as a second OpenCL GPU that the OpenVINO
    GPU plugin cannot run on. The OpenCL ICD loader reads this variable once,
    on first use by any library (OpenVINO or PyTorch XPU), so this runs when
    this module is imported, before any GPU runtime starts.
    """
    if sys.platform == "win32" or uses_cuda():
        return
    if os.environ.pop("RUSTICL_ENABLE", None) is not None:
        logger.info("RUSTICL_ENABLE unset for the OpenVINO backend")


try:
    disable_rusticl()
except ValueError:
    pass  # Invalid backend name; reported where the backend is used.


@lru_cache(maxsize=1)
def openvino_gpu_names():
    """Map OpenVINO GPU device ids to full names.

    On Linux, onnxruntime-openvino bundles its own OpenVINO libraries, which are
    ABI-incompatible with the `openvino` package's; loading both in one process
    breaks the OpenVINO execution provider. Query names in a child process.
    """
    if sys.platform == "win32":
        import openvino as ov

        core = ov.Core()
        return {
            d: core.get_property(d, "FULL_DEVICE_NAME")
            for d in core.available_devices
            if d.startswith("GPU")
        }
    disable_rusticl()
    proc = subprocess.run(
        [sys.executable, "-c", _GPU_NAMES_SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode:
        raise RuntimeError(f"OpenVINO device query failed: {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _ort_openvino_gpus():
    try:
        from onnxruntime.capi import _pybind_state as ort_state

        ids = ort_state.get_available_openvino_device_ids()
    except (ImportError, AttributeError):
        return None
    return [d for d in ids if d.startswith("GPU")]


@lru_cache(maxsize=1)
def intel_device():
    requested = config.get("runtime", "openvino_device", default="GPU")
    expected = config.get("runtime", "device_name_contains", default="")
    found = openvino_gpu_names()
    matches = [d for d, name in found.items() if expected.lower() in name.lower()]
    if requested != "GPU":
        matches = [d for d in matches if d == requested]
    if len(matches) != 1:
        raise RuntimeError(
            f"Select exactly one Intel GPU matching {expected!r}; found {found}"
        )
    if sys.platform != "win32":
        ort_gpus = _ort_openvino_gpus()
        if ort_gpus is not None and sorted(ort_gpus) != sorted(found):
            raise RuntimeError(
                f"ONNX Runtime sees OpenVINO GPUs {ort_gpus} but OpenVINO reports "
                f"{sorted(found)}; device ids are ambiguous"
            )
    return matches[0]


def intel_device_name():
    return openvino_gpu_names()[intel_device()]


def intel_providers():
    options = {"device_type": intel_device()}
    # The GPU plugin's default FP16 inference hangs the B580 on w600k_r50
    # (CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST); FP32 runs all models.
    precision = config.get("runtime", "openvino_precision")
    if precision:
        options["precision"] = str(precision)
    return [("OpenVINOExecutionProvider", options), "CPUExecutionProvider"]


def validate_session(session, label):
    """Fail if the requested GPU provider failed initialization.

    This checks session registration, not individual node placement. The
    validation script records ORT node profiling to distinguish those claims.
    """
    if not config.get("runtime", "require_gpu", default=False):
        return
    expected = "CUDAExecutionProvider" if uses_cuda() else "OpenVINOExecutionProvider"
    if expected not in session.get_providers():
        raise RuntimeError(
            f"{label}: required {expected} unavailable; active={session.get_providers()}"
        )


def validate_features(enhance=False, restore_faces=False):
    """Restoration/upscaling on Intel run on PyTorch XPU; never silently on CPU."""
    if uses_cuda() or not (enhance or restore_faces):
        return
    from utils import torch_device

    if torch_device.accelerator() == "xpu":
        return
    if torch_device.requested_accelerator() == "xpu":
        raise ValueError(
            "Restoration/upscaling need PyTorch XPU, but torch.xpu is unavailable. "
            "Install the XPU PyTorch build (scripts/setup-hardware.sh b580)."
        )
    raise ValueError(
        "This profile supports face swapping only. Set runtime.torch_device: xpu "
        "with an XPU PyTorch build for restoration/upscaling."
    )
