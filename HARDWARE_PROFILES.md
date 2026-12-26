# FaceOff: Quadro P600 and Intel Arc B580

This checkout adds opt-in profiles to upstream commit
`38fe852cb05b40a3cf06e5c7424efed029bb7aa4` (FaceOff 2.12.0).
Upstream `config.yaml` and the CUDA-13 `uv.lock` remain unchanged. **Do not run
`uv sync` in either portable environment:** it would replace the compatible stack.

## Installation on Windows

Prerequisites: Python 3.12 registered with `py`, FFmpeg and FFprobe on PATH,
current compatible graphics driver, and Microsoft C++ Build Tools for
InsightFace's source build. No system CUDA toolkit is required for the P600
profile; the pinned Torch wheel supplies the CUDA/cuDNN DLLs. These scripts
install only into this checkout's virtual environments.
Select one profile per process and restart when changing profiles.

From this directory in PowerShell:

```powershell
.\scripts\setup-hardware.ps1 -Profile p600
.\.venv-p600\Scripts\python.exe scripts/download_models.py
.\scripts\run-hardware.ps1 -Profile p600 -Verify -OutputDir outputs/p600-validation
```

On the B580 machine, copy this source checkout (including the new files) and
optionally its `inswapper_128.onnx` and `models/buffalo_l` files. Do not copy
Windows virtual environments between machines. Install the Intel environment:

```powershell
.\scripts\setup-hardware.ps1 -Profile b580
.\.venv-b580\Scripts\python.exe scripts/download_models.py
.\scripts\run-hardware.ps1 -Profile b580 -Verify -OutputDir outputs/b580-validation
```

The B580 profile is prepared for later hardware validation. It requires a GPU
whose OpenVINO full device name includes `B580`, selects that device explicitly,
and fails if it is absent or ambiguous. If multiple B580s are installed, set
`runtime.openvino_device` in `profiles/b580.yaml` to the intended `GPU.N` value.
Also set `streaming.qsv_adapter` to the intended DXGI adapter index; these are
different numbering systems. The verifier records the DXGI adapter inventory.
An Intel integrated GPU cannot satisfy this profile by accident.

Some InsightFace/dependency distributions declare the CPU `onnxruntime` package
even when an alternative ORT distribution supplies the runtime. If installed,
the setup script removes the overlapping CPU distribution and reinstalls the
chosen GPU/OpenVINO wheel. In such environments, `pip check` can report a missing
CPU distribution despite a working GPU runtime. Do not install overlapping ORT
distributions to fix that metadata warning; verify actual sessions instead.

## Installation on Linux

Prerequisites: Python 3.12 (`uv` or `python3.12`), FFmpeg built with QSV, a C
compiler for InsightFace, and for the B580 Intel's GPU compute stack
(on Arch/CachyOS: `intel-compute-runtime`, `level-zero-loader`,
`intel-media-driver`, `vpl-gpu-rt`). Use the profile venv's Python directly:
`uv run` re-syncs `.venv` to the CUDA lock, so never use it for these profiles.

```bash
scripts/setup-hardware.sh b580
scripts/run-hardware.sh b580 --verify --output-dir outputs/b580-validation
scripts/run-hardware.sh b580 --ui          # Gradio UI with FACEOFF_PROFILE=b580
```

Linux-specific behavior of the B580 profile:

- `onnxruntime-openvino` bundles its own OpenVINO libraries on Linux. Loading the
  `openvino` package in the same process breaks the execution provider, so the
  device-name lookup runs in a child process and is cross-checked against ORT's
  own OpenVINO device list.
- Mesa Rusticl (`RUSTICL_ENABLE`) shows the same card as a second OpenCL GPU,
  which crashes the OpenVINO GPU plugin. The backend unsets it at import time.
- OpenVINO's default GPU precision (FP16) faults the B580 on `w600k_r50`. The
  profile sets `runtime.openvino_precision: FP32`; outputs match CPU to ~1e-5.
- QSV encoding uses the DRM render node whose PCI ID is the B580. Override it
  with `streaming.qsv_render_node: /dev/dri/renderDN` when needed.

### App menu entry (Linux)

You can start FaceOff from the app menu instead of a terminal. Do the setup
above first, because the menu entry uses the profile environment.

1. Run `scripts/install-desktop.sh b580` (or `p600`).
2. Open the app menu and click **FaceOff**.
3. Wait for the browser to open. The first start can take some minutes,
   because FaceOff loads its models. A notification tells you that FaceOff
   is starting.

If FaceOff already runs, the menu entry only opens the page again.

To stop FaceOff, use one of these:

- The **Shut Down FaceOff** section at the bottom of the FaceOff page.
- **Stop FaceOff** in the right-click menu of the FaceOff icon.
- `scripts/faceoff-desktop.sh --stop b580` in a terminal.

FaceOff also stops by itself after 30 minutes with no use
(`ui.idle_shutdown_minutes`, `0` = never).

The log is in `~/.local/state/faceoff/faceoff.log`. **Open log** in the
right-click menu of the icon opens it. To remove the menu entry, run
`scripts/install-desktop.sh --uninstall`.


No browser or web server is started by either script. Outputs are local files.

```powershell
.\scripts\run-hardware.ps1 -Profile p600 -Source C:/Media/source.jpg -Target C:/Media/target.mp4
.\scripts\run-hardware.ps1 -Profile b580 -Source C:/Media/source.jpg -Target C:/Media/target.jpg
```

Images, GIFs and videos use the same processing pipeline. Provide a static WebP
as an image; convert animated WebP to GIF/video before using this local runner.
The runner processes the target's original dimensions and frame rate. For
review, provide a local 480p MP4; full-resolution delivery uses the original
target after approval. Hardware encoding failure stops the job.

## Supported paths and boundaries

| Stage | P600 profile | B580 profile |
| --- | --- | --- |
| Face analysis / inswapper | CUDA EP, Torch 2.6 cu126, ORT 1.20.2 | OpenVINO EP 1.23, OpenVINO 2025.3 |
| Frame handling | Host RGB; InsightFace BGR conversion at model boundary | Same; no CUDA calls for model execution |
| Decode | FFmpeg CUDA decode, host frames | FFmpeg host decode |
| H.264 output | Required `h264_nvenc`, explicit 6 Mb/s | Required `h264_qsv`, explicit 6 Mb/s |
| TensorRT / PyNvVideoCodec | Disabled | Not installed / disabled |
| Restoration / upscaling | Upstream CUDA implementations, opt-in; not part of swap-only verification | PyTorch XPU (`runtime.torch_device: xpu`), Torch 2.13 XPU build |

On the Intel profile, **face detection, recognition and swapping run on the
B580 through OpenVINO**. The PyTorch models (GFPGAN, CodeFormer, Real-ESRGAN,
Swin2SR, HAT) run on the same card through PyTorch's XPU backend, selected by
`runtime.torch_device: xpu` (see `utils/torch_device.py`). If `torch.xpu` is
unavailable, restoration/upscaling requests fail instead of silently using the
CPU or an NVIDIA card. CUDA-only zero-copy features (NVDEC, GPU frame retention,
GPU paste, the GPU enhancement chain) remain disabled on Intel.

GPU provider initialization is mandatory. Some graph nodes (for example shape
operations) may still run on CPU; the verifier records actual node placement
rather than claiming a CPU-free pipeline. Host-frame conversion and paste are
also CPU operations. There is no cross-vendor multi-GPU scheduling in these
profiles.

Conservative P600 limits are one frame per inference and two host frames per
streaming chunk. `onnx_mem_limit_mb` is a per-session allocator limit, not a
total VRAM cap. No universal throughput or maximum-resolution guarantee is
made. Keep enhancement off for initial tests.

## Verification evidence

`-Verify` uses the repository's existing sample faces and GIF, creates a two-second
480p/12fps motion fixture with audio, performs an image swap and video swap,
checks changed pixels, 24 output frames, retained audio, full decode, actual
hardware encoder diagnostics, and ORT node execution for detection, recognition
and swapping. It saves JSON, logs, raw ORT profiles, image output, MP4 output
and a before/after video frame locally. It exits nonzero on failure, including
missing GPU execution evidence. It does not test all media, resolutions,
long-video memory behavior or perceptual audio quality.

Read the generated `p600-verification.json` or `b580-verification.json` for the
actual result. A prepared profile or downloaded wheel alone does not establish
B580 compatibility. Validate on the B580 before relying on it.

The application's source MIT license does not replace the pretrained models'
licenses. See `NOTICE` for the upstream model restrictions.

## Local result on 2026-11-12

The P600 passed real image and 480p video swaps on Windows with driver 582.78,
Torch 2.6.0+cu126 and ORT 1.20.2. ORT traces recorded CUDA execution in detection,
recognition and swapping. FFmpeg diagnostics identified the Quadro P600 running
`h264_nvenc`. The 24-frame video retained audio and passed full-file decode;
its image/frame comparisons were visually inspected. The focused regression
suite passed all 90 tests, and `pip check` reported no broken requirements.
An additional GIF swap produced 80 frames at the original 260×229 dimensions
and passed a full-file decode.

An initial 768 MiB per-session arena was too small for the swapper. The final
profile uses 1024 MiB and disables cuDNN's maximum-workspace mode. This is a
tested starting configuration, not a guarantee for every workload.

The Intel Windows wheels were downloaded and its package requirements resolved
successfully. Backend isolation and adapter selection have regression tests.
**No B580 inference or encoding was tested here:** the installed cards are a
P600 and UHD 630. Run the B580 verification command on that machine.

The complete local report is `outputs/p600-validation/p600-verification.json`;
related logs, ORT traces, environment snapshot and review files are beside it.

## Linux B580 result on 2026-12-22

CachyOS, Arc B580, `intel-compute-runtime` 26.44, Python 3.12, CPU Torch 2.6.0 (before the XPU port),
ORT-OpenVINO 1.23.0, OpenVINO 2025.3.0. `run-hardware.sh b580 --verify` passed:
image swap, a 24-frame 480p video swap with audio, `h264_qsv` encode on
`/dev/dri/renderD128` and full decode. ORT traces show detection, recognition and
swapping nodes on the OpenVINO provider. The Gradio UI starts and its face
detection runs on the B580.

### PyTorch XPU port (same day)

Torch 2.13.0+xpu / torchvision 0.28.0+xpu (`torch.xpu` reports the B580, 12 GB).
Each PyTorch model ran through FaceOff's own entry points on XPU and on CPU:

| Model | XPU time | CPU time | XPU vs CPU |
| --- | --- | --- | --- |
| GFPGAN v1.4 (425×292 frame) | 1.14 s | 3.53 s | PSNR 64 dB |
| CodeFormer (same frame) | 0.29 s | 3.87 s | PSNR 86 dB |
| Real-ESRGAN x4plus FP32 (248×168 → ×4) | 0.39 s | 4.04 s | PSNR 90 dB |
| Real-ESRGAN x4plus FP16 on XPU vs FP32 CPU | 0.20 s | — | PSNR 61 dB |
| Swin2SR x4, FP16 autocast on XPU | 0.10 s | 1.87 s | PSNR 65 dB |
| HAT x4, FP32 (120×80 input) | 0.30 s | 6.70 s | identical input: max diff 4e-6 |

Timings are after warm-up, single run, tiny inputs; not a benchmark. HAT picks
tiled vs direct inference from free GPU memory, so the CPU reference took the
tiled path; on an identical tensor XPU and CPU agree to 4e-6.

An end-to-end image job (swap + GFPGAN + Real-ESRGAN 2×) and a 24-frame 480p
video job with restoration and enhancement passed on the B580, with QSV encode
and audio retained. The Gradio UI starts with the XPU build. The swap
verification still passes with XPU PyTorch in the same process.

PyTorch XPU initializes the OpenCL loader too, so `RUSTICL_ENABLE` is removed
when `utils.hardware_backend` is imported (before any GPU runtime starts), not
lazily. Without that, enabling enhancement made OpenVINO see the card twice; the
device cross-check refused to run instead of guessing.
