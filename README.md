<div align="center">

# FaceOff

**Local, GPU-accelerated face swapping — Image · GIF · Video**

FaceOff swaps faces in images, GIFs and videos on your own computer. It runs on NVIDIA GPUs (one or more) and on the Intel Arc B580. Your media does not go to the cloud, and you do not need an account.

![Python](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-22863a?logo=opensourceinitiative&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20WSL2%20%7C%20Windows-lightgrey?logo=linux&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-multi--GPU-76b900?logo=nvidia&logoColor=white)
![Intel Arc](https://img.shields.io/badge/Intel%20Arc-B580-0071c5?logo=intel&logoColor=white)
![UI](https://img.shields.io/badge/UI-Gradio-ff7c00?logo=gradio&logoColor=white)
![Tests](https://img.shields.io/badge/tests-599-blue?logo=pytest&logoColor=white)

[Quick Start](#quick-start) · [Features](#features) · [Usage](#usage) · [Performance](#performance) · [Troubleshooting](#troubleshooting)

</div>

---

## Showcase

<div align="center">

| Source | FaceOff result |
|:------:|:--------------:|
| ![Arnold source](assets/arnold.jpg) | ![Arnold swapped](assets/arnold-faceoff.png) |
| ![Elon source](assets/elon.webp) | ![Elon swapped](assets/elon-faceoff.png) |
| ![Nacho source](assets/nacho-libre.gif) | ![Nacho swapped](assets/nacho-libre-faceoff.gif) |
| ![Rock source](assets/smell-rock.gif) | ![Rock swapped](assets/smell-rock-faceoff.gif) |

</div>

<details>
<summary>▶️ Demo videos — FaceOff vs DeepFaceLab, Basic vs Enhanced</summary>

**FaceOff Img2MP4 vs DeepFaceLab** — FaceOff on the left, DeepFaceLab on the right

<https://github.com/thebiglaskowski/faceoff/assets/5170343/9f30932c-bfed-4dbe-9131-eaee92a854de>

**Basic vs Enhanced (Real-ESRGAN)** — Basic on the left, Enhanced on the right

<https://github.com/thebiglaskowski/faceoff/assets/5170343/cd2eec67-2233-4813-ae16-5d3554c61884>

[![Watch the video](https://img.youtube.com/vi/H7KS8ZoulGw/hqdefault.jpg)](https://www.youtube.com/embed/H7KS8ZoulGw)

</details>

Read the write-up at [thebiglaskowski.com/blog/face-swapping-with-ai](https://thebiglaskowski.com/blog/face-swapping-with-ai/).

---

## Features

<table>
<tr>
<td>🎭 <b>Image, GIF and video</b><br>Images (PNG, JPG, WEBP, BMP), animated GIFs and videos (MP4, MOV, MKV, WEBM, AVI, M4V). FaceOff keeps the audio. Videos have no length limit.</td>
<td>🧬 <b>Sharper swap models</b><br>HyperSwap at 256 px is the default. You can also use GHOST, SimSwap (512 px), the original inswapper, or a DeepFaceLab DFM model of one person.</td>
</tr>
<tr>
<td>👥 <b>Multi-face swap</b><br>FaceOff scans the full video or GIF and shows each person one time. You click a source face, then the person that it replaces.</td>
<td>🖼️ <b>Several source photos</b><br>The faces that you want can be in different photos. FaceOff puts all source faces in one numbered list.</td>
</tr>
<tr>
<td>✋ <b>Objects stay in front</b><br>Hair, hands, food, cups and microphones in front of the face stay visible. You select whose lips and teeth to keep.</td>
<td>✨ <b>Face restoration</b><br>GFPGAN or CodeFormer after the swap. Restoration changes only the swapped area.</td>
</tr>
<tr>
<td>🔍 <b>Super-resolution</b><br>Real-ESRGAN (6 models), HAT / HAT-GAN and SwinIR / Swin2SR, with tiles for large frames.</td>
<td>🖥️ <b>NVIDIA and Intel</b><br>CUDA with multi-GPU, TensorRT and NVDEC. Separate profiles for the Quadro P600 and the Intel Arc B580 (OpenVINO, PyTorch XPU, Quick Sync encode).</td>
</tr>
<tr>
<td>🌊 <b>Streaming pipeline</b><br>FaceOff reads, swaps and writes a video in small chunks. Memory use does not increase with the length of the video.</td>
<td>🧠 <b>Memory-safe</b><br>FaceOff clears caches, uses smaller batches after an out-of-memory error, and limits the number of models in memory.</td>
</tr>
<tr>
<td>📱 <b>Use it from other devices</b><br>Open the UI from a phone or another computer on your network. You can set a password.</td>
<td>⏻ <b>Shut down when done</b><br>One button stops FaceOff and frees the GPU memory. FaceOff also stops by itself after 30 minutes with no use.</td>
</tr>
<tr>
<td>🔒 <b>Fully local</b><br>No cloud, no accounts, no telemetry. Your media stays on your computer.</td>
<td>🎛️ <b>Everything configurable</b><br>All settings are in <code>config.yaml</code> and on the <b>Settings</b> tab. FaceOff makes the file with default values on the first start.</td>
</tr>
</table>

📖 Deep dives: [CONFIG_README.md](CONFIG_README.md) (all settings) · [IMPROVEMENTS.md](IMPROVEMENTS.md) (implementation notes)

---

## Contents

- [FaceOff](#faceoff)
  - [Showcase](#showcase)
  - [Features](#features)
  - [Contents](#contents)
  - [Requirements](#requirements)
  - [Quick Start](#quick-start)
    - [Platform notes](#platform-notes)
  - [Usage](#usage)
    - [Swap a face](#swap-a-face)
    - [Swap more than one face](#swap-more-than-one-face)
    - [Select a swap model](#select-a-swap-model)
    - [Keep objects in front of the face](#keep-objects-in-front-of-the-face)
    - [Use FaceOff from another device](#use-faceoff-from-another-device)
    - [Stop FaceOff](#stop-faceoff)
  - [Performance](#performance)
  - [Configuration](#configuration)
  - [Troubleshooting](#troubleshooting)
  - [Project structure](#project-structure)
  - [Version history](#version-history)
  - [Credits](#credits)
  - [License](#license)

---

## Requirements

| Requirement | Notes |
|-------------|-------|
| **Python 3.12** | Required — 3.12 only. 3.11 and older pull a CUDA 12 ONNX Runtime build; 3.13 lacks NumPy 1.26 wheels. |
| **GPU** | An NVIDIA GPU with a current driver. For the Quadro P600 or the Intel Arc B580, use the profiles in [HARDWARE_PROFILES.md](HARDWARE_PROFILES.md). |
| **FFmpeg** | Must be on `PATH`. FaceOff uses it to read and write videos and GIFs. |
| **uv** | Dependency manager ([install](https://github.com/astral-sh/uv)) |
| **Models** | `inswapper_128.onnx` and `models/buffalo_l/` (see [Quick Start](#quick-start)). The other swap models and the occlusion models download on first use. |

> **VRAM:** 8 GB handles most workloads; 12 GB+ recommended for 4× enhancement at 1080p. HAT/SwinIR run on a single GPU (most free VRAM) to avoid multi-GPU CUDA races on WSL2.

---

## Quick Start

For the opt-in Quadro P600 and Intel Arc B580 file-based profiles, see
[HARDWARE_PROFILES.md](HARDWARE_PROFILES.md). Those use separate environments
and hardware-specific setup scripts instead of the default CUDA-13 lockfile.

```bash
git clone https://github.com/znraznra/faceoff.git
cd faceoff

# Create env and install locked deps (PyTorch CUDA wheels included via pyproject.toml)
uv sync

# Smoke-test the GPU stack (optional but recommended)
uv run python scripts/verify_gpu_stack.py

# Download models (not stored in this repo — fetched from upstream):
uv run python scripts/download_models.py
#   inswapper_128.onnx → project root (from Hugging Face)
#   buffalo_l → models/buffalo_l/ (from the InsightFace release)
# Manual fallback:
#     https://huggingface.co/thebiglaskowski/inswapper_128.onnx
#     https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip

uv run python main.py
```

The UI opens at **<http://127.0.0.1:7860/>**. FaceOff makes `config.yaml` with default values on the first start. To change a setting, edit the file or use the **Settings** tab, then restart FaceOff.

> **First swap:** FaceOff downloads two models when you use them the first time. These are the default swap model (HyperSwap, approximately 400 MB) and the XSeg occlusion model (approximately 70 MB). FaceOff checks each download with a SHA-256 hash. The first swap is slow because of this. The next swaps are faster.

This fork is based on [thebiglaskowski/faceoff](https://github.com/thebiglaskowski/faceoff) 2.12.0.

### Platform notes

<details>
<summary><b>Linux / WSL2</b> (recommended)</summary>

- Install system packages: `ffmpeg`, `libmagic1`, `gifsicle`, `build-essential`
- WSL2 inherits Windows NVIDIA drivers — run `nvidia-smi` inside WSL to confirm
- `torch.compile()` + Triton may give a 30–50% speedup on Linux for SwinIR
- TensorRT: bundled in the venv via `uv sync`; `main.py` preloads the `.so` libs for ORT
- If `libnvinfer.so.10` is missing, set `gpu.tensorrt_enabled: false` — the CUDA EP still works

</details>

<details>
<summary><b>Windows</b></summary>

- Use **Developer PowerShell for VS 2022** (C++ build tools) if building `insightface` from source on Python 3.12
- `python-magic-bin` is **not** needed on Linux; on Windows the lockfile may pull platform-specific packages via `uv sync`
- Optional: `external/gifsicle/gifsicle.exe` for better GIF compression

</details>

<details>
<summary><b>Python 3.12 on any platform</b></summary>

`basicsr` and `insightface` may need extra steps. The repo includes a **torchvision compatibility shim** in `main.py` for GFPGAN/RealESRGAN.

Python 3.12 is the only supported version — falling back to an older interpreter is not an option, because 3.11 and below resolve `onnxruntime-gpu` to a CUDA 12 build that no longer matches the CUDA 13 stack PyTorch installs. If `uv sync` fails building `insightface`, install C++ build tools (see the Windows section) rather than changing interpreter.

```bash
uv venv --python 3.12 .venv
uv sync
```

</details>

---

## Usage

The FaceOff UI has these tabs:

| Tab | Use it to |
|-----|-----------|
| **Image** | Swap faces in one image. |
| **GIF** | Swap faces in an animated GIF. |
| **Video** | Swap faces in a video. FaceOff keeps the audio. |
| **Gallery** | See, download and delete your results. |
| **Models** | Download model files and clear the model cache. |
| **Logs** | Read what FaceOff does, while it does it. |
| **Settings** | Change the settings in `config.yaml`. |

Two words have a special meaning in this guide:

- The **source** is the image with the face that you want to put in.
- The **target** is the image, GIF or video that you want to change.

### Swap a face

1. Open the **Image**, **GIF** or **Video** tab.
2. Upload the source image in **Source Image**.
3. Upload the target.
4. Optional: select **Enable Enhancement** to make the result larger and sharper.
5. Optional: select **Restore Faces** to clean up the face after the swap.
6. Click **Swap Image**, **Swap GIF** or **Swap Video**.
7. Wait for the result. FaceOff saves it in `outputs/` and shows it in the **Gallery** tab.

If the target has more than one face, FaceOff puts the first source face on all of them. To select a source face for each person, use face mapping (see the next section).

> **Note:** Enhancement can make a video job approximately 10 times longer. Do not enable it for a quick test. For video, keep `streaming.video_face_enhance: false` (the default) to make enhancement faster.

### Swap more than one face

Use face mapping when the target shows two or more people. A mapping tells FaceOff which source face replaces which target person. FaceOff does not change the people that you do not map.

FaceOff gives each face a number. Source faces are "Source Face 0", "Source Face 1" and so on. Target people are "Target Face 0", "Target Face 1" and so on.

To map faces:

1. Upload the source image.
2. If the faces that you want are in different photos, upload the other photos in **More Source Images**. You can add up to 16 photos.
3. Upload the target.
4. Open **Face Mapping (Multi-Face Swap)**.
5. Click **Detect Faces**.
6. In the source gallery, click a source face.
7. In the target gallery, click the person that this source face replaces. FaceOff adds the mapping to **Current Mappings**.
8. Do steps 6 and 7 again for each person that you want to change.
9. Click the swap button.

You can also select the two faces in the dropdowns, then click **Add Mapping**. To remove all mappings, click **Clear All Mappings**.

> **Note:** If you map a target person again, the new source face replaces the old one.

> **Note:** If you change the source image or the photos in **More Source Images**, FaceOff removes all mappings, because the face numbers change. Click **Detect Faces** again, then make the mappings again.

#### How FaceOff finds the people in a video or GIF

For a video or a GIF, **Detect Faces** examines the full clip, not only the first frame. FaceOff takes approximately two frames for each second of the clip (12 frames minimum, 240 maximum). It then puts the faces that look the same into one group. Each group is one person.

The target gallery shows one picture for each person. The caption shows how much of the clip shows that person and when that person first appears. Example: "Target Face 1 · on screen 40% · first seen 0:03".

During the swap, FaceOff compares each face in each frame with the people from the scan. Because of this, a mapping stays on the correct person when people move, change places, or come into view late in the clip. Sometimes a person turns the head, and for a short time the face is hard to recognize. FaceOff then keeps the mapping on the face at the same position.

The scan takes some seconds for a short clip and longer for a long clip. A progress bar shows how many frames FaceOff examined.

### Select a swap model

The swap model makes the new face. You select it on the **Settings** tab.

1. Open the **Settings** tab.
2. Open **Face Detection**.
3. In **Swap model**, select a model from the table below.
4. Click **Save settings**.

FaceOff uses the new model for the next swap.

| Model | Result |
|-------|--------|
| `hyperswap_1a_256` (default) | 256 px. Sharp. Follows the light on the target face. |
| `hyperswap_1b_256`, `hyperswap_1c_256` | 256 px. Keep more of the source face, for example skin tone and lip shape. |
| `ghost_3_256` | 256 px. Strong likeness, but the skin is rougher. |
| `simswap_unofficial_512` | 512 px. Very sharp, but it can change the skin colour. |
| `inswapper_128` | The original 128 px model. The face is softer. |
| `dfm` | A DeepFaceLab model that you trained on one person. Set the file in **DFM model file**. This model does not use the face in the source photo. |

No model changes the head shape, jaw, ears or hairline. These always stay the same as in the target.

For faces that are much larger than the model size, set **Swap pixel boost** to 2, 3 or 4. This makes the eyes, lips and teeth sharper. Each step makes the swap slower: 2 does 4 times the work, 3 does 9 times the work. Pixel boost does not help small faces.

> **Note:** FaceOff downloads each model the first time that you use it, to `models/swapper/`. Each model has its own license, and some of these licenses limit how you can use the model. Read [NOTICE](NOTICE) before you use a model for more than personal tests.

### Keep objects in front of the face

When something is in front of the target face, FaceOff keeps it. Examples are hair, hands, food, cups and microphones. Two models find the parts of the face that you can see: BiSeNet and XSeg. FaceOff changes only those parts. This function is on by default.

You can also select whose mouth you see in the result. Open **Settings**, then **Face Detection**, then set **Mouth (lips, teeth)**:

| Value | Result |
|-------|--------|
| `source` (default) | The lips come from the source face. If the source photo shows teeth, FaceOff puts those teeth into the mouth. If not, the target keeps its own teeth. Food and spoons at the mouth stay. |
| `full` | The target keeps its full mouth: lips, teeth, tongue and anything at the mouth. |
| `auto` | The target keeps its full mouth only when the mouth is open or something touches it. |
| `inner` | The target keeps its teeth and tongue. The lips come from the source face. |

Other settings in the same section:

- **Occlusion mask**: clear it to paste the full face area, also over hair and hands.
- **Occluder model**: `xseg` also finds microphones, hands and food at the mouth. `none` uses BiSeNet only.
- **Keep original teeth and tongue**: clear it to let the swap model draw the full mouth. FaceOff then ignores the **Mouth** setting.
- **Occlusion mask smoothing**: for videos and GIFs. It stops hair edges from flickering. The default is 0.3. Do not use values above 0.6, because the flicker then increases again.

Face restoration (GFPGAN or CodeFormer) follows the same mask. It does not paint over the objects in front of the face.

### Use FaceOff from another device

FaceOff accepts connections from other devices on your network by default. You can use it from a phone, a tablet or another computer.

> **Warning:** Without a password, all persons on your network can use FaceOff. They can start swaps, delete files in the gallery, and shut down FaceOff. Set a password if other persons use your network.

To use FaceOff from another device:

1. Start FaceOff.
2. Find the line that starts with `LAN access:` in the log. This line shows the address, for example `http://192.168.1.20:7860`.
3. On the other device, open this address in a web browser.

To set a password, set it in the environment before you start FaceOff:

```bash
FACEOFF_UI_PASSWORD='choose-one' uv run python main.py
```

The user name is `faceoff`. To use a different user name, also set `FACEOFF_UI_USER`. Do not write the password in `config.yaml`.

To use FaceOff only on this computer, set `ui.server_name` to `"127.0.0.1"` in `config.yaml`, then restart FaceOff.

### Stop FaceOff

FaceOff keeps its models in the GPU memory while it runs. Stop FaceOff when you do not use it, so that other programs can use that memory.

> **Caution:** If a swap is in progress when you stop FaceOff, the swap stops and you lose its result. FaceOff shows a warning before it stops.

To stop FaceOff from the UI:

1. Go to the bottom of the page.
2. Open **Shut Down FaceOff**.
3. Click **Shut Down FaceOff**.
4. Click **Yes, shut down**.

FaceOff stops after approximately two seconds. The page then shows a message. You can close the browser tab.

You can also stop FaceOff with Ctrl+C in the terminal where it runs. On Linux, you can add FaceOff to the app menu (see [HARDWARE_PROFILES.md](HARDWARE_PROFILES.md)). Then you can also use **Stop FaceOff** in the menu of the FaceOff icon.

#### Automatic shutdown

FaceOff also stops by itself when nobody uses it for 30 minutes. A click, an upload or a change in the page counts as use. An open browser tab that nobody uses does not count.

FaceOff does not stop while a swap or a face scan is in progress. The 30 minutes start when that work ends.

To change the time, set **Auto shut down after idle minutes** on the **Settings** tab, or `ui.idle_shutdown_minutes` in `config.yaml`. Set it to `0` to turn off the automatic shutdown. Restart FaceOff to use the new value.

To start FaceOff again, use the same command or menu entry that you used before.

---

## Performance

Times vary by resolution, GPU count, TensorRT availability, and scene complexity. Rough guides for **1080p, 30 fps**:

| Clip | Frames | Swap only (1–2 GPUs) | + Real-ESRGAN 4× | + HAT 4× |
|------|--------|----------------------|------------------|----------|
| 10 s | 300 | ~1–2 min | ~10–20 min | ~15–25 min |
| 15 s | 450 | ~1.5–3 min | ~15–30 min | ~20–35 min |

<details>
<summary><b>"Is 27+ minutes normal for a 15-second clip?"</b></summary>

- **With enhancement enabled (HAT or 4× ESRGAN):** Yes. ~450 frames at ~3–4 s/frame ≈ 22–30 minutes is typical on a single enhancement GPU.
- **Swap only, no enhancement:** No. Expect roughly **2–3 minutes** on dual GPUs. If you see 27 minutes without enhancement, check logs for accidental enhance-on, very high resolution, or CPU fallback.

Check the Terminal tab or `app.log` for lines like `Enhancement enabled` and the model name. Wave 3 frame retention reduces H2D overhead for swapping but does not speed up enhancement much.

</details>

<details>
<summary><b>Tuning for speed</b></summary>

```yaml
gpu:
  batch_size: 8                    # Raise if VRAM allows; auto-reduces on OOM
  frame_retention_enabled: true    # Wave 3 — keep on unless debugging

enhancement:
  multi_gpu_enabled: false         # HAT/SwinIR always single-GPU anyway

streaming:
  chunk_size: 32
  video_face_enhance: false        # Faster video enhance path
```

Use `RealESRGAN_x2plus` or `default_outscale: 2` for faster, lighter upscaling.

</details>

---

## Configuration

All settings are in `config.yaml`. You can also change most of them on the **Settings** tab. These are the settings that most users change:

```yaml
face_detection:
  swap_model: hyperswap_1a_256   # Which model makes the new face
  swap_pixel_boost: 1            # 2-4 = sharper large faces, but slower
  occlusion_mask: true           # Keep hair, hands and food in front of the face
  occluder_model: xseg           # Also find microphones and hands at the mouth
  mouth_retention: source        # source, full, auto or inner

gpu:
  batch_size: 8
  tensorrt_enabled: true
  frame_retention_enabled: true   # Wave 3: chunk GPU upload + swap IoBinding

streaming:
  enabled: true
  chunk_size: 32
  hwaccel_decode: true
  nvenc_encode: true

ui:
  server_name: "0.0.0.0"         # "127.0.0.1" = this computer only
  idle_shutdown_minutes: 30      # 0 = never stop by itself
```

Full reference: [CONFIG_README.md](CONFIG_README.md)

---

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| Missing models on startup | Models tab → Download, or run `scripts/download_models.py` |
| CUDA OOM | Lower `gpu.batch_size`, use an x2 model, shorter clips |
| TensorRT / `libnvinfer` errors | `uv sync`, run `scripts/verify_gpu_stack.py`, or disable `gpu.tensorrt_enabled` |
| No faces detected | Better lighting, higher-res input, check `models/buffalo_l/`, lower `face_detection.confidence_threshold` |
| Silent video output | Confirm input has audio; FFmpeg on `PATH` |
| Enhancement skipped | Check `app.log`; verify `realesrgan` installed; try an x2 model |
| WSL2 Gradio reload issues | Raise `fs.inotify.max_user_watches` (see [WSL docs](https://learn.microsoft.com/en-us/windows/wsl/compare-versions)) |
| FaceOff stopped by itself | Nobody used it for 30 minutes. Start it again. To change the time, set `ui.idle_shutdown_minutes` (`0` = never). |
| **Detect Faces** shows one person two times, or two people as one | On **Settings** → **Face Detection**, change **Video/GIF people grouping** (default 0.42). If one person shows two times, make it higher. If two people show as one, make it lower. Click **Save settings**, then click **Detect Faces** again. |
| A mapped person is not swapped in some frames | In those frames the face is turned far away, covered, or very small. Lower `face_detection.confidence_threshold`, or use a clip where the face is easier to see. |
| A hand or a microphone is covered by the new face | Make sure that `occlusion_mask: true` and `occluder_model: xseg`. If the XSeg download failed, the log shows a warning and FaceOff uses BiSeNet only. |
| The teeth look blurry | Use `mouth_retention: source` with a source photo that shows the teeth, or `full` to keep the target's teeth. For large faces, set `swap_pixel_boost: 2`. |
| A phone or another computer cannot open the UI | Make sure that `ui.server_name` is `"0.0.0.0"`. Make sure that your firewall lets other devices connect to port 7860. Use the `LAN access:` address from the log. |

```bash
uv sync                    # Reinstall deps
uv run pytest tests/ -v    # Full test suite
```

---

## Project structure

<details>
<summary>Directory layout</summary>

```text
faceoff/
├── main.py                      # Entry point, torchvision shim, TensorRT preload
├── config.yaml                  # User-editable settings
├── pyproject.toml / uv.lock     # Dependencies — use `uv sync`
│
├── profiles/                    # p600.yaml, b580.yaml hardware profiles
│
├── core/
│   ├── model_pool.py            # Per-GPU ONNX sessions, swap IoBinding
│   ├── gpu_frame.py             # ChunkFrameBuffer (Wave 3)
│   ├── face_processor.py        # Detection, tracking, mapping
│   ├── face_identity.py         # Whole-clip people scan, per-frame matching
│   ├── hyperswap.py             # HyperSwap / GHOST / SimSwap swappers, pixel boost
│   ├── dfm_swapper.py           # DeepFaceLab DFM models
│   ├── face_occlusion.py        # BiSeNet + XSeg masks, mouth handling
│   ├── mouth_transplant.py      # Source teeth into the swapped mouth
│   └── media_processor.py       # Swap facade
│
├── processing/
│   ├── orchestrator.py          # process_media(): single entry
│   ├── streaming_media.py       # Chunked video/GIF pipeline
│   ├── frame_batch.py           # Multi-GPU batching + GPU buffers
│   ├── source_faces.py          # Source faces from one or more photos
│   ├── gpu_scheduler.py         # VRAM-aware assignment
│   ├── in_memory_enhancement.py # HAT / ESRGAN / SwinIR in RAM
│   └── image_processing.py      # Single-image path
│
├── ui/                          # Gradio app, tabs, handlers, shut-down button
├── utils/
│   ├── hardware_backend.py      # CUDA / OpenVINO provider selection
│   ├── torch_device.py          # CUDA or Intel XPU for PyTorch models
│   ├── lan_access.py            # Network access and optional login
│   ├── server_lifecycle.py      # Shut down and idle auto-shutdown
│   └── ...                      # config, video_io, memory, logging
├── tests/                       # 599 pytest tests
└── scripts/
    ├── download_models.py       # Fetch weights from upstream (not in repo)
    ├── verify_gpu_stack.py      # GPU smoke test
    ├── setup-hardware.sh/.ps1   # Build a P600 or B580 environment
    ├── run-hardware.sh/.ps1     # Run, verify or start the UI on a profile
    └── install-desktop.sh       # Linux app-menu entry (start, stop, log)
```

</details>

---

## Version history

**Unreleased (this fork)**

- **More swap models**: HyperSwap 1a/1b/1c (256 px, new default), GHOST 3, SimSwap 512 and DeepFaceLab DFM models. Optional pixel boost for large faces
- **Objects stay in front of the face**: BiSeNet and XSeg masks keep hair, hands, food and microphones. You select whose mouth to keep, including the source's own teeth
- **Multi-face swap scans the full video or GIF**: one entry for each person, and mappings follow the person in every frame
- **Several source photos** for one multi-face swap
- **Quadro P600 and Intel Arc B580 profiles** on Windows and Linux (OpenVINO, PyTorch XPU, Quick Sync encode), with a Linux app-menu launcher
- **Network access** from other devices, with an optional password
- **Shut Down button** and automatic shutdown after 30 idle minutes
- No length limit for videos and no frame limit for GIFs

**v2.12.0 — Wave 5 NVDEC**

- **PyNvVideoCodec decode** (`streaming.nvcodec_decode`): `SimpleDecoder` NVDEC path for video via `pynvvideocodec`
- Auto workload profiles enable NVCodec for video jobs; FFmpeg CUDA hwaccel remains the fallback
- Pinned decode buffers work with both backends via `open_streaming_reader()`

<details>
<summary>Earlier releases</summary>

**v2.11.0 — Wave 4 Auto Workloads**

- **Automatic workload profiles** (`gpu.auto_workload_tune`): swap-only, HAT/RealESRGAN/SwinIR chains, restore-faces, face-mapping paths pick chunk size and GPU flags per job
- **RealESRGAN GPU enhancement chain** — frames stay on GPU through swap → enhance → single D2H
- Logs show the profile name at job start (e.g. `stream_swap_only`, `stream_hat_chain`)

**v2.10.0 — Wave 3 Complete**

- **Wave 3 phase 3**: GPU detection (`gpu.detection_on_gpu`), NVDEC + pinned decode (`streaming.zero_copy_enabled`), GPU HAT enhancement chain (`gpu.enhancement_chain_enabled`)

**v2.9.0 — Streaming & Wave 3 (phases 1–2)**

- **Streaming pipeline** replaces legacy `async_pipeline.py` for video/GIF
- **Wave 3 phase 1**: `ChunkFrameBuffer` + swapper ORT IoBinding (`gpu.frame_retention_enabled`)
- **HAT stability**: Serialized load, single-GPU inference for HAT/SwinIR
- **Face detection rebind** after VRAM release in the model pool
- **uv** as the primary package manager; `pyproject.toml` + `uv.lock`
- **316+ tests**; FFmpeg-native decode/encode (moviepy removed)

**v2.8.0 — HAT Enhancement**

- HAT and HAT-GAN super-resolution alongside Real-ESRGAN and SwinIR
- LRU caches, tiled inference, integration tests

Full history: [IMPROVEMENTS.md](IMPROVEMENTS.md)

</details>

---

## Credits

- [InsightFace](https://github.com/deepinsight/insightface): face analysis & swapping
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN): upscaling
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) / [TensorRT](https://developer.nvidia.com/tensorrt) / [OpenVINO](https://github.com/openvinotoolkit/openvino): inference
- [FaceFusion assets](https://github.com/facefusion/facefusion-assets): HyperSwap, GHOST, SimSwap and XSeg model files
- [DeepFaceLab](https://github.com/iperov/DeepFaceLab): XSeg occluder and the DFM model format
- [facexlib](https://github.com/xinntao/facexlib): BiSeNet face parsing
- [thebiglaskowski/faceoff](https://github.com/thebiglaskowski/faceoff): the original FaceOff
- [Gradio](https://github.com/gradio-app/gradio): UI
- [FFmpeg](https://ffmpeg.org/): media I/O

---

## License

FaceOff's own source code is released under the **MIT License** — see [LICENSE](LICENSE).

> [!IMPORTANT]
> FaceOff depends on pretrained models that carry their own, more restrictive terms. In particular the InsightFace `inswapper` model and **CodeFormer** are licensed for **non-commercial research use only**, which makes the project *as a whole* effectively non-commercial. The default HyperSwap model has a research license with use restrictions, and the XSeg occluder is GPL-3.0. FaceOff downloads these models when you use them; this repository does not contain them. See [NOTICE](NOTICE) for the full breakdown of third-party model licenses and the responsible-use disclaimer. **Obtain consent before modifying anyone's likeness.**

<div align="center">

Built with [InsightFace](https://github.com/deepinsight/insightface) · [ONNX Runtime](https://github.com/microsoft/onnxruntime) · [Gradio](https://github.com/gradio-app/gradio) · [uv](https://docs.astral.sh/uv/) &nbsp;|&nbsp; MIT License

[GitHub Issues](https://github.com/znraznra/faceoff/issues) · [Blog post](https://thebiglaskowski.com/blog/face-swapping-with-ai/)

</div>
