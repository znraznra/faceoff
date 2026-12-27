<div align="center">

# FaceOff

**Local face swap on your GPU — image · GIF · video**

FaceOff swaps faces in images, GIFs and videos on your computer. It works on 1 or more NVIDIA GPUs and on the Intel Arc B580. Your files stay on your computer. You do not need an account.

![Python](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-22863a?logo=opensourceinitiative&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20WSL2%20%7C%20Windows-lightgrey?logo=linux&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-multi--GPU-76b900?logo=nvidia&logoColor=white)
![Intel Arc](https://img.shields.io/badge/Intel%20Arc-B580-0071c5?logo=intel&logoColor=white)
![UI](https://img.shields.io/badge/UI-Gradio-ff7c00?logo=gradio&logoColor=white)
![Tests](https://img.shields.io/badge/tests-639-blue?logo=pytest&logoColor=white)

[Quick start](#quick-start) · [Features](#features) · [Usage](#usage) · [Performance](#performance) · [Troubleshooting](#troubleshooting)

</div>

> This README uses ASD-STE100 Simplified Technical English: short sentences, active voice and 1 instruction in each step.

---

## The interface

<div align="center">

![The Create page: the create panel on the left, the result on the right](assets/screens/create.png)

</div>

| Library | Settings | Phone |
|:-------:|:--------:|:-----:|
| ![The Library page](assets/screens/library.png) | ![The Settings page](assets/screens/settings.png) | ![The Create page on a phone](assets/screens/phone.png) |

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
<summary>▶️ Demo videos: FaceOff and DeepFaceLab, basic and upscaled</summary>

**FaceOff Img2MP4 and DeepFaceLab.** FaceOff is on the left. DeepFaceLab is on the right.

<https://github.com/thebiglaskowski/faceoff/assets/5170343/9f30932c-bfed-4dbe-9131-eaee92a854de>

**Basic and upscaled (Real-ESRGAN).** The basic result is on the left. The upscaled result is on the right.

<https://github.com/thebiglaskowski/faceoff/assets/5170343/cd2eec67-2233-4813-ae16-5d3554c61884>

[![Watch the video](https://img.youtube.com/vi/H7KS8ZoulGw/hqdefault.jpg)](https://www.youtube.com/embed/H7KS8ZoulGw)

</details>

Read the article at [thebiglaskowski.com/blog/face-swapping-with-ai](https://thebiglaskowski.com/blog/face-swapping-with-ai/).

---

## Features

<table>
<tr>
<td>🎭 <b>Image, GIF and video</b><br>Images (PNG, JPG, WEBP, BMP), animated GIFs and videos (MP4, MOV, MKV, WEBM, AVI, M4V). FaceOff keeps the audio. Videos have no length limit.</td>
<td>🧭 <b>One screen</b><br>Select Image, GIF or Video. Add the face and the target. Push <b>Swap</b>. The result shows next to the panel, with a before and after slider.</td>
</tr>
<tr>
<td>🧬 <b>Many swap models</b><br>HyperSwap 1A is the default (256 px). You can also use HyperSwap 1B and 1C, GHOST 3, SimSwap (512 px), the original inswapper, or a DeepFaceLab DFM model of 1 person.</td>
<td>👥 <b>More than 1 face</b><br>FaceOff finds the people in the target. You select the face for each person, or "Keep" to not change that person. For a GIF or a video, FaceOff examines the full clip.</td>
</tr>
<tr>
<td>✋ <b>Objects stay in front</b><br>Hair, hands, food, cups and microphones in front of the face stay visible. You select whose lips and teeth to keep.</td>
<td>✨ <b>Face repair</b><br>GFPGAN or CodeFormer after the swap. The repair changes only the swapped area.</td>
</tr>
<tr>
<td>🔍 <b>Upscale</b><br>Real-ESRGAN (6 models), HAT and SwinIR. Large frames are upscaled in tiles.</td>
<td>🖥️ <b>NVIDIA and Intel</b><br>CUDA with more than 1 GPU, TensorRT and NVDEC. Profiles for the Quadro P600 and the Intel Arc B580 (OpenVINO, PyTorch XPU, Quick Sync encode).</td>
</tr>
<tr>
<td>🌊 <b>Video in parts</b><br>FaceOff reads, swaps and writes a video in small parts. The memory use does not increase with the length of the video.</td>
<td>🧠 <b>Safe memory use</b><br>FaceOff releases memory, uses smaller batches when the GPU memory is full, and limits the number of models in memory.</td>
</tr>
<tr>
<td>📱 <b>Phone and tablet</b><br>Open FaceOff from a phone or another computer on your network. The page changes its layout for small screens. You can set a password.</td>
<td>⏻ <b>Restart and shut down</b><br>1 button restarts FaceOff or stops it and releases the GPU memory. FaceOff also stops by itself after 30 minutes without use.</td>
</tr>
<tr>
<td>🔒 <b>Local</b><br>No cloud and no account. Your files stay on your computer. See <a href="#privacy">Privacy</a> for the data that Gradio sends.</td>
<td>🎛️ <b>All settings in 1 place</b><br>All settings are in <code>config.yaml</code> and on the <b>Settings</b> page. Each setting has a short help text. FaceOff makes the file with default values at the first start.</td>
</tr>
</table>

📖 More information: [CONFIG_README.md](CONFIG_README.md) (all settings) · [IMPROVEMENTS.md](IMPROVEMENTS.md) (technical notes)

---

## Contents

- [FaceOff](#faceoff)
  - [The interface](#the-interface)
  - [Showcase](#showcase)
  - [Features](#features)
  - [Requirements](#requirements)
  - [Quick start](#quick-start)
    - [Platform notes](#platform-notes)
  - [Usage](#usage)
    - [Swap a face](#swap-a-face)
    - [Swap more than 1 face](#swap-more-than-1-face)
    - [Select a swap model](#select-a-swap-model)
    - [Keep objects in front of the face](#keep-objects-in-front-of-the-face)
    - [Upscale the result](#upscale-the-result)
    - [Save and load your settings](#save-and-load-your-settings)
    - [Find, download and delete results](#find-download-and-delete-results)
    - [Use FaceOff from another device](#use-faceoff-from-another-device)
    - [Restart or stop FaceOff](#restart-or-stop-faceoff)
    - [Use the classic layout](#use-the-classic-layout)
  - [Performance](#performance)
  - [Configuration](#configuration)
  - [Privacy](#privacy)
  - [Troubleshooting](#troubleshooting)
  - [Project structure](#project-structure)
  - [Version history](#version-history)
  - [Credits](#credits)
  - [License](#license)

---

## Requirements

| Requirement | Notes |
|-------------|-------|
| **Python 3.12** | Use only Python 3.12. Python 3.11 and older install an ONNX Runtime for CUDA 12. Python 3.13 has no NumPy 1.26 packages. |
| **GPU** | An NVIDIA GPU with a current driver. For the Quadro P600 or the Intel Arc B580, use the profiles in [HARDWARE_PROFILES.md](HARDWARE_PROFILES.md). |
| **FFmpeg** | FFmpeg must be on `PATH`. FaceOff uses it to read and write videos and GIFs. |
| **uv** | The package manager ([install](https://github.com/astral-sh/uv)). |
| **Models** | `inswapper_128.onnx` and `models/buffalo_l/` (see [Quick start](#quick-start)). The other swap models and the occlusion model download on first use. |

> **GPU memory:** 8 GB is sufficient for most jobs. For a 4× upscale of a 1080p video, use 12 GB or more. HAT and SwinIR use only 1 GPU: the GPU with the most free memory. This prevents errors with more than 1 GPU on WSL2.

---

## Quick start

For the Quadro P600 and Intel Arc B580 profiles, see [HARDWARE_PROFILES.md](HARDWARE_PROFILES.md). These profiles use their own environments and setup scripts.

```bash
git clone https://github.com/znraznra/faceoff.git
cd faceoff

# Make the environment and install the locked packages (PyTorch CUDA included)
uv sync

# Optional: test the GPU stack
uv run python scripts/verify_gpu_stack.py

# Download the required models (this repository does not contain them):
uv run python scripts/download_models.py
#   inswapper_128.onnx goes to the project folder (from Hugging Face)
#   buffalo_l goes to models/buffalo_l/ (from the InsightFace release)
# If the script fails, download the files manually:
#     https://huggingface.co/thebiglaskowski/inswapper_128.onnx
#     https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip

uv run python main.py
```

Open **<http://127.0.0.1:7860/>** in a web browser. At the first start, FaceOff makes `config.yaml` with default values.

> **First swap:** FaceOff downloads 2 models the first time it uses them: the default swap model (HyperSwap, approx. 400 MB) and the XSeg occlusion model (approx. 70 MB). FaceOff checks each download with a SHA-256 hash. Thus, the first swap is slow. The next swaps are faster.

This fork starts from [thebiglaskowski/faceoff](https://github.com/thebiglaskowski/faceoff) 2.12.0.

### Platform notes

<details>
<summary><b>Linux / WSL2</b> (recommended)</summary>

- Install these system packages: `ffmpeg`, `libmagic1`, `gifsicle`, `build-essential`.
- WSL2 uses the NVIDIA driver of Windows. To make sure that it works, run `nvidia-smi` in WSL.
- On Linux, `torch.compile()` with Triton can make SwinIR 30 % to 50 % faster.
- `uv sync` installs TensorRT in the environment. `main.py` loads its libraries for ONNX Runtime.
- If `libnvinfer.so.10` is missing, set `gpu.tensorrt_enabled: false`. The CUDA provider continues to work.

</details>

<details>
<summary><b>Windows</b></summary>

- To build `insightface` from source on Python 3.12, use **Developer PowerShell for VS 2022** (C++ build tools).
- Linux does not need `python-magic-bin`. On Windows, `uv sync` can install packages for Windows only.
- Optional: put `gifsicle.exe` in `external/gifsicle/` for smaller GIFs.

</details>

<details>
<summary><b>Python 3.12 on all platforms</b></summary>

`basicsr` and `insightface` can need more steps. `main.py` has a **torchvision compatibility fix** for GFPGAN and Real-ESRGAN.

Do not use an older Python. Python 3.11 and older install `onnxruntime-gpu` for CUDA 12. That version does not work with the CUDA 13 packages of PyTorch. If `uv sync` cannot build `insightface`, install the C++ build tools (see the Windows notes).

```bash
uv venv --python 3.12 .venv
uv sync
```

</details>

---

## Usage

The header of the page has these pages:

| Page | Use it to |
|------|-----------|
| **Create** | Swap faces in an image, a GIF or a video. |
| **Library** | See, download and delete your results. |
| **Models** | See which models are on your computer, and download models. |
| **Settings** | Change the values in `config.yaml`. |
| **Logs** | Read what FaceOff does, line by line. |

On a phone or a narrow window, push the ☰ button to see these pages.

Two words have a special meaning in this README:

- The **face photo** (or source) is the photo with the face that you want to put in.
- The **target** is the image, GIF or video that you want to change.

### Swap a face

1. Open the **Create** page.
2. At the top of the panel, select **Image**, **GIF** or **Video**.
3. Put the face photo in **Face**.
4. Put the target in the box next to it.
5. Optional: select a **Quality preset**. **Fast** is for tests. **Balanced** is good for most files. **Best** is slow and gives the most detail.
6. Push **Swap**.

A bar on the result shows each step and the time that remains. The result then shows in the large area. For an image, move the slider to compare the result with the original. The results of this session show in a row below.

FaceOff saves each result in `outputs/`. The **Library** page shows all results.

To stop a swap, push **■** next to **Swap**. FaceOff stops at the next safe point and deletes the partial result.

> **Note:** An upscale can make a video job approx. 10 times longer. Do not use an upscale for a quick test.

The settings below the quality preset are in 4 sections: **Swap**, **Face**, **Output** and **Advanced**. Each setting has a short help text below its name. If you change a setting, the quality preset changes to **Custom**.

### Swap more than 1 face

If the target shows 2 or more people, FaceOff shows **Who goes where**. Each person has a picture and a list. In the list, select the face for that person. Select **Keep** to not change that person.

If all people get **Face 1**, FaceOff swaps all faces with face 1. This is the default.

To use more than 1 face:

1. Put all face photos in **Face**. You can add up to 17 photos. A photo can show more than 1 face.
2. FaceOff numbers each face that it finds. The numbers show below the photos.
3. Put the target in the box next to **Face**.
4. For a GIF or a video, push **Find people**. FaceOff examines the full clip. For an image, FaceOff finds the people automatically.
5. In **Who goes where**, select a face for each person.
6. Push **Swap**.

> **Note:** If you change the face photos, FaceOff numbers the faces again. Make sure that each person has the correct face before you push **Swap**.

#### How FaceOff finds the people in a GIF or a video

**Find people** examines the full clip, not only the first frame. FaceOff takes approx. 2 frames from each second of the clip (12 frames minimum, 240 frames maximum). It puts the faces that look the same into 1 group. Each group is 1 person.

During the swap, FaceOff compares each face in each frame with the people from the scan. Thus, the face stays on the correct person when people move, change places or come into view late. If a person turns the head and FaceOff cannot recognize the face for a short time, FaceOff keeps the face at the same position.

If 1 person shows 2 times, or 2 people show as 1, change **Person grouping** in the **Advanced** section. Then push **Find people** again.

### Select a swap model

The swap model makes the new face. Select it in the **Swap** section of the Create page. A card below the list shows the resolution, the download size and 4 ratings: Detail, Likeness, Skin and Speed.

| Model | Result |
|-------|--------|
| HyperSwap 1A (default) | 256 px. Clean, natural skin and a good likeness. Use it for most files. |
| HyperSwap 1B | 256 px. Keeps more of the skin tone and lips from the face photo. |
| HyperSwap 1C | 256 px. The strongest likeness of the HyperSwap models. |
| GHOST 3 | 256 px. A strong likeness, but the skin can look rough. |
| SimSwap 512 | 512 px. The most detail, but the skin colour can change a little. |
| inswapper 128 | The original 128 px model. The fastest. Large faces can look soft. |
| DeepFaceLab (DFM) | A model that you trained on 1 person. Select the .dfm file below the list. This model does not use the face photo. |

No model changes the shape of the head, the jaw, the ears or the hairline. These stay the same as in the target.

For faces that are much larger than the model resolution, set **Detail boost** to 2, 3 or 4. This makes the eyes, lips and teeth sharper. The time increases by N × N: 2 is 4 times the work, 3 is 9 times the work. Detail boost does not help small faces.

> **Note:** FaceOff downloads each model to `models/swapper/` the first time you use it. Each model has its own license. Some licenses limit how you can use the model. Read [NOTICE](NOTICE) before you use a model for more than personal tests.

### Keep objects in front of the face

FaceOff keeps the objects that are in front of the target face, for example hair, hands, food, cups and microphones. 2 models find the parts of the face that you can see: BiSeNet (face parsing) and XSeg. FaceOff changes only those parts. This function is on by default.

Open the **Face** section of the Create page:

| Setting | Values |
|---------|--------|
| **Keep objects in front of the face** | Off: FaceOff puts the new face over all of the face area, also over hair and hands. |
| **Object detection** | **Face parsing + XSeg** also finds microphones, hands and food at the mouth. **Face parsing** uses BiSeNet only. |
| **Mouth** | **From face photo** (default): the lips from the swap, and the teeth from the face photo if they show. **Keep target mouth**: the lips, teeth and tongue of the target. **Auto**: the mouth of the target only when it is open or covered. **Keep target teeth**: the teeth and tongue of the target, the lips from the swap. **Swap whole mouth**: the swap model draws all of the mouth. |
| **Face repair** | **GFPGAN** or **CodeFormer** after the swap. The repair follows the same mask. It does not paint over the objects in front of the face. |

For a GIF or a video, the **Output** section also has **Steady edges**. It stops flicker at the hair edge. The default is 0.3. Do not use values above 0.6, because the mask can then lag.

### Upscale the result

1. Open the **Output** section of the Create page.
2. In **Upscale**, select **Real-ESRGAN**, **SwinIR** or **HAT**.
3. Select the **Upscale model** and the **Scale**.

Real-ESRGAN is the fastest. HAT gives the most detail, but it is the slowest and uses the most GPU memory. If the GPU memory is full, set a smaller **Tile size**.

### Save and load your settings

1. Open the **Advanced** section of the Create page.
2. In **Save these settings as**, type a name.
3. Push **Save**.

To use the settings again, select the name in **Saved presets** and push **Load**. Presets from the classic layout also load.

### Find, download and delete results

1. Open the **Library** page.
2. Select **Images**, **GIFs** or **Videos**.
3. Select a result. The panel on the right shows the result and the settings that made it.
4. Push **Download** to save a copy, or push **Delete** two times to delete it.

**Delete all** also asks for a second push. It deletes all results of the selected type.

### Use FaceOff from another device

FaceOff accepts connections from other devices on your network by default. You can use it from a phone, a tablet or another computer.

> **Warning:** Without a password, all people on your network can use FaceOff. They can start swaps, delete results, and restart or stop FaceOff. Set a password if other people use your network.

To use FaceOff from another device:

1. Start FaceOff.
2. In the log, find the line that starts with `LAN access:`. This line shows the address, for example `http://192.168.1.20:7860`.
3. On the other device, open this address in a web browser.

To set a password, set it in the environment before you start FaceOff:

```bash
FACEOFF_UI_PASSWORD='choose-one' uv run python main.py
```

The user name is `faceoff`. To use a different user name, also set `FACEOFF_UI_USER`. Do not write the password in `config.yaml`.

To use FaceOff only on this computer, set `ui.server_name` to `"127.0.0.1"` in `config.yaml`. Then restart FaceOff.

### Restart or stop FaceOff

FaceOff keeps its models in the GPU memory while it runs. Stop FaceOff when you do not use it. Then other programs can use that memory.

> **Caution:** If a swap runs when you restart or stop FaceOff, the swap stops and you lose its result. FaceOff shows a warning first.

1. Push **⏻** at the top right of the page.
2. Push **Restart** or **Shut down**.

**Restart** stops FaceOff and starts it again with the same command. Use it when FaceOff stops working or shows the same error again and again. The page loads again when FaceOff is ready. This can take up to 1 minute.

> **Note:** Restart works when a swap hangs or a GPU error repeats. It cannot help if the full FaceOff process freezes, because the page cannot reach the server. Then stop the process in the terminal or in the task manager. After a restart, Ctrl+C in the start terminal does not stop FaceOff. Use **Shut down** instead.

**Shut down** stops FaceOff after approx. 2 seconds. You can then close the browser tab.

You can also stop FaceOff with Ctrl+C in the terminal where it runs. On Linux, you can add FaceOff to the app menu (see [HARDWARE_PROFILES.md](HARDWARE_PROFILES.md)). Then you can also use **Stop FaceOff** in the menu of the FaceOff icon.

#### Automatic shutdown

FaceOff stops by itself when nobody uses it for 30 minutes. A click, an upload or a change on the page counts as use. An open browser tab that nobody uses does not count.

FaceOff does not stop during a swap or a scan. The 30 minutes start when that work ends.

To change the time, set **ui.idle_shutdown_minutes** on the **Settings** page or in `config.yaml`. Set it to `0` to turn off the automatic shutdown. Restart FaceOff to apply the new value.

### Use the classic layout

The classic layout has separate Image, GIF and Video tabs. To use it, set `ui.layout` to `classic` on the **Settings** page or in `config.yaml`. Then restart FaceOff. To go back, set `ui.layout` to `studio`.

---

## Performance

The time changes with the resolution, the number of GPUs, TensorRT and the scene. These are approximate times for **1080p, 30 fps** on NVIDIA GPUs:

| Clip | Frames | Swap only (1–2 GPUs) | + Real-ESRGAN 4× | + HAT 4× |
|------|--------|----------------------|------------------|----------|
| 10 s | 300 | approx. 1–2 min | approx. 10–20 min | approx. 15–25 min |
| 15 s | 450 | approx. 1.5–3 min | approx. 15–30 min | approx. 20–35 min |

<details>
<summary><b>"Is a 15-second clip in 27 minutes normal?"</b></summary>

- **With an upscale (HAT or 4× Real-ESRGAN):** Yes. 450 frames at approx. 3–4 s for each frame is approx. 22–30 minutes on 1 GPU.
- **Swap only, no upscale:** No. Expect approx. **2–3 minutes** on 2 GPUs. If a swap without upscale takes 27 minutes, examine the log. Look for an upscale that is on by mistake, a very high resolution, or the CPU in place of the GPU.

On the **Logs** page or in `app.log`, find lines like `Enhancement enabled` and the model name.

</details>

<details>
<summary><b>Make it faster</b></summary>

```yaml
gpu:
  batch_size: 8                    # Increase it if the GPU memory permits. It decreases by itself when the memory is full.
  frame_retention_enabled: true    # NVIDIA only. Keep it on.

enhancement:
  multi_gpu_enabled: false         # HAT and SwinIR always use 1 GPU.

streaming:
  chunk_size: 32
  video_face_enhance: false        # Keep it off. Use Face repair in place of it.
```

For a faster upscale, use `RealESRGAN_x2plus` or a 2× scale.

</details>

---

## Configuration

All settings are in `config.yaml`. You can also change them on the **Settings** page. Each setting there has a help text. These are the settings that most users change:

```yaml
face_detection:
  swap_model: hyperswap_1a_256   # The model that makes the new face
  swap_pixel_boost: 1            # 2-4 = sharper large faces, but slower
  occlusion_mask: true           # Keep hair, hands and food in front of the face
  occluder_model: xseg           # Also find microphones and hands at the mouth
  mouth_retention: source        # source, full, auto or inner

gpu:
  batch_size: 8
  tensorrt_enabled: true         # NVIDIA only

streaming:
  enabled: true
  chunk_size: 32
  hwaccel_decode: true           # NVIDIA only
  nvenc_encode: true             # NVIDIA only

ui:
  server_name: "0.0.0.0"         # "127.0.0.1" = this computer only
  idle_shutdown_minutes: 30      # 0 = never stop by itself
  layout: "studio"               # "classic" = the Image, GIF and Video tabs
```

The settings on the Create page (swap model, mouth, objects, detail boost) apply only to the next swap. They do not change `config.yaml`. The **Settings** page saves the default values.

Full reference: [CONFIG_README.md](CONFIG_README.md)

---

## Privacy

FaceOff does not send your images, GIFs or videos to a server. It does not need an account.

Gradio, the library of the user interface, sends usage data when FaceOff starts. It sends a version check to `api.gradio.app` and usage statistics to `huggingface.co`. These do not contain your files. To stop them, start FaceOff with `GRADIO_ANALYTICS_ENABLED=False`:

```bash
GRADIO_ANALYTICS_ENABLED=False uv run python main.py
```

This setting does not stop the model downloads. FaceOff downloads models with its own code.

---

## Troubleshooting

| Problem | What to do |
|---------|------------|
| Models are missing at start | Open **Models** and push **Download**, or run `scripts/download_models.py`. |
| The GPU memory is full (out of memory) | Decrease `gpu.batch_size`. Use a 2× upscale model. Use a shorter clip. |
| TensorRT or `libnvinfer` errors | Run `uv sync`. Run `scripts/verify_gpu_stack.py`. Or set `gpu.tensorrt_enabled: false`. |
| FaceOff finds no face | Use a photo with better light or a higher resolution. Make sure that `models/buffalo_l/` exists. Decrease **Face detection confidence** in the **Advanced** section. |
| The video has no sound | Make sure that the target has sound. Make sure that FFmpeg is on `PATH`. |
| FaceOff does not upscale | Examine `app.log`. Make sure that `realesrgan` is installed. Use a 2× model. |
| Gradio reload problems on WSL2 | Increase `fs.inotify.max_user_watches` (see the [WSL documentation](https://learn.microsoft.com/en-us/windows/wsl/compare-versions)). |
| FaceOff stopped by itself | Nobody used it for 30 minutes. Start it again. To change the time, set `ui.idle_shutdown_minutes` (`0` = never). |
| FaceOff stops working or shows the same error again | Push **⏻**, then **Restart**. |
| **Find people** shows 1 person 2 times, or 2 people as 1 | Change **Person grouping** in the **Advanced** section (default 0.42). If 1 person shows 2 times, increase it. If 2 people show as 1, decrease it. Then push **Find people** again. |
| FaceOff does not swap a person in some frames | In those frames, the face is turned far away, covered or very small. Decrease **Face detection confidence**, or use a clip where the face is easier to see. |
| The new face covers a hand or a microphone | Turn on **Keep objects in front of the face** and select **Face parsing + XSeg**. If the XSeg download failed, the log shows a warning. FaceOff then uses face parsing only. |
| The teeth look blurred | Use **Mouth: From face photo** with a face photo that shows the teeth. Or use **Keep target mouth**. For large faces, set **Detail boost** to 2. |
| A phone or another computer cannot open FaceOff | Make sure that `ui.server_name` is `"0.0.0.0"`. Make sure that your firewall lets other devices connect to port 7860. Use the `LAN access:` address from the log. |

```bash
uv sync                    # Install the packages again
uv run pytest tests/ -v    # Run all tests
```

---

## Project structure

<details>
<summary>Folders and files</summary>

```text
faceoff/
├── main.py                      # Start point, torchvision fix, TensorRT preload
├── config.yaml                  # The settings that you can change
├── pyproject.toml / uv.lock     # The packages: use `uv sync`
│
├── profiles/                    # p600.yaml, b580.yaml hardware profiles
│
├── core/
│   ├── model_pool.py            # ONNX sessions for each GPU
│   ├── gpu_frame.py             # Frame buffer on the GPU
│   ├── face_processor.py        # Detection, tracking, face mapping
│   ├── face_identity.py         # People scan of a full clip, match in each frame
│   ├── hyperswap.py             # HyperSwap, GHOST and SimSwap models, detail boost
│   ├── dfm_swapper.py           # DeepFaceLab DFM models
│   ├── face_occlusion.py        # BiSeNet and XSeg masks, mouth
│   ├── mouth_transplant.py      # Teeth from the face photo into the swapped mouth
│   └── media_processor.py       # Swap interface
│
├── processing/
│   ├── orchestrator.py          # process_media(): the one start point of a job
│   ├── streaming_media.py       # Video and GIF in parts
│   ├── frame_batch.py           # Batches on more than 1 GPU
│   ├── source_faces.py          # Faces from 1 or more photos
│   ├── gpu_scheduler.py         # GPU selection by free memory
│   ├── in_memory_enhancement.py # HAT, Real-ESRGAN, SwinIR in memory
│   └── image_processing.py      # Image jobs
│
├── ui/
│   ├── studio_app.py            # Studio layout: Create page, header, restart
│   ├── studio_pages.py          # Library, Models, Settings and Logs pages
│   ├── studio_theme.py          # Studio colours and layout (CSS)
│   ├── settings_help.py         # Help text of all settings (ASD-STE100)
│   └── app.py, components/      # Classic layout
├── utils/
│   ├── hardware_backend.py      # CUDA or OpenVINO provider selection
│   ├── torch_device.py          # CUDA or Intel XPU for PyTorch models
│   ├── lan_access.py            # Network access and optional login
│   ├── server_lifecycle.py      # Restart, shut down, automatic shutdown
│   └── ...                      # config, video_io, memory, logging
├── tests/                       # 639 pytest tests
└── scripts/
    ├── download_models.py       # Download the models (not in this repository)
    ├── verify_gpu_stack.py      # GPU test
    ├── setup-hardware.sh/.ps1   # Make a P600 or B580 environment
    ├── run-hardware.sh/.ps1     # Run, test or start the UI on a profile
    └── install-desktop.sh       # Linux app-menu entry (start, stop, log)
```

</details>

---

## Version history

**Not released (this fork)**

- **New studio layout** (default): 1 screen with the create panel and the result. Image, GIF and Video in 1 panel, a before and after slider, live progress, and help text for each setting. Library, Models, Settings and Logs pages in the same look. A layout for phones with a ☰ menu. The classic layout stays available (`ui.layout: classic`).
- **Restart button** next to Shut down.
- **More swap models**: HyperSwap 1A/1B/1C (256 px, new default), GHOST 3, SimSwap 512 and DeepFaceLab DFM models. Optional detail boost for large faces.
- **Objects stay in front of the face**: BiSeNet and XSeg masks keep hair, hands, food and microphones. You select whose mouth to keep, also the teeth of the face photo.
- **More than 1 face in a GIF or a video**: FaceOff scans the full clip, and the faces follow each person in each frame.
- **More than 1 face photo** for 1 swap.
- **Quadro P600 and Intel Arc B580 profiles** on Windows and Linux (OpenVINO, PyTorch XPU, Quick Sync encode), with a Linux app-menu entry.
- **Network access** from other devices, with an optional password.
- **Shut down button** and automatic shutdown after 30 minutes without use.
- No length limit for videos and no frame limit for GIFs.

**v2.12.0: NVDEC with PyNvVideoCodec**

- **PyNvVideoCodec decode** (`streaming.nvcodec_decode`): NVDEC video decode with `pynvvideocodec`.
- The automatic workload profiles use it for video jobs. FFmpeg CUDA decode stays as the fallback.

<details>
<summary>Older releases</summary>

**v2.11.0: automatic workloads**

- **Automatic workload profiles** (`gpu.auto_workload_tune`): each job gets its own part size and GPU settings (swap only, upscale, face repair, face mapping).
- **Real-ESRGAN on the GPU from start to end**: frames stay on the GPU from swap to upscale.
- The log shows the profile name when a job starts (for example `stream_swap_only`).

**v2.10.0**

- Face detection on the GPU (`gpu.detection_on_gpu`), NVDEC with pinned buffers (`streaming.zero_copy_enabled`), HAT upscale on the GPU (`gpu.enhancement_chain_enabled`).

**v2.9.0: video in parts**

- **Video in parts** for video and GIF. It replaces `async_pipeline.py`.
- Frames go to the GPU 1 time for each part (`gpu.frame_retention_enabled`).
- **HAT stability**: HAT loads 1 model at a time and uses 1 GPU.
- **uv** is the package manager (`pyproject.toml` and `uv.lock`).
- FFmpeg reads and writes video directly (moviepy is removed).

**v2.8.0: HAT upscale**

- HAT and HAT-GAN upscale, next to Real-ESRGAN and SwinIR.
- Model caches, tiled upscale, integration tests.

Full history: [IMPROVEMENTS.md](IMPROVEMENTS.md)

</details>

---

## Credits

- [InsightFace](https://github.com/deepinsight/insightface): face analysis and face swap
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN): upscale
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) / [TensorRT](https://developer.nvidia.com/tensorrt) / [OpenVINO](https://github.com/openvinotoolkit/openvino): inference
- [FaceFusion assets](https://github.com/facefusion/facefusion-assets): HyperSwap, GHOST, SimSwap and XSeg model files
- [DeepFaceLab](https://github.com/iperov/DeepFaceLab): XSeg occluder and the DFM model format
- [facexlib](https://github.com/xinntao/facexlib): BiSeNet face parsing
- [thebiglaskowski/faceoff](https://github.com/thebiglaskowski/faceoff): the original FaceOff
- [Gradio](https://github.com/gradio-app/gradio): user interface
- [FFmpeg](https://ffmpeg.org/): video and GIF read and write

---

## License

The source code of FaceOff has the **MIT License**. See [LICENSE](LICENSE).

> [!IMPORTANT]
> FaceOff uses trained models that have their own, stricter licenses. The InsightFace `inswapper` model and **CodeFormer** are for **non-commercial research only**. Thus, you can use FaceOff as a whole only for non-commercial work. The default HyperSwap model has a research license with limits. The XSeg occluder has the GPL-3.0 license. FaceOff downloads these models when you use them. This repository does not contain them. See [NOTICE](NOTICE) for all model licenses and the responsible-use statement. **Get permission before you change the face of a person.**

<div align="center">

Made with [InsightFace](https://github.com/deepinsight/insightface) · [ONNX Runtime](https://github.com/microsoft/onnxruntime) · [Gradio](https://github.com/gradio-app/gradio) · [uv](https://docs.astral.sh/uv/) &nbsp;|&nbsp; MIT License

[GitHub Issues](https://github.com/znraznra/faceoff/issues) · [Blog post](https://thebiglaskowski.com/blog/face-swapping-with-ai/)

</div>
