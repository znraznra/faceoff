# Configuration System

## Overview

FaceOff now uses a centralized configuration system via `config.yaml`. This makes it easy to customize settings without modifying code.

## Files

- **`config.yaml`** - Main configuration file (user-editable)
- **`utils/config_manager.py`** - Configuration loader and manager
- **`utils/constants.py`** - Backward compatibility layer (imports from config)

## Quick Start

1. Copy `config.yaml` to customize settings
2. Edit values as needed
3. Restart the application

## Configuration Sections

### limits
File and processing limits. Videos have no length or size limit: they are decoded,
swapped and encoded a few frames at a time, and the chunk shrinks automatically on
GPU out-of-memory, so memory use does not grow with video length.
```yaml
max_file_size_mb: 500   # images and GIFs only
max_image_pixels: 16777216
max_gif_frames: 500
```

### gpu
GPU processing settings:
```yaml
batch_size: 8                # Frames processed per batch (auto-reduces on OOM)
max_batch_size: 16           # Maximum batch size
tensorrt_enabled: true       # Enable TensorRT optimization (CUDA fallback if unavailable)
tensorrt_fp16: true          # Use FP16 precision
tensorrt_workspace_mb: 2048  # TensorRT workspace size
frame_retention_enabled: true  # Wave 3: one GPU upload per decode chunk + swap IoBinding
```

### face_detection
Face detection configuration:
```yaml
confidence_threshold: 0.5    # Minimum face detection confidence
adaptive_enabled: true       # Use resolution-adaptive detection
detection_scale: 0.5         # Detection scale (0.25-1.0)
min_resolution: 640          # Minimum resolution for detection
swap_model: hyperswap_1a_256 # hyperswap_1a/1b/1c_256, ghost_3_256, simswap_unofficial_512, inswapper_128
swap_pixel_boost: 1          # Swap at N x model size (1-4) for large faces
occlusion_mask: true         # Keep hair, hands, food in front of the face
occluder_model: xseg               # xseg (mics, hands, food at the mouth) or none
keep_original_mouth: true          # Keep target teeth/tongue
mouth_retention: source            # source, full, auto or inner (see below)
occlusion_temporal_smoothing: 0.3  # Video/GIF mask smoothing (0 = off, max 0.8)
identity_cluster_threshold: 0.42   # Video/GIF Detect Faces: group faces into people
```

`swap_model` picks the face swapper (all FaceFusion weights, downloaded to
`models/swapper/` on first use with a SHA-256 check). `hyperswap_1b_256` and
`hyperswap_1c_256` carry more of the source identity (skin tone, lip shape)
than 1a; `ghost_3_256` is strong on identity but rougher on skin;
`simswap_unofficial_512` is sharp but shifts skin colour. GHOST and SimSwap
use small `crossface_*` converters for the source embedding. On the Arc B580
all of them run through OpenVINO at well under a second per image.

`swap_model: dfm` uses a per-person model exported by DeepFaceLab (`.dfm`,
also what DeepFaceLive loads), given by `dfm_model_path`. Trained on footage
of one person, it renders that person's own face, lips and teeth in the
target's pose, which no one-photo model can; the source photo is still
required by the UI but its identity is not used, and the teeth transplant is
skipped. Set `dfm_face_type` to the face type used in training (whole_face,
full_face or head); FaceOff crops with 5-point templates measured on
DeepFaceLab's own crops. `dfm_morph` (0-1) is the AMP morph factor;
`dfm_color_transfer: rct` matches the face's colour to the target. The
occlusion mask (hair, hands, food) is applied as with every other model. On
the Arc B580 a 256 px DFM runs at about 60 ms per face through OpenVINO.

`swap_pixel_boost` (1-4) crops the face at N times the model size and swaps
it as N x N interleaved sub-images, each covering the whole face, then
re-interleaves them: sharper eyes, lips and teeth on faces larger than the
model, at N^2 the swap cost. It does nothing for small faces.

`swap_model` picks the face swapper. `hyperswap_1a_256` (the default) is
FaceFusion's HyperSwap at 256 px: sharper than inswapper's 128 px crop, carries
far more of the source face (skin texture, eye shape) and follows the target's
lighting, so it reads less like a pasted-on face. On the Arc B580 (OpenVINO,
FP32) it takes ~80 ms per face, faster than inswapper with 2x2 tiling (~250 ms).
The weights (~400 MB, "ResearchRAIL" license with use restrictions; see NOTICE)
download to `models/swapper/` on first use with a SHA-256 check and are never
committed. `inswapper_128` is the original model. Changing it reloads the
swapper for the next job. Neither model changes head shape, jaw, ears or
hairline: those always stay the target's.

`occlusion_mask` runs BiSeNet face parsing (facexlib) on each original target
face and keeps the swapped pixels only on visible skin, eyes, brows, nose,
mouth and lips. Hair, hats, glasses, hands and held objects are restored from
the original. It adds roughly 20 ms per face on an Arc B580 and is not applied
on the CUDA zero-copy path (`gpu.paste_on_gpu`). Hands whose color is close to
skin can be labelled as skin, so a hand over the face may still be partly
swapped.

BiSeNet was trained on unobstructed faces, so it "sees through" a microphone,
a hairbrush, an apple or fingers at the mouth and labels them as lips or skin.
`occluder_model: xseg` adds DeepFaceLab's XSeg occluder, trained on exactly
those cases; a pixel stays swapped only where both models see visible face.
XSeg's window is inswapper's own 128 px crop, which also stops BiSeNet's
"hand = skin" leaking in below the chin. The weights (~70 MB, GPL-3.0) download
to `models/occluder/xseg_1.onnx` on first use with a SHA-256 check and are
never committed (see NOTICE). It adds ~20 ms per face on the Arc B580
(OpenVINO). If the download fails, FaceOff warns once and uses BiSeNet only.
Restoration (GFPGAN/CodeFormer) afterwards keeps the occluders intact.

`keep_original_mouth` keeps the target's teeth and tongue (BiSeNet's "inner
mouth" class) and swaps only the lips and the skin around them. inswapper
redraws the mouth interior from the source face at 128 px, so open mouths
(singing, eating) get blurry, often wrong teeth; the target's own teeth are
sharp and already match the food or microphone. Turn it off for closed-mouth
shots if you want the source's teeth anyway.

`mouth_retention` decides whose mouth ends up in the swap:

- `source` (default): the source face's. Lips come from the swap model (the
  source identity in the target's expression). Teeth are lifted from the
  source photo when it shows them (lighter and less red than the skin around
  the mouth, so warm or dim photos work) and fitted into the target's open
  mouth: upper teeth hang from the target's upper lip, lower teeth sit on its
  lower lip, so a mouth opened wider than the source's keeps its own dark
  cavity, tongue or food between the rows. Lighting follows the target's skin.
  With no teeth in the source photo, the target's teeth stay. Food, spoons and
  straws at the mouth always stay the target's. In video the fitted rows are
  smoothed with `occlusion_temporal_smoothing`. The log says per source face
  which teeth are used.
- `full`: lips, teeth, tongue and whatever is at the mouth (a bite
  of food, a spoon, a popsicle), always. The swap model redraws the mouth at
  low resolution as a smeared, usually closed one, which over food reads as the
  face pasted over the bite. The region follows the mouth-corner landmarks,
  is padded past the lip line and feathered into the swapped skin. It is the
  same every frame, so video never switches between two mouths.
- `auto`: the whole mouth only while it is open or something is at it (BiSeNet
  or XSeg sees non-face pixels in the core of the mouth zone), ramped in so it
  doesn't pop. A closed, unobstructed mouth is swapped with the lips.
- `inner`: teeth and tongue only, lips swapped (the previous behaviour).

Face restoration (GFPGAN/CodeFormer) regenerates the whole face and would
repaint the mouth and the food; its output is masked with the same occlusion
and mouth mask, so restoration only changes pixels the swap changed.

In video and GIFs, `occlusion_temporal_smoothing` reduces shimmer at hair
edges. The mask uses BiSeNet's soft probabilities and is smoothed per face (faces
matched by landmarks, in face-aligned coordinates). Small frame-to-frame changes
are averaged; large ones (hair actually moving, food coming up, scene cuts)
pass through at once. Each job starts with fresh state, so concurrent or
consecutive jobs never share masks; multi-GPU splits frames out of order, so
smoothing is off there. On a 40-frame test with camera jitter and JPEG noise,
soft masks cut edge shimmer by 35% vs hard labels and 0.3 smoothing by ~47%
total, with negligible lag on a sudden 12 px hair movement. Values above ~0.6
make shimmer worse again, because the detector's landmark jitter then drags
stale masks along.

On the Video and GIF tabs, **Detect Faces** scans the whole clip, not only the
first frame. It decodes approximately 2 frames per second (12 minimum, 240
maximum), detects the faces, and groups them into people by their recognition
embeddings (buffalo_l). Each person gets one gallery entry, so a person who
appears late in the clip can be mapped. `identity_cluster_threshold` is the
cosine similarity that two faces need to be the same person. Raise it if one
person shows two times. Lower it if two people show as one.

During the swap, each frame's faces are matched to the scanned people by
embedding, with `embedding_similarity_threshold` (default 0.35) as the minimum.
A mapping therefore follows the person, also when people change places. If a
head turn drops the similarity for a short time, the face that overlaps the
person's last position keeps the mapping for up to 24 frames. A new target
file clears the scan.

The scan density has two optional keys that are not in `config.yaml` by
default: `video_scan_samples_per_second` (2.0) and `video_scan_max_samples`
(240). Add them below `face_detection:` to change them.

Source faces can come from more than one photo ("More Source Images" in the
UI). They are numbered in upload order: the main image's faces from left to
right, then each extra photo's faces. Detect Faces and the swap use the same
numbering.

### enhancement
Real-ESRGAN enhancement settings:
```yaml
default_model: "RealESRGAN_x4plus"
default_tile_size: 256
default_outscale: 4
default_pre_pad: 0
default_use_fp32: false
default_denoise_strength: 0.5

models:
  - name: "RealESRGAN_x4plus"
    scale: 4
    description: "General 4x upscaler"
  - name: "RealESRNet_x4plus"
    scale: 4
    description: "Sharper 4x upscaler (no GAN)"
  # ... more models
```

### face_restoration
GFPGAN face restoration:
```yaml
enabled_by_default: false
model_version: "1.3"
default_weight: 0.5
```

### streaming
Chunked video/GIF pipeline (replaces legacy async_pipeline):
```yaml
enabled: true
chunk_size: 32              # Frames per chunk — caps RAM
video_face_enhance: false   # GFPGAN inside ESRGAN per frame (slow for video)
gif_decode_fps: 10
hwaccel_decode: true        # FFmpeg CUDA decode when available
nvenc_encode: true          # h264_nvenc when available
```

### enhancement
```yaml
multi_gpu_enabled: false    # RealESRGAN only; HAT/SwinIR always single-GPU
```

### logging
Logging settings (prepared for rotation feature):
```yaml
log_file: "app.log"
max_file_size_mb: 10
backup_count: 5
console_level: "INFO"
file_level: "DEBUG"
```

### model_cache
Model caching (prepared for caching feature):
```yaml
tensorrt_cache_dir: "cache/tensorrt"
tensorrt_cache_enabled: true
preload_on_startup: false
```

### memory
Memory management (prepared for OOM handling):
```yaml
auto_clear_cache: true
clear_cache_threshold_mb: 1024
reduce_batch_on_oom: true
min_batch_size: 1
```

### file_formats
Supported file formats:
```yaml
supported_image_formats:
  - ".jpg"
  - ".jpeg"
  - ".png"
  - ".bmp"
  - ".webp"
# ... video and GIF formats
```

### directories
Temporary directory names:
```yaml
temp_gif_frames_dir: "temp_gif_frames"
temp_gif_enhanced_dir: "temp_gif_enhanced"
output_dir: "outputs"
models_dir: "models"
cache_dir: "cache"
```

### ui
Gradio UI settings:
```yaml
server_name: "0.0.0.0"   # LAN; "127.0.0.1" = this machine only
server_port: 7860
share: false
idle_shutdown_minutes: 30  # Stop after this many idle minutes (0 = never)
theme: "soft"            # "soft" or "neon"
```

`idle_shutdown_minutes` stops the server, and frees the GPU memory, when
nobody uses the UI for that time. Clicks, uploads and edits count as use; timer
refreshes (the Logs tab) do not, so an open but unused tab does not keep the
server alive. A running swap or face scan is never interrupted: the countdown
starts when it ends. The value is read at startup. The **Shut Down FaceOff**
section at the bottom of the page stops the server at once; it cancels a
running job first.

With `server_name: "0.0.0.0"` other devices on your network open
`http://<this machine's IP>:7860`; the startup log prints the exact address.
To require a login, set the password in the environment (never in
config.yaml, which is committed):

```bash
FACEOFF_UI_PASSWORD='choose-one' scripts/run-hardware.sh b580 --ui
```

The user name is `faceoff` unless `FACEOFF_UI_USER` is set. Without a password
anyone on the network can run swaps and delete gallery files, and the log
warns about it. A host firewall must also allow the port, e.g. with ufw:
`sudo ufw allow from 192.168.1.0/24 to any port 7860 proto tcp`.

## Usage in Code

### Importing
```python
from utils.config_manager import config
```

### Accessing Values
```python
# Direct property access (recommended)
batch_size = config.batch_size
max_file_size = config.max_file_size_mb

# Nested access with default
value = config.get('gpu', 'batch_size', default=4)
```

### Backward Compatibility
Existing code using `utils.constants` continues to work:
```python
from utils.constants import MAX_FILE_SIZE_MB  # Still works!
```

## Adding New Settings

1. **Add to config.yaml**:
   ```yaml
   my_section:
     my_setting: value
   ```

2. **Add property to Config class** (`utils/config_manager.py`):
   ```python
   @property
   def my_setting(self) -> str:
       return self.get('my_section', 'my_setting', default='value')
   ```

3. **Use in code**:
   ```python
   from utils.config_manager import config
   value = config.my_setting
   ```

## Future Features Using Config

### 1. Logging Rotation (Next)
Uses `logging.*` settings to implement `RotatingFileHandler`:
- `max_file_size_mb`: Rotate when log exceeds this size
- `backup_count`: Number of backup logs to keep

### 2. Model Caching
Uses `model_cache.*` settings to cache TensorRT engines:
- `tensorrt_cache_dir`: Directory for cached engines
- `tensorrt_cache_enabled`: Enable/disable caching
- `preload_on_startup`: Preload models at startup

### 3. Memory Management
Uses `memory.*` settings for OOM prevention:
- `auto_clear_cache`: Automatically clear CUDA cache
- `clear_cache_threshold_mb`: Clear cache when VRAM exceeds threshold
- `reduce_batch_on_oom`: Reduce batch size on OOM errors
- `min_batch_size`: Minimum batch size

## Notes

- All settings have sensible defaults
- Config is loaded once at startup (singleton pattern)
- If `config.yaml` is missing, defaults from code are used
- Type checking ensures type safety
- Settings are validated on load

## Troubleshooting

### Config Not Loading
- Check `config.yaml` exists in root directory
- Verify YAML syntax (use online validator)
- Check console for error messages

### Invalid Values
- Config manager uses defaults if value is invalid
- Check logs for "Config error" messages
- Verify value types match expected types

### Changes Not Applied
- Restart application after editing `config.yaml`
- Config is loaded once at startup

## Performance Tips

1. **Batch Size**: Increase for better GPU utilization (4-16)
2. **Detection Scale**: Lower for faster processing (0.25-0.5)
3. **TensorRT**: Keep enabled for 2-3x speedup
4. **Async Pipeline**: Keep enabled for videos >10 frames

## Safety Tips

1. **Max File Size**: Adjust based on available RAM
2. **Max Batch Size**: Adjust based on VRAM (16 for 12GB+)
3. **Memory Settings**: Enable auto_clear_cache to prevent OOM
4. **Logging**: Enable rotation to prevent disk fill
