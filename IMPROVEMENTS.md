# FaceOff Improvements Summary

## Completed Enhancements

All 4 planned improvements have been successfully implemented:

### 1. Configuration System ✅
**Status:** Complete  
**Files Created:**
- `config.yaml` - Centralized configuration (200+ lines, 12 sections)
- `utils/config_manager.py` - Config loader with 60+ properties
- `CONFIG_README.md` - Documentation

**Benefits:**
- All settings in one place (no code changes needed)
- Backward compatible with existing code
- Foundation for other features
- Type-safe with fallback defaults

**Key Settings:**
```yaml
limits: max_file_size_mb (images and GIFs), max_image_pixels, etc.
gpu: batch_size, tensorrt_enabled, tensorrt_fp16, etc.
face_detection: confidence_threshold, adaptive_enabled, etc.
enhancement: 6 models with metadata
logging: log rotation settings
model_cache: TensorRT caching settings
memory: OOM prevention settings
```

---

### 2. Logging Configuration with Rotation ✅
**Status:** Complete  
**Files Modified:**
- `utils/logging_setup.py` - Enhanced with config integration

**Features:**
- Automatic log rotation at configurable size (default: 10 MB)
- Configurable backup count (default: 5 backups)
- Separate console and file log levels
- UTF-8 encoding support
- Prevents disk space issues from infinite log growth

**How It Works:**
- Active log: `app.log` (current log file)
- When `app.log` reaches 10 MB → renamed to `app.log.1`
- Older backups shift: `app.log.1` → `app.log.2`, etc.
- Oldest backup (`app.log.5`) is deleted
- Total max size: 60 MB (10 MB × 6 files)
- All log files are excluded from Git (see `.gitignore`)

**Configuration:**
```yaml
logging:
  log_file: "app.log"
  max_file_size_mb: 10      # Rotate at 10MB
  backup_count: 5           # Keep 5 old logs (app.log.1 - app.log.5)
  console_level: "INFO"     # Console verbosity
  file_level: "DEBUG"       # File verbosity (more detailed)
```

**Usage:**
```python
from utils.logging_setup import setup_logging
setup_logging()  # Automatically uses config.yaml settings
```

---

### 3. Model Caching/Preloading ✅
**Status:** Complete  
**Files Created:**
- `utils/model_cache.py` - TensorRT engine caching system

**Features:**
- Caches compiled TensorRT engines to disk
- Eliminates 60+ second first-run delay
- Automatic cache key generation (model + device + settings)
- Optional preload on startup
- Cache management utilities

**Configuration:**
```yaml
model_cache:
  tensorrt_cache_dir: "cache/tensorrt"
  tensorrt_cache_enabled: true
  preload_on_startup: false  # Set true to preload models at startup
```

**How It Works:**
1. First run: Compiles TensorRT engine (60s delay) → saves to cache
2. Subsequent runs: Loads from cache (instant!)
3. Cache invalidated if GPU changes or settings change

**API:**
```python
from utils.model_cache import get_cache_info, clear_model_cache, preload_models

# Get cache statistics
info = get_cache_info()  # {'num_files': 3, 'total_size_mb': 145.2, ...}

# Clear all cached engines
clear_model_cache()

# Preload models (optional, for startup)
preload_models(device_id=0)
```

---

### 4. Memory Management Optimization ✅
**Status:** Complete  
**Files Created:**
- `utils/memory_manager.py` - VRAM monitoring and OOM prevention

**Files Modified:**
- `processing/streaming_media.py` - Streaming pipeline with memory management

**Features:**
- Real-time VRAM monitoring
- Automatic CUDA cache clearing at threshold
- OOM error recovery with batch size reduction
- Optimal batch size calculation
- Graceful degradation (returns original frame if OOM persists)

**Configuration:**
```yaml
memory:
  auto_clear_cache: true              # Auto clear when threshold exceeded
  clear_cache_threshold_mb: 1024      # Clear at 1GB allocated
  reduce_batch_on_oom: true           # Reduce batch size on OOM
  min_batch_size: 1                   # Minimum batch size
```

**How It Works:**
1. Monitors VRAM usage during processing
2. Auto-clears CUDA cache when usage > threshold
3. If OOM occurs: clears cache + reduces batch size by 50%
4. Gracefully degrades if OOM persists (skips frame swapping)

**API:**
```python
from utils.memory_manager import MemoryManager, get_memory_stats, clear_cuda_cache

# Get current VRAM stats
stats = get_memory_stats(device_id=0)
# {'total_mb': 8192, 'allocated_mb': 1245, 'free_mb': 6947, 'utilization_pct': 15.2}

# Manual cache clear
clear_cuda_cache(device_id=0)

# Use memory manager
manager = MemoryManager(device_id=0)
optimal_batch = manager.get_optimal_batch_size(current_batch_size=4)
manager.clear_cache(force=True)
```

---

## Fork additions (December 2026)

These changes were made in this fork after upstream 2.12.0. Settings are
described in [CONFIG_README.md](CONFIG_README.md); user steps are in the
README's Usage section.

### 5. Swap models beyond inswapper ✅
**Files:** `core/hyperswap.py`, `core/dfm_swapper.py`

- `HyperSwapper` runs FaceFusion's HyperSwap 1a/1b/1c (256 px), GHOST 3
  (256 px) and SimSwap (512 px) on ONNX Runtime. It keeps INSwapper's
  `get()` signature (BGR in, BGR out), so the rest of the pipeline did not
  change. GHOST and SimSwap convert the ArcFace embedding with their
  `crossface_*` models.
- Weights download on first use to `models/swapper/` and are SHA-256 checked.
- Pixel boost (`swap_pixel_boost`, 1-4) swaps an N× crop as N×N interleaved
  sub-images and puts them back together. It costs N² inferences per face.
- `DFMSwapper` loads DeepFaceLab/DeepFaceLive `.dfm` models. The source
  identity is in the model, so the source photo's embedding is not used.
  Its 5-point crop templates were measured on DeepFaceLab's own crops.

### 6. Occlusion and mouth handling ✅
**Files:** `core/face_occlusion.py`, `core/mouth_transplant.py`

- BiSeNet face parsing (facexlib) on the original target face keeps the
  swapped pixels only on visible skin, eyes, brows, nose and lips. Hair,
  hands and objects come back from the original.
- The XSeg occluder (DeepFaceLab, ONNX from FaceFusion) finds objects that
  BiSeNet "sees through", such as microphones and food at the mouth. A pixel
  stays swapped only if both masks agree.
- `mouth_retention` selects whose mouth is kept (`source`, `full`, `auto`,
  `inner`). With `source`, `mouth_transplant` lifts the teeth from the source
  photo and fits the upper and lower rows to the target's lips separately.
- Masks are smoothed over time per face in video (`occlusion_temporal_smoothing`).
  Face restoration output is masked the same way.

### 7. Whole-clip face scan for multi-face swap ✅
**Files:** `core/face_identity.py`, `ui/helpers/face_detection.py`,
`processing/streaming_media.py`

- Problem: **Detect Faces** looked only at the first frame. People who came
  into view later could not be mapped. Target indices meant "Nth face from
  the left", so a mapping could move to the wrong person.
- **Detect Faces** now samples about 2 frames per second over the whole
  video or GIF (12-240 frames). It clusters the faces by their buffalo_l
  embeddings (greedy online clustering, then a merge pass). Each cluster is
  one person, with the clearest crop as its thumbnail.
- During the swap, `IdentityFaceTracker` replaces the position-based
  tracker. It matches each frame's faces to the scanned people with a global
  greedy assignment on cosine similarity. Slot *i* is always person *i*, so
  the existing `(source, target)` mappings and `_swap_frame` did not change.
- Head turns: if a person's similarity drops below the threshold, the face
  that overlaps their last box (IoU ≥ 0.4) keeps the slot, if its similarity
  is still above 0.15. This lasts at most 24 frames.
- The GPU detection path is turned off for identity jobs, because it feeds
  InsightFace a different channel order than the scan.
- Mapping the same target again replaces its source, so no face is swapped
  two times.

### 8. Several source photos ✅
**Files:** `processing/source_faces.py`, `ui/helpers/source_images.py`

- Each tab has a **More Source Images** upload (up to 16 files). Source faces
  are numbered over all photos: the main image first, then each extra photo,
  each sorted from left to right.
- The gallery and the swap both use `processing/source_faces.py`, so the
  numbers always agree. Mouth data is prepared against the photo that each
  face came from.

### 9. Quadro P600 and Intel Arc B580 profiles ✅
**Files:** `profiles/`, `utils/hardware_backend.py`, `utils/torch_device.py`,
`scripts/setup-hardware.*`, `scripts/run-hardware.*`

- Separate environments (`.venv-p600`, `.venv-b580`) so the CUDA-13 lockfile
  stays unchanged. The B580 runs ONNX models on OpenVINO and PyTorch models
  on XPU, and encodes with Quick Sync. Details and test results are in
  [HARDWARE_PROFILES.md](HARDWARE_PROFILES.md).
- Linux has an app-menu launcher (`scripts/install-desktop.sh`).

### 10. Network access, shut down and idle shutdown ✅
**Files:** `utils/lan_access.py`, `utils/server_lifecycle.py`,
`ui/components/shutdown_controls.py`

- The UI serves the local network by default, with an optional login from
  `FACEOFF_UI_PASSWORD`. The startup log prints the addresses.
- **Shut Down FaceOff** cancels a running job, then sends SIGTERM to the
  process, so the normal cleanup handler runs. A forced exit follows after
  20 s if a thread blocks.
- The idle watchdog stops the server after `ui.idle_shutdown_minutes`. An
  ASGI middleware counts `/queue/join` and `/upload` requests as activity.
  It reads the event's `fn_index` and ignores timer handlers (the Logs tab's
  refresh). A busy counter around swaps and scans makes sure that a long job
  is never interrupted.

### Testing
599 tests (583 pass, 16 skip without CUDA). The scan, the source photos and
the shutdown were also run end to end on the Arc B580 with real models.

---

## Performance Impact

### Before Improvements:
- ❌ First run: 60+ second TensorRT compilation delay
- ❌ Log file grows infinitely → disk full risk
- ❌ OOM crashes with no recovery
- ❌ Hardcoded settings scattered across files

### After Improvements:
- ✅ First run after cache: instant (cached TensorRT engines)
- ✅ Logs automatically rotate at 10MB (max 50MB total)
- ✅ OOM auto-recovery (clears cache + reduces batch size)
- ✅ All settings in config.yaml (no code edits needed)

---

## Testing Results

All features tested and validated:

```
✅ Logging Rotation: Active
   - Rotates at 10MB, keeps 5 backups

✅ Model Caching: Active
   - Cache dir: cache/tensorrt
   - Preload on startup: False (configurable)

✅ Memory Management: Active
   - Auto clear at 1024MB
   - OOM recovery enabled: True
```

**Test Output:**
- Config system: All 60+ properties accessible
- Logging: Rotation configured with separate console/file levels
- Model cache: Key generation, cache info, clearing all work
- Memory: VRAM monitoring, optimal batch calculation working

---

## Files Added/Modified

### Created Files (11):
1. `config.yaml` - Main configuration file
2. `utils/config_manager.py` - Config loader
3. `utils/model_cache.py` - TensorRT caching
4. `utils/memory_manager.py` - Memory management
5. `requirements.txt` - PyYAML dependency
6. `CONFIG_README.md` - Config user documentation
7. `IMPROVEMENTS.md` - This file (changelog of improvements)
8. `tests/test_config.py` - Config system test
9. `tests/test_improvements.py` - Features test
10. `.gitignore` - Updated to exclude tests/, cache/, logs

### Modified Files (8):
1. `utils/constants.py` - Uses config (backward compatible)
2. `processing/orchestrator.py` - Uses config.tensorrt_enabled
3. `processing/video_processing.py` - Uses config.batch_size, adaptive settings
4. `processing/gif_processing.py` - Uses config.batch_size, adaptive settings
5. `core/face_processor.py` - Uses config.face_confidence_threshold
6. `utils/logging_setup.py` - Enhanced with config + rotation
7. `processing/streaming_media.py` - Streaming pipeline with memory management
8. `main.py` - Added cache info display + optional preload

### Expected Runtime Files (Ignored by Git):
- `app.log` - Current log file
- `app.log.1` through `app.log.5` - Rotated log backups
- `cache/tensorrt/*.cache` - Cached TensorRT engines
- `tests/` - Internal test files

---

## Usage Examples

### Customize Settings
Edit `config.yaml`:
```yaml
# Increase batch size for better performance (if you have VRAM)
gpu:
  batch_size: 8  # Default: 4

# Enable model preloading to eliminate first-run delay
model_cache:
  preload_on_startup: true

# Adjust memory management
memory:
  clear_cache_threshold_mb: 2048  # Clear at 2GB instead of 1GB
```

### Monitor Cache
```python
from utils.model_cache import get_cache_info

info = get_cache_info()
print(f"Cached: {info['num_files']} engines ({info['total_size_mb']:.1f} MB)")
```

### Monitor Memory
```python
from utils.memory_manager import get_memory_stats

stats = get_memory_stats()
print(f"VRAM: {stats['utilization_pct']:.1f}% ({stats['allocated_mb']:.0f}/{stats['total_mb']:.0f} MB)")
```

---

## Deferred UI Features (not scheduled)

- **Runtime config UI** — edit `config.yaml` settings from Gradio (see `BLUEPRINT.md` §2.2)
- **Model management UI** — browse/clear model caches from UI (see `BLUEPRINT.md` §3.2)

## Next Steps (Optional Future Enhancements)

1. **Scene-aware face mapping** — keyframe timeline for multi-scene GIF/video
2. **GPU frame retention (Wave 3)** — keep frames on GPU through detect/swap/enhance
3. **GPU utilization monitor** — real-time VRAM display in UI (terminal tab shows logs today)
4. **Batch size auto-tuning** — automatically find optimal batch size per GPU
5. **Cache cleanup scheduler** — auto-delete stale TensorRT/HAT cache files
6. **ReSwapper quality mode** — diffusion-based swapper (slow; deferred)
7. **Spandrel migration** — replace the abandoned `basicsr` lineage (see below)

---

## Spandrel Migration (researched 2026-08-05, not scheduled)

The face-restoration and upscaling stack is built on packages that are **abandoned
upstream** — every one is already at its final published version:

| package | version | last release |
|---------|---------|--------------|
| lpips | 0.1.4 | Aug 2021 |
| basicsr | 1.4.2 | Aug 2022 |
| gfpgan | 1.3.8 | Sep 2022 |
| realesrgan | 0.3.0 | Sep 2022 |
| codeformer-pip | 0.0.4 | Mar 2023 |
| facexlib | 0.3.0 | Apr 2023 |

`basicsr` is the root; the rest build on it. `codeformer-pip` vendors its own copy,
so that 2022 code exists twice in the venv. The face *swapping* path (insightface,
torch, transformers) is current — only restoration/upscaling is frozen.

**Cost today:** three shims in `main.py` — a fake
`torchvision.transforms.functional_tensor` module, a process-wide `torch.load`
`weights_only=False` monkeypatch (a deliberate security relaxation), and reliance on
setuptools still vendoring `_distutils` for basicsr's `LooseVersion` import.

**Target:** [Spandrel](https://github.com/chaiNNer-org/spandrel) (0.4.2, Feb 2026,
actively maintained) supports every architecture used here — RRDBNet,
SRVGGNetCompact, GFPGAN 1.2–1.4, CodeFormer, RestoreFormer, HAT, SwinIR, Swin2SR,
SCUNet, DAT. Precedent: stable-diffusion-webui
[PR #14425](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14425)
adopted it specifically to delete vendored basicsr architectures.

**Caveat — this is not a drop-in.** Spandrel supplies *networks*, not *pipelines*.
`RealESRGANer` also provides tiling/padding; `GFPGANer` provides detect → align →
restore → paste via facexlib's `FaceRestoreHelper` (used directly in
`processing/codeformer_restoration.py`). Neither has a Spandrel equivalent. We are
well positioned because tiled inference (`hat_enhancement.py`), face detection
(insightface) and paste (`core/face_paste*.py`) already exist — but facexlib is a
genuine holdout that would need replacing with insightface-landmark-based
crop/align/paste.

**Also note:** `spandrel-extra-arches` — which holds CodeFormer — is itself stale
(0.2.0, Sep 2024), and that split exists because those architectures carry
non-commercial licenses. Relevant to this project's MIT license and `NOTICE`.

**Trigger:** a torch/torchvision release that breaks a `main.py` shim in a way a
further shim cannot paper over. Nothing is broken today.

**Approach:** incremental, one model at a time. Start with Real-ESRGAN (simplest
wrapper) or the locally vendored `processing/hat_models/hat_arch.py` (deletes code
we maintain ourselves). Leave GFPGAN and CodeFormer last — they are the ones
entangled with facexlib.

**Models vs packages:** the algorithms have aged better than the packaging.
CodeFormer still benchmarks competitively (NTIRE 2026 real-world face restoration
challenge). Newer options — CodeFormer++, DiffBIR, ResShift, DiffFace, VQFRv2,
GPEN, RestoreFormer++ — are mostly diffusion-based and far slower per image, a poor
fit for per-frame video. No urgency to change models, only packaging.

---

## Compatibility

- ✅ Backward compatible with existing code
- ✅ Works with existing workflows
- ✅ Falls back to defaults if config.yaml missing
- ✅ No breaking changes to API

---

## Planned: Python 3.13 / NumPy 2 migration

**Why:** the project is pinned to Python 3.12 with `numpy<2.0` because
`numpy 1.26.4` ships no cp313 wheels and `onnxruntime-gpu` resolves to a
CUDA 12 build on ≤3.11 (see the load-bearing comments in
`pyproject.toml`). When 3.12 nears EOL, migrate in this order:

1. Lift `numpy` to `>=2.0` first — audit `basicsr` / `facexlib` /
   `insightface` for NumPy 2 incompatibilities (these are the packages
   most likely to break; they are also why `uv.lock` exists, so test
   with a scratch lock before committing).
2. Re-verify the `onnxruntime-gpu` CUDA build resolved on 3.13 matches
   the torch CUDA wheels (today: cu13 from torch's wheels on 3.12).
   If it regresses to cu12, the `nvidia-*-cu12` pins must come back —
   see the removed-pins comment in `pyproject.toml`.
3. Re-run the full unit suite **plus** `pytest tests/ --gpu` on a
   CUDA machine; the `@pytest.mark.gpu` gate means CI alone cannot
   catch provider/stack regressions.
4. Keep `requires-python` upper bound in sync (`<3.14` when 3.13 is
   proven) so `uv sync` fails loudly instead of resolving a broken mix.

---

## Conclusion

**Status:** All 4 improvements successfully implemented and tested ✅

The codebase is now significantly more maintainable, performant, and robust:
- **Configuration centralized** - Easy to customize without code changes
- **Logging managed** - No more infinite log growth
- **Models cached** - No more first-run delays
- **Memory optimized** - Automatic OOM prevention and recovery

The foundation is in place for future enhancements while maintaining full backward compatibility with existing code.
