"""
Help text for every field on the Settings page, in ASD-STE100.

One entry per config.yaml path (see ``ui.components.settings_tab.SECTIONS``).
Both the classic Settings tab and the studio Settings page show these texts.
``tests/unit/test_settings_help.py`` checks that every field has one.

Writing rules used here (ASD-STE100): short sentences, active voice, one
instruction per sentence, simple approved words. "GPU memory" means VRAM.
Settings that only work on NVIDIA GPUs start with "NVIDIA only.".
"""

from __future__ import annotations

from typing import Dict, Tuple

RESTART = "Restart FaceOff to apply."

HELP: Dict[Tuple[str, ...], str] = {
    # --- Limits & Files -------------------------------------------------------
    ("limits", "max_file_size_mb"): (
        "The largest image or GIF that FaceOff accepts, in MB. Videos have no size limit."
    ),
    ("limits", "max_image_pixels"): (
        "The largest image that FaceOff accepts, in pixels (width × height). "
        "16777216 is 4096 × 4096."
    ),
    ("limits", "max_gif_frames"): (
        "The largest number of frames in a GIF that FaceOff accepts. 0 = no limit."
    ),
    # --- GPU & Performance ----------------------------------------------------
    ("gpu", "batch_size"): (
        "The number of frames that the GPU swaps at the same time. A higher value is "
        "faster and uses more GPU memory. FaceOff makes the batch smaller when the GPU "
        "memory is full."
    ),
    ("gpu", "max_batch_size"): (
        "The largest batch that FaceOff can use. This limit prevents errors when the GPU "
        "memory is full."
    ),
    ("gpu", "workers_per_gpu"): (
        "The number of work threads for each GPU. More threads can be faster on large GPUs."
    ),
    ("gpu", "multi_gpu_video_enabled"): (
        "For 2 or more NVIDIA GPUs. Divides the frames of a video or GIF between all GPUs. "
        "It has no effect with 1 GPU."
    ),
    ("gpu", "tensorrt_enabled"): (
        "NVIDIA only. Uses TensorRT to make face detection and swap faster. The first run "
        "builds an engine and is slower."
    ),
    ("gpu", "tensorrt_fp16"): (
        "NVIDIA only. Uses 16-bit math in TensorRT. It is faster and uses less GPU memory. "
        "Turn it off if you see colour errors."
    ),
    ("gpu", "tensorrt_workspace_mb"): (
        "NVIDIA only. The GPU memory that TensorRT can use when it builds an engine, in MB."
    ),
    ("gpu", "onnx_mem_limit_mb"): (
        "NVIDIA only. The most GPU memory that each detection or swap model can use, in MB. "
        'Decrease it if you see "BFC arena" memory errors.'
    ),
    ("gpu", "cudnn_conv_algo_search"): (
        "NVIDIA only. How cuDNN selects its method. HEURISTIC starts fast and is safer on "
        "WSL2. EXHAUSTIVE tests all methods first, so it starts slower."
    ),
    ("gpu", "frame_retention_enabled"): (
        "NVIDIA only. Sends each part of a video to the GPU 1 time and keeps it there for "
        "the swap. This makes video faster."
    ),
    ("gpu", "paste_on_gpu"): (
        "NVIDIA only. Puts the swapped faces back into the frames on the GPU. This makes "
        "video faster."
    ),
    ("gpu", "detection_on_gpu"): (
        "NVIDIA only. Makes the frames smaller on the GPU before face detection. This makes "
        "video faster."
    ),
    ("gpu", "enhancement_chain_enabled"): (
        "NVIDIA only. Keeps the swapped frames on the GPU for the HAT upscale. This makes "
        "video faster."
    ),
    ("gpu", "auto_workload_tune"): (
        "Selects the best GPU settings above for each job. For example, a swap only and a "
        "swap with upscale get different settings."
    ),
    # --- Face Detection -------------------------------------------------------
    ("face_detection", "inswapper_model_path"): (
        "The location of the inswapper 128 model file, from the FaceOff folder."
    ),
    ("face_detection", "buffalo_model_path"): (
        "The folder of the buffalo_l models. FaceOff uses them to find faces and to "
        "compare faces."
    ),
    ("face_detection", "face_analysis_name"): (
        "The name of the face model pack. Keep buffalo_l if you did not install a "
        "different pack."
    ),
    ("face_detection", "face_analysis_det_size"): (
        "The size of the image that the face detector examines. A larger size finds "
        "smaller faces, but it is slower."
    ),
    ("face_detection", "confidence_threshold"): (
        "The minimum score to accept a face. Use a lower value to find small or turned "
        "faces. Use a higher value to ignore false faces."
    ),
    ("face_detection", "iou_threshold"): (
        "In a video, how much a face must overlap its position in the last frame to be "
        "the same face. A higher value is stricter."
    ),
    ("face_detection", "embedding_tracking_enabled"): (
        "Finds the same person again after a scene cut. FaceOff compares the features of "
        "the faces."
    ),
    ("face_detection", "embedding_similarity_threshold"): (
        "How alike 2 faces must be to be the same person after a scene cut. A higher "
        "value is stricter."
    ),
    ("face_detection", "embedding_ema_alpha"): (
        "How fast FaceOff updates the stored look of each person during a video. A higher "
        "value follows changes faster, but 1 bad frame has more effect."
    ),
    ("face_detection", "ui_padding"): (
        "The space around each face in the face thumbnails, in pixels."
    ),
    ("face_detection", "occlusion_mask"): (
        "Keeps hair, hands, food and other objects that are in front of the face. Off: "
        "FaceOff puts the new face over all of the face area."
    ),
    ("face_detection", "swap_model"): (
        "The AI model that puts the face on the target. hyperswap_1a_256 is the default. "
        "1b and 1c keep more of the face photo. ghost_3_256 and simswap_unofficial_512 "
        "download on first use. inswapper_128 is the original, fastest model. dfm uses "
        "your DeepFaceLab model."
    ),
    ("face_detection", "dfm_model_path"): (
        "The DeepFaceLab model file (.dfm) that FaceOff uses when the swap model is dfm."
    ),
    ("face_detection", "dfm_face_type"): (
        "Select the face type that you used when you trained the DFM model in DeepFaceLab."
    ),
    ("face_detection", "dfm_morph"): (
        "Only for AMP models. How much of the trained face FaceOff uses. 1 = only the "
        "trained face."
    ),
    ("face_detection", "dfm_color_transfer"): (
        "rct: changes the colour of the new face to match the skin of the target. none: "
        "keeps the colour of the model."
    ),
    ("face_detection", "swap_pixel_boost"): (
        "Swaps the face at a higher resolution in N × N parts. This gives sharper lips and "
        "teeth on faces larger than 256 px. The time increases by N × N."
    ),
    ("face_detection", "keep_original_mouth"): (
        "Keeps the teeth and tongue of the target. The swap model draws teeth at low "
        "resolution, so they can look blurred. Off: FaceOff swaps the whole mouth."
    ),
    ("face_detection", "mouth_retention"): (
        "source: the lips from the face photo, and its teeth when they show. full: the lips "
        "and teeth of the target. auto: the mouth of the target only when it is open or "
        "covered. inner: the teeth of the target only."
    ),
    ("face_detection", "occluder_model"): (
        "xseg: also finds microphones, hands and food at the mouth. It downloads 70 MB "
        "(GPL-3.0 license) on first use. none: FaceOff uses face parsing only."
    ),
    ("face_detection", "occlusion_temporal_smoothing"): (
        "Smooths the face mask from frame to frame in GIF and video. This stops flicker at "
        "the hair edge. 0 = off. Above 0.6, the mask can lag."
    ),
    ("face_detection", "identity_cluster_threshold"): (
        "Sets how Find people groups the faces of a clip into people. Higher: 1 person can "
        "show 2 times. Lower: 2 people can show as 1."
    ),
    ("face_detection", "adaptive_enabled"): (
        "Finds faces in a smaller copy of large frames. This makes detection faster."
    ),
    ("face_detection", "detection_scale"): (
        "The size of that smaller copy, as a part of the original. 0.5 = half the width "
        "and half the height."
    ),
    ("face_detection", "min_resolution"): (
        "FaceOff does not make the copy smaller than this, in pixels. This keeps small "
        "faces large enough to find."
    ),
    # --- Enhancement (RealESRGAN) ---------------------------------------------
    ("enhancement", "default_model"): (
        "The Real-ESRGAN model that FaceOff selects first."
    ),
    ("enhancement", "multi_gpu_enabled"): (
        "For 2 or more GPUs. Divides the frames between all GPUs for the Real-ESRGAN "
        "upscale. HAT and SwinIR always use 1 GPU."
    ),
    ("enhancement", "defaults", "tile_size"): (
        "Upscales large frames in parts of this size, in pixels. Use a smaller value if "
        "the GPU memory is full."
    ),
    ("enhancement", "defaults", "outscale"): (
        "How much larger the upscale makes the output. 2 = 2 times the width and the height."
    ),
    ("enhancement", "defaults", "pre_pad"): (
        "Adds pixels at the edges before the upscale. This stops lines at the tile edges."
    ),
    ("enhancement", "defaults", "use_fp32"): (
        "Uses 32-bit math for the upscale. It uses more GPU memory. Use it if you see "
        "colour bands."
    ),
    ("enhancement", "defaults", "denoise_strength"): (
        "Only for realesr-general-x4v3. 0 = keep the grain. 1 = remove the most noise."
    ),
    # --- Face Restoration (GFPGAN) --------------------------------------------
    ("face_restoration", "enabled_by_default"): (
        "Turns GFPGAN face repair on when FaceOff starts."
    ),
    ("face_restoration", "model_version"): (
        "The GFPGAN version that FaceOff downloads and uses."
    ),
    ("face_restoration", "default_weight"): (
        "The default repair strength. 0 = no repair. 1 = full repair."
    ),
    # --- Streaming Pipeline ---------------------------------------------------
    ("streaming", "enabled"): (
        "Processes video and GIF in parts: read, swap, write. This keeps the memory use "
        "low. Keep it on."
    ),
    ("streaming", "chunk_size"): (
        "The number of frames in each part. A smaller value uses less memory. FaceOff "
        "makes it smaller when the memory is full."
    ),
    ("streaming", "video_face_enhance"): (
        "Runs GFPGAN on each frame in the Real-ESRGAN upscale. It is approx. 2 times "
        "slower. Use Face repair on the Create page instead."
    ),
    ("streaming", "gif_decode_fps"): ("The frame rate at which FaceOff reads a GIF."),
    ("streaming", "hwaccel_decode"): (
        "NVIDIA only. Uses the GPU to read video. If it is not available, FaceOff uses "
        "the CPU."
    ),
    ("streaming", "zero_copy_enabled"): (
        "NVIDIA only. Keeps the video frames on the GPU after FaceOff reads them. This "
        "makes video faster."
    ),
    ("streaming", "nvcodec_decode"): (
        "NVIDIA only. Uses PyNvVideoCodec to read video if it is installed."
    ),
    ("streaming", "nvenc_encode"): (
        "NVIDIA only. Uses the GPU encoder (NVENC) to write video if it is available."
    ),
    ("streaming", "video_codec"): (
        "The encoder that FaceOff uses when no GPU encoder is available. libx264 works "
        "with most players."
    ),
    ("streaming", "video_preset"): (
        "The speed of the software encoder. A slower preset gives a smaller file at the "
        "same quality."
    ),
    ("streaming", "video_crf"): (
        "The quality of the software encoder. A lower value gives better quality and a "
        "larger file. At 18, most people see no difference from the original."
    ),
    # --- Compression & GIF Output ---------------------------------------------
    ("compression", "enabled"): ("Makes the output files smaller after the swap."),
    ("compression", "skip_optimized_video"): (
        "Does not encode a video again if the GPU encoder already made it as H.264."
    ),
    ("compression", "min_image_size_mb"): (
        "FaceOff makes an image smaller only if it is larger than this, in MB."
    ),
    ("gif", "palette_colors"): (
        "The number of colours in the output GIF. 256 is the most that a GIF can have."
    ),
    ("gif", "dither"): (
        "Mixes dots of colour to show more colours. It can look like grain on skin. Off "
        "keeps the frames stable."
    ),
    # --- Logging --------------------------------------------------------------
    ("logging", "log_file"): (f"The file that FaceOff writes its log to. {RESTART}"),
    ("logging", "max_file_size_mb"): (
        "When the log file is this size, in MB, FaceOff starts a new file."
    ),
    ("logging", "backup_count"): ("The number of old log files that FaceOff keeps."),
    ("logging", "console_level"): (
        "The lowest level of lines that show in the terminal. DEBUG shows the most lines."
    ),
    ("logging", "file_level"): (
        "The lowest level of lines that FaceOff writes to the log file."
    ),
    ("logging", "format"): ("The layout of each log line, in Python logging format."),
    ("logging", "date_format"): ("The layout of the time in each log line."),
    ("logging", "terminal_buffer_lines"): (
        "The number of lines that the Logs page keeps."
    ),
    ("logging", "terminal_auto_refresh_sec"): (
        "How often the Logs page shows new lines, in seconds. 0 = only when you push "
        "Refresh."
    ),
    ("logging", "json_format"): (
        "Also writes the log as JSON to a second file. Analysis tools can read this file."
    ),
    ("logging", "json_log_file"): (f"The file for the JSON log. {RESTART}"),
    # --- Model Cache ----------------------------------------------------------
    ("model_cache", "tensorrt_cache_dir"): (
        f"NVIDIA only. The folder where FaceOff keeps TensorRT engines. {RESTART}"
    ),
    ("model_cache", "tensorrt_cache_enabled"): (
        "NVIDIA only. Keeps the TensorRT engines after FaceOff builds them. The next start "
        "is faster."
    ),
    ("model_cache", "tensorrt_timing_cache_enabled"): (
        "NVIDIA only. Keeps the speed tests of TensorRT. FaceOff then builds a new engine "
        "faster after a model or setting change."
    ),
    ("model_cache", "preload_on_startup"): (
        f"Loads the models in the list below when FaceOff starts. The first swap then "
        f"starts faster. {RESTART}"
    ),
    ("model_cache", "preload_models"): (
        f"The models that FaceOff loads at start. Separate the names with commas. {RESTART}"
    ),
    ("model_cache", "preload_enhancement_on_startup"): (
        f"Also loads the default upscale model at start, in the background. {RESTART}"
    ),
    # --- Memory ---------------------------------------------------------------
    ("memory", "auto_clear_cache"): (
        "Releases unused GPU memory between the steps of a job."
    ),
    ("memory", "clear_cache_threshold_mb"): (
        "Before the upscale, FaceOff releases GPU memory if it uses more than this, in MB."
    ),
    ("memory", "mb_per_batch_estimate"): (
        "The GPU memory that FaceOff expects for each frame in a batch, in MB. FaceOff "
        "divides the free memory by this value to select the batch size."
    ),
    ("memory", "release_swap_models_before_enhance"): (
        "Removes the swap models from GPU memory before the upscale. This gives the "
        "upscale more memory."
    ),
    ("memory", "hat_force_tiled_below_free_mb"): (
        "HAT upscales in tiles if less GPU memory than this is free, in MB."
    ),
    ("memory", "hat_oom_min_tile_size"): (
        "When the GPU memory is full, HAT tries again with smaller tiles. This is the "
        "smallest tile size, in pixels."
    ),
    ("memory", "reduce_batch_on_oom"): (
        "Makes the batch smaller and tries again when the GPU memory is full."
    ),
    ("memory", "min_batch_size"): (
        "The smallest batch size. If the GPU memory is full at this size, the job stops "
        "with an error."
    ),
    # --- File Formats ---------------------------------------------------------
    ("file_formats", "images"): (
        "The image file types that FaceOff accepts. Separate them with commas."
    ),
    ("file_formats", "videos"): (
        "The video file types that FaceOff accepts. Separate them with commas."
    ),
    ("file_formats", "gifs"): (
        "The GIF file types that FaceOff accepts. Separate them with commas."
    ),
    # --- Directories ----------------------------------------------------------
    ("directories", "temp_gif_frames"): (
        f"The folder for temporary GIF frames. {RESTART}"
    ),
    ("directories", "temp_gif_enhanced"): (
        f"The folder for temporary upscaled GIF frames. {RESTART}"
    ),
    ("directories", "output"): (f"The folder for the results. {RESTART}"),
    ("directories", "models"): (f"The folder for the downloaded models. {RESTART}"),
    ("directories", "cache"): (f"The folder for cache files. {RESTART}"),
    # --- Cleanup --------------------------------------------------------------
    ("cleanup", "enabled"): (
        "Deletes old temporary files and old results. This setting has no effect at this "
        "time: no part of FaceOff starts the cleanup."
    ),
    ("cleanup", "max_age_hours"): (
        "The cleanup deletes files that are older than this, in hours. This setting has "
        "no effect at this time."
    ),
    # --- Server & Queue -------------------------------------------------------
    ("ui", "server_name"): (
        f"127.0.0.1: only this computer can open FaceOff. 0.0.0.0: other devices on your "
        f"network can open it too. {RESTART}"
    ),
    ("ui", "server_port"): (
        f"The port of the FaceOff page, for example 7860 in http://127.0.0.1:7860. {RESTART}"
    ),
    ("ui", "share"): (
        f"Makes a public Gradio link to FaceOff. Anyone with the link can use FaceOff. "
        f"{RESTART}"
    ),
    ("ui", "layout"): (
        f"studio: one screen with a create panel and a result canvas. classic: the Image, "
        f"GIF and Video tabs. {RESTART}"
    ),
    ("ui", "theme"): (
        "The colours of the classic layout. It has no effect on the studio layout."
    ),
    ("ui", "queue_max_size"): (
        "The number of jobs that can wait. FaceOff refuses more jobs."
    ),
    ("ui", "queue_concurrency_limit"): (
        "The number of jobs that can run at the same time. The studio layout always runs "
        "1 swap at a time."
    ),
    ("ui", "idle_shutdown_minutes"): (
        f"FaceOff stops after this number of minutes without use. It never stops during a "
        f"swap. 0 = never. {RESTART}"
    ),
    # --- In-Memory Model Limits -----------------------------------------------
    ("model_cache_limits", "max_models_per_cache"): (
        "The number of models of each type that FaceOff keeps in memory. When there are "
        "more, FaceOff removes the model that it used the longest time ago."
    ),
    ("model_cache_limits", "eviction_policy"): (
        "lru: FaceOff removes the model that it used the longest time ago. It is the only "
        "option."
    ),
}


def help_for(spec) -> str:
    """The ASD-STE100 help text for a settings field, else its old info text."""
    return HELP.get(tuple(spec.path), getattr(spec, "info", "") or "")
