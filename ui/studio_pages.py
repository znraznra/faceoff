"""
Library, Models, Settings and Logs pages of the studio UI.

They use the same back end as the classic tabs (``ui.helpers.gallery_utils``,
``processing.model_manager``, the ``ui.components.settings_tab`` field list
and save logic, and the ``ui.components.terminal_tab`` log buffer), with the
studio layout and ASD-STE100 help text. The classic tabs stay unchanged.
"""

from __future__ import annotations

import html
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from utils.config_manager import config

logger = logging.getLogger("FaceOff")

# ---------------------------------------------------------------------------
# Shared bits
# ---------------------------------------------------------------------------

KINDS = {"Images": "image", "GIFs": "gif", "Videos": "video"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def kind_word(label: str) -> str:
    """ "Images" -> "images", "GIFs" stays "GIFs" (inside a sentence)."""
    return label if label == "GIFs" else label.lower()


def page_head(title: str, text: str) -> str:
    return f'<div class="fo-page-head"><h1>{title}</h1><p>{text}</p></div>'


def note(text: str, kind: str = "") -> str:
    return f'<div class="fo-note {kind}">{text}</div>'


def _esc(value: Any) -> str:
    return html.escape(str(value))


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------

SWAP_NAMES = {
    "hyperswap_1a_256": "HyperSwap 1A",
    "hyperswap_1b_256": "HyperSwap 1B",
    "hyperswap_1c_256": "HyperSwap 1C",
    "ghost_3_256": "GHOST 3",
    "simswap_unofficial_512": "SimSwap 512",
    "inswapper_128": "inswapper 128",
    "dfm": "DeepFaceLab (DFM)",
}
MOUTH_NAMES = {
    "source": "From face photo",
    "full": "Keep target mouth",
    "auto": "Auto",
    "inner": "Keep target teeth",
}


def _short_time(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%b %d · %H:%M")
    except OSError:
        return path.name


def library_counts_html() -> str:
    from ui.helpers.gallery_utils import count_media_files

    counts = count_media_files()
    chips = "".join(
        f'<span class="fo-chip"><b>{counts.get(kind, 0)}</b> '
        f"{kind_word(label) if counts.get(kind, 0) != 1 else kind_word(label)[:-1]}</span>"
        for label, kind in KINDS.items()
    )
    return f'<div class="fo-chips">{chips}</div>'


def library_items(kind_label: str, limit: str) -> List[Tuple[str, str]]:
    """(path, short caption) for the newest files of one kind."""
    from ui.helpers import gallery_utils

    kind = KINDS.get(kind_label, "image")
    try:
        max_files = max(1, int(limit))
    except (TypeError, ValueError):
        max_files = 24
    gallery_utils.clear_gallery_cache(kind)
    getter = {
        "image": gallery_utils.get_image_files,
        "gif": gallery_utils.get_gif_files,
        "video": gallery_utils.get_video_files,
    }[kind]
    files = getter(max_files=max_files)
    return [(path, _short_time(Path(path))) for path, _caption in files]


def library_load(kind_label: str, limit: str):
    items = library_items(kind_label, limit)
    empty = not items
    return (
        gr.update(value=items, selected_index=None, visible=not empty),
        [p for p, _ in items],
        library_counts_html(),
        gr.update(
            value=note(
                f"No {kind_word(kind_label)} yet. Make a swap on the Create page. "
                "The result shows here."
            ),
            visible=empty,
        ),
    ) + library_clear_detail()


def library_clear_detail():
    return (
        None,  # selected path
        gr.update(value=None, visible=False),  # image preview
        gr.update(value=None, visible=False),  # video preview
        note("Select a file to see it and the settings that made it."),
        gr.update(visible=False),  # actions row
        gr.update(value=None),  # download
        gr.update(value="Delete", elem_classes=[]),  # delete button reset
        "",  # armed
    )


def describe_output(path: str) -> str:
    """Settings of one result as an HTML list, in plain words."""
    from utils.output_metadata import load_output_metadata

    p = Path(path)
    meta = load_output_metadata(path) or {}
    s = meta.get("settings", {}) or {}
    swap = meta.get("swap", {}) or {}
    rows: List[Tuple[str, str]] = []
    created = meta.get("created_at")
    if created:
        try:
            created = (
                datetime.fromisoformat(created.replace("Z", "+00:00"))
                .astimezone()
                .strftime("%Y-%m-%d %H:%M")
            )
        except ValueError:
            pass
    rows.append(("Made", created or _short_time(p)))
    try:
        rows.append(("File size", f"{p.stat().st_size / 1024 / 1024:.1f} MB"))
    except OSError:
        pass
    if not meta:
        rows.append(("Settings", "Not recorded. Older files do not have them."))
    else:
        model = SWAP_NAMES.get(swap.get("swap_model"), swap.get("swap_model"))
        rows.append(("Swap model", model or "Not recorded"))
        if swap.get("swap_pixel_boost", 1) and int(swap.get("swap_pixel_boost", 1)) > 1:
            rows.append(("Detail boost", str(swap["swap_pixel_boost"])))
        if s.get("restore_faces"):
            rows.append(
                (
                    "Face repair",
                    f"{s.get('restoration_model', 'GFPGAN')} at "
                    f"{float(s.get('restoration_weight', 0.5)) * 100:.0f} %",
                )
            )
        else:
            rows.append(("Face repair", "Off"))
        if s.get("enhance"):
            rows.append(
                (
                    "Upscale",
                    f"{s.get('enhancement_model', '')} · "
                    f"{s.get('model_display') or s.get('model_name', '')} · "
                    f"{s.get('outscale', '')}×",
                )
            )
        else:
            rows.append(("Upscale", "Off"))
        if "keep_original_mouth" in swap:
            mouth = (
                "Swap whole mouth"
                if not swap["keep_original_mouth"]
                else MOUTH_NAMES.get(
                    swap.get("mouth_retention"), swap.get("mouth_retention")
                )
            )
            rows.append(("Mouth", mouth))
        if "occlusion_mask" in swap:
            occl = "Off"
            if swap["occlusion_mask"]:
                occl = (
                    "Face parsing + XSeg"
                    if swap.get("occluder_model") == "xseg"
                    else "Face parsing"
                )
            rows.append(("Objects in front", occl))
        if s.get("face_mappings"):
            pairs = ", ".join(
                f"person {t + 1} ← face {src + 1}" for src, t in s["face_mappings"]
            )
            rows.append(("Who goes where", pairs))
        rows.append(("Detection confidence", str(s.get("face_confidence", "—"))))
        if s.get("gpu_selection"):
            rows.append(("GPU", str(s["gpu_selection"])))
    body = "".join(f"<dt>{_esc(k)}</dt><dd>{_esc(v)}</dd>" for k, v in rows)
    return f'<div class="fo-detail"><b title="{_esc(p.name)}">{_esc(p.name)}</b><dl>{body}</dl></div>'


def library_select(paths, evt: gr.SelectData):
    try:
        path = paths[evt.index]
    except (IndexError, TypeError):
        return library_clear_detail()
    is_video = Path(path).suffix.lower() in VIDEO_EXT
    return (
        path,
        gr.update(value=None if is_video else path, visible=not is_video),
        gr.update(value=path if is_video else None, visible=is_video),
        describe_output(path),
        gr.update(visible=True),
        gr.update(value=path),
        gr.update(value="Delete", elem_classes=[]),
        "",
    )


def library_delete(path, armed, kind_label, limit):
    """Two-step delete: the first push asks, the second push deletes."""
    from ui.helpers.gallery_utils import delete_file

    if not path:
        return (gr.skip(),) * 12
    if armed != path:
        return (gr.skip(),) * 10 + (
            gr.update(value="Push again to delete", elem_classes=["fo-armed"]),
            path,
        )
    ok, message = delete_file(path, KINDS.get(kind_label, "image"))
    if not ok:
        logger.warning("Library delete failed: %s", message)
    return library_load(kind_label, limit)


def library_delete_all(armed, kind_label, limit):
    from ui.helpers.gallery_utils import delete_all_files

    if armed != kind_label:
        return (
            gr.update(
                value=f"Push again to delete all {kind_word(kind_label)}",
                elem_classes=["fo-armed"],
            ),
            kind_label,
        ) + (gr.skip(),) * 12
    deleted, failed = delete_all_files(KINDS.get(kind_label, "image"))
    logger.info("Library: deleted %d %s (%d failed)", deleted, kind_label, failed)
    return (
        gr.update(value=f"Delete all {kind_word(kind_label)}", elem_classes=[]),
        "",
    ) + library_load(kind_label, limit)


def build_library() -> Dict[str, Any]:
    paths = gr.State([])
    selected = gr.State(None)
    armed = gr.State("")
    armed_all = gr.State("")
    gr.HTML(
        page_head(
            "Library",
            "All files that FaceOff made. Select a file to see it and "
            "the settings that made it.",
        )
    )
    with gr.Row(elem_classes="fo-toolbar"):
        kind = gr.Radio(
            list(KINDS),
            value="Images",
            show_label=False,
            container=False,
            elem_classes="fo-seg-inline",
            interactive=True,
        )
        counts = gr.HTML(library_counts_html(), elem_classes="fo-toolbar-fill")
        limit = gr.Dropdown(
            ["12", "24", "50", "100"],
            value="24",
            show_label=False,
            container=False,
            interactive=True,
            elem_classes="fo-mini-dd",
            min_width=90,
        )
        refresh = gr.Button("Refresh", size="sm", elem_classes="fo-btn", min_width=90)
        delete_all = gr.Button(
            "Delete all images",
            size="sm",
            elem_classes=["fo-btn", "fo-danger"],
            min_width=150,
        )
    with gr.Row(elem_classes="fo-split"):
        with gr.Column(elem_classes="fo-card-col", scale=3, min_width=0):
            empty = gr.HTML(visible=False)
            grid = gr.Gallery(
                show_label=False,
                object_fit="cover",
                height="auto",
                allow_preview=False,
                columns=4,
                elem_id="fo-lib",
                container=False,
            )
        with gr.Column(elem_classes=["fo-card-col", "fo-side"], scale=2, min_width=0):
            preview_img = gr.Image(
                show_label=False,
                visible=False,
                interactive=False,
                container=False,
                elem_classes="fo-lib-preview",
                buttons=["fullscreen"],
            )
            preview_vid = gr.Video(
                show_label=False,
                visible=False,
                interactive=False,
                container=False,
                elem_classes="fo-lib-preview",
            )
            detail = gr.HTML(
                note("Select a file to see it and the settings that made it.")
            )
            with gr.Row(visible=False, elem_classes="fo-actions") as actions:
                download = gr.DownloadButton(
                    "Download", size="sm", elem_classes="fo-btn"
                )
                delete = gr.Button(
                    "Delete", size="sm", elem_classes=["fo-btn", "fo-danger"]
                )

    load_outputs = [
        grid,
        paths,
        counts,
        empty,
        selected,
        preview_img,
        preview_vid,
        detail,
        actions,
        download,
        delete,
        armed,
    ]
    for trigger in (kind.change, limit.change, refresh.click):
        trigger(library_load, [kind, limit], load_outputs, show_progress="hidden")
    kind.change(
        lambda k: (gr.update(value=f"Delete all {kind_word(k)}", elem_classes=[]), ""),
        kind,
        [delete_all, armed_all],
    )
    grid.select(
        library_select,
        paths,
        [selected, preview_img, preview_vid, detail, actions, download, delete, armed],
    )
    delete.click(library_delete, [selected, armed, kind, limit], load_outputs)
    delete_all.click(
        library_delete_all,
        [armed_all, kind, limit],
        [delete_all, armed_all] + load_outputs,
    )
    return {"kind": kind, "limit": limit, "load_outputs": load_outputs}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _file_mb(path: Path) -> Optional[float]:
    try:
        if path.is_file():
            return path.stat().st_size / 1024 / 1024
        if path.is_dir():
            return (
                sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                / 1024
                / 1024
            )
    except OSError:
        return None
    return None


def models_html() -> str:
    """Model cards: required models, then the models that download on first use."""
    from processing.model_manager import get_model_status

    def card(name, use, size, ready, action=""):
        state = (
            '<em class="ok">Ready</em>'
            if ready
            else f'<em class="todo">{action or "Missing"}</em>'
        )
        return (
            f'<div class="fo-model"><b>{_esc(name)}</b><span>{_esc(use)} · {_esc(size)}</span>'
            f"{state}</div>"
        )

    required = []
    uses = {
        "inswapper_128.onnx": "Swap (inswapper 128)",
        "buffalo_l": "Finds faces and their position",
    }
    for name, size, status in get_model_status():
        required.append(
            card(
                name,
                uses.get(name, "Required"),
                size,
                "Missing" not in status,
                "Missing. Push Download.",
            )
        )

    on_use = []
    try:
        from core.hyperswap import SPECS

        sizes = {"ghost_3_256": "850 MB", "simswap_unofficial_512": "240 MB"}
        for spec in SPECS.values():
            mb = _file_mb(spec.model.path)
            label = SWAP_NAMES.get(spec.name, spec.name)
            on_use.append(
                card(
                    label,
                    "Swap",
                    f"{mb:.0f} MB" if mb else sizes.get(spec.name, "400 MB"),
                    mb is not None,
                    "Downloads on first use",
                )
            )
    except Exception as exc:
        logger.debug("Swap model status unavailable: %s", exc)
    try:
        from core.face_occlusion import XSEG_PATH

        mb = _file_mb(XSEG_PATH)
        on_use.append(
            card(
                "XSeg",
                "Finds hands and objects in front of the face",
                f"{mb:.0f} MB" if mb else "70 MB",
                mb is not None,
                "Downloads on first use",
            )
        )
    except Exception as exc:
        logger.debug("XSeg status unavailable: %s", exc)

    return (
        '<div class="fo-sec-title">Required</div>'
        f'<div class="fo-models">{"".join(required)}</div>'
        '<div class="fo-sec-title">Downloads on first use</div>'
        '<p class="fo-note">FaceOff downloads these models the first time a swap needs them. '
        "The face repair and upscale models also download on first use.</p>"
        f'<div class="fo-models">{"".join(on_use)}</div>'
    )


def models_download(selection, force):
    from processing.model_manager import stream_model_download

    last = ""
    for chunk in stream_model_download(selection, force):
        last = chunk
        yield last, gr.skip(), gr.update(interactive=False)
    yield last, models_html(), gr.update(interactive=True)


def build_models() -> Dict[str, Any]:
    from processing.model_manager import (
        AVAILABLE_DOWNLOADS,
        clear_trt_cache,
        get_trt_cache_text,
        request_download_cancel,
        verify_models,
    )

    gr.HTML(
        page_head(
            "Models",
            "FaceOff keeps all models on this computer. "
            "It downloads a model one time and then uses the local copy.",
        )
    )
    with gr.Row(elem_classes="fo-split"):
        with gr.Column(elem_classes="fo-card-col", scale=3, min_width=0):
            cards = gr.HTML(models_html())
            refresh = gr.Button("Refresh", size="sm", elem_classes="fo-btn")
        with gr.Column(elem_classes=["fo-card-col", "fo-side"], scale=2, min_width=0):
            gr.HTML(
                '<div class="fo-sec-title">Download</div>'
                '<p class="fo-note">Downloads the required models now. Use it before you go '
                "offline, or if a model is missing.</p>"
            )
            package = gr.Dropdown(
                list(AVAILABLE_DOWNLOADS),
                value=list(AVAILABLE_DOWNLOADS)[0],
                label="Package",
                interactive=True,
            )
            force = gr.Checkbox(
                False,
                label="Download again",
                interactive=True,
                info="Replaces files that are already on this computer.",
            )
            with gr.Row(elem_classes="fo-actions"):
                start = gr.Button(
                    "Download", size="sm", elem_classes=["fo-btn", "fo-primary"]
                )
                stop = gr.Button("Stop", size="sm", elem_classes="fo-btn")
            log = gr.Textbox(
                show_label=False,
                lines=8,
                max_lines=8,
                interactive=False,
                placeholder="The download progress shows here.",
                elem_classes="fo-mono",
                autoscroll=True,
            )
            gr.HTML('<div class="fo-sec-title">Check</div>')
            with gr.Row(elem_classes="fo-actions"):
                verify = gr.Button("Check files", size="sm", elem_classes="fo-btn")
            verify_out = gr.Markdown(elem_classes="fo-md")
            gr.HTML(
                '<div class="fo-sec-title">TensorRT cache</div>'
                '<p class="fo-note">NVIDIA only. FaceOff keeps built engines here to start '
                "faster. If you clear the cache, FaceOff builds the engines again.</p>"
            )
            cache = gr.Markdown(get_trt_cache_text(), elem_classes="fo-md")
            clear = gr.Button(
                "Clear cache", size="sm", elem_classes=["fo-btn", "fo-danger"]
            )

    refresh.click(models_html, outputs=cards)
    start.click(
        models_download, [package, force], [log, cards, start], show_progress="hidden"
    )
    stop.click(request_download_cancel, queue=False)
    verify.click(verify_models, outputs=verify_out)
    clear.click(lambda: (clear_trt_cache(), models_html()), outputs=[cache, cards])
    return {"cards": cards}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

#: What each section of config.yaml controls (ASD-STE100).
SECTION_TEXT = {
    "Limits & Files": "Sets the largest file, image size and number of GIF frames that FaceOff accepts.",
    "GPU & Performance": "Sets how FaceOff uses the GPU: batch size, workers and memory use.",
    "Face Detection": "Sets how FaceOff finds faces, which swap model it uses, and how it keeps "
    "the mouth and objects in front of the face.",
    "Enhancement (RealESRGAN)": "Sets the default upscale values. The model list is read-only.",
    "Face Restoration (GFPGAN)": "Sets the default face repair values.",
    "Streaming Pipeline": "Sets how FaceOff reads, swaps and writes video in parts. "
    "This keeps the memory use low.",
    "Compression & GIF Output": "Sets the quality and size of the output files.",
    "Logging": "Sets what FaceOff writes to the log and to the Logs page.",
    "Model Cache": "Sets which models FaceOff loads at start and how it keeps built engines.",
    "Memory": "Sets when FaceOff releases memory and how it recovers when the GPU memory is full.",
    "File Formats": "Sets which file types FaceOff accepts.",
    "Directories": "Sets the folders for models, output and temporary files. Restart to apply.",
    "Cleanup": "Sets when FaceOff deletes temporary files.",
    "Server & Queue": "Sets the address, port, layout and the number of jobs that can wait.",
    "In-Memory Model Limits": "Sets how many models FaceOff keeps in memory at the same time.",
    "Model catalogs": "The upscale models that FaceOff knows. You cannot change them here.",
}


def _settings_widget(spec, field_widgets: List[Any]) -> List[Any]:
    """Build the widget(s) for one field; return them (pairs give two)."""
    from ui.components.settings_tab import _build_widget, _Pair
    from ui.settings_help import help_for

    if isinstance(spec, _Pair):
        current = config.get(*spec.path, default=spec.default)
        try:
            w0, h0 = list(current)[:2]
        except (TypeError, ValueError):
            w0, h0 = spec.default
        with gr.Row(elem_classes="fo-pair"):
            made = [
                gr.Number(
                    value=int(w0),
                    minimum=spec.minimum,
                    maximum=spec.maximum,
                    precision=0,
                    label=f"{spec.label}: width",
                    info=help_for(spec),
                    interactive=True,
                ),
                gr.Number(
                    value=int(h0),
                    minimum=spec.minimum,
                    maximum=spec.maximum,
                    precision=0,
                    label=f"{spec.label}: height",
                    interactive=True,
                ),
            ]
    else:
        made = [_build_widget(spec)]
    field_widgets.extend(made)
    return made


def _search_blob(spec) -> str:
    return " ".join(
        [spec.label, getattr(spec, "info", "") or "", ".".join(spec.path)]
    ).lower()


def settings_nav_js(section_names: List[str]) -> str:
    """Browser code: show the chosen section, clear the search."""
    import json

    texts = {name: SECTION_TEXT.get(name, "") for name in section_names}
    return f"""(name) => {{
  const names = {json.dumps(section_names)};
  const texts = {json.dumps(texts)};
  const body = document.querySelector('.fo-setbody');
  if (!body) return;
  body.classList.remove('fo-searching');
  body.querySelectorAll('.fo-setsec').forEach((s) => s.classList.remove('fo-on', 'fo-hit'));
  body.querySelectorAll('.fo-miss').forEach((b) => b.classList.remove('fo-miss'));
  const sec = body.querySelector('.fo-s' + Math.max(0, names.indexOf(name)));
  if (sec) sec.classList.add('fo-on');
  const head = body.querySelector('.fo-setbar .fo-sec');
  if (head) {{
    head.innerHTML = '<b></b><span></span>';
    head.querySelector('b').textContent = name;
    head.querySelector('span').textContent = texts[name] || '';
  }}
  const box = document.querySelector('.fo-setnav .fo-search input, .fo-setnav .fo-search textarea');
  if (box) box.value = '';
  body.scrollIntoView({{block: 'nearest'}});
}}"""


def settings_search_js(section_names: List[str]) -> str:
    """Browser code: filter the fields of all sections by label and help text."""
    import json

    texts = {name: SECTION_TEXT.get(name, "") for name in section_names}
    return SETTINGS_SEARCH_JS.replace("__TEXTS__", json.dumps(texts))


SETTINGS_SEARCH_JS = """(text) => {
  const texts = __TEXTS__;
  const body = document.querySelector('.fo-setbody');
  if (!body) return;
  const q = (text || '').trim().toLowerCase();
  const head = body.querySelector('.fo-setbar .fo-sec');
  const fields = [...body.querySelectorAll('.fo-setsec .block')];
  if (!q) {
    body.classList.remove('fo-searching');
    fields.forEach((f) => f.classList.remove('fo-miss'));
    const sel = document.querySelector('#fo-setnav label.selected');
    const name = sel ? sel.innerText.trim() : '';
    if (head) {
      head.innerHTML = '<b></b><span></span>';
      head.querySelector('b').textContent = name;
      head.querySelector('span').textContent = texts[name] || '';
    }
    return;
  }
  body.classList.add('fo-searching');
  let hits = 0;
  body.querySelectorAll('.fo-setsec').forEach((sec) => {
    let secHits = 0;
    sec.querySelectorAll('.block').forEach((f) => {
      const hit = (f.innerText || '').toLowerCase().includes(q);
      f.classList.toggle('fo-miss', !hit);
      if (hit) secHits++;
    });
    sec.classList.toggle('fo-hit', secHits > 0);
    hits += secHits;
  });
  if (head) {
    head.innerHTML = '<b></b><span></span>';
    head.querySelector('b').textContent = 'Results for "' + q + '"';
    head.querySelector('span').textContent = hits
      ? hits + (hits === 1 ? ' setting' : ' settings') + ' found.'
      : 'No setting matches. Try a shorter word.';
  }
}"""


def build_settings() -> Dict[str, Any]:
    from ui.components.settings_tab import (
        READONLY_TABLES,
        SECTIONS,
        apply_settings_values,
        discard_settings_values,
    )

    section_names = [name for name, _ in SECTIONS] + ["Model catalogs"]
    field_widgets: List[Any] = []

    gr.HTML(
        page_head(
            "Settings",
            "All values in config.yaml. Push Save to write them. Most values apply "
            "to the next swap. Some values apply only after a restart. Their help "
            'text says "Restart FaceOff to apply."',
        )
    )
    with gr.Row(elem_classes="fo-split"):
        with gr.Column(elem_classes=["fo-card-col", "fo-setnav"], scale=1, min_width=0):
            search = gr.Textbox(
                show_label=False,
                placeholder="Find a setting",
                container=False,
                interactive=True,
                elem_classes="fo-search",
            )
            nav = gr.Radio(
                section_names,
                value=section_names[0],
                show_label=False,
                container=False,
                elem_id="fo-setnav",
                interactive=True,
            )
        with gr.Column(
            elem_classes=["fo-card-col", "fo-setbody"], scale=3, min_width=0
        ):
            with gr.Row(elem_classes="fo-setbar"):
                title = gr.HTML(
                    f'<div class="fo-sec"><b>{section_names[0]}</b>'
                    f'<span>{SECTION_TEXT.get(section_names[0], "")}</span></div>',
                    elem_classes="fo-toolbar-fill",
                )
                discard = gr.Button(
                    "Discard changes", size="sm", elem_classes="fo-btn", min_width=130
                )
                save = gr.Button(
                    "Save",
                    size="sm",
                    elem_classes=["fo-btn", "fo-primary"],
                    min_width=90,
                )
            status = gr.HTML(
                note("Change values, then push Save. Discard reads config.yaml again.")
            )
            # Every section stays in the page; CSS shows one, the search can show
            # several. Gradio leaves hidden components out of the page, and a
            # server round trip with one update per field is slow.
            for i, (name, fields) in enumerate(SECTIONS):
                classes = ["fo-setsec", f"fo-s{i}"] + (["fo-on"] if i == 0 else [])
                with gr.Column(elem_classes=classes):
                    for spec in fields:
                        _settings_widget(spec, field_widgets)
                    table = READONLY_TABLES.get(name)
                    if table is not None:
                        gr.JSON(
                            value=config.get(*table, default={}),
                            label="Model list (read-only)",
                        )
            with gr.Column(elem_classes=["fo-setsec", f"fo-s{len(SECTIONS)}"]):
                for title_text, table in READONLY_TABLES.items():
                    if title_text in {n for n, _ in SECTIONS}:
                        continue
                    gr.JSON(value=config.get(*table, default={}), label=title_text)

    def save_values(*values):
        message = apply_settings_values(*values)
        ok = message.startswith("✅")
        return note(_esc(message.lstrip("✅❌ ").strip()), "" if ok else "warn")

    def discard_values():
        values = discard_settings_values()
        return values[:-1] + [
            note("FaceOff read config.yaml again. Your changes are gone.")
        ]

    nav.change(None, inputs=nav, js=settings_nav_js(section_names))
    search.change(None, inputs=search, js=settings_search_js(section_names))
    save.click(save_values, field_widgets, status)
    discard.click(discard_values, outputs=field_widgets + [status])
    return {"field_widgets": field_widgets}


# ---------------------------------------------------------------------------
# Logs
# ---------------------------------------------------------------------------

LOG_LEVELS = {"All": "DEBUG", "Info": "INFO", "Warnings": "WARNING", "Errors": "ERROR"}


def logs_view(level_label: str, text: str) -> Tuple[str, str]:
    from ui.components.terminal_tab import terminal_handler

    level = LOG_LEVELS.get(level_label, "DEBUG")
    lines = (
        terminal_handler.get_logs()
        if level == "DEBUG"
        else terminal_handler.get_logs_at_or_above(level)
    )
    if text:
        needle = text.lower()
        lines = [line for line in lines if needle in line.lower()]
    counts = terminal_handler.get_level_counts()
    chips = "".join(
        f'<span class="fo-chip fo-lv-{name.lower()}"><b>{counts.get(name, 0)}</b> {name.lower()}</span>'
        for name in ("INFO", "WARNING", "ERROR")
    )
    body = (
        "\n".join(lines)
        if lines
        else (
            "No lines match."
            if text
            else "No log lines yet. The lines show here when FaceOff works."
        )
    )
    return (
        body,
        f'<div class="fo-chips">{chips}<span class="fo-chip">{len(lines)} shown</span></div>',
    )


def logs_tick(live, level_label, text):
    if not live:
        return gr.skip(), gr.skip()
    return logs_view(level_label, text)


def build_logs() -> Dict[str, Any]:
    from ui.components.terminal_tab import clear_terminal_logs, download_terminal_logs

    seconds = float(config.get("logging", "terminal_auto_refresh_sec", default=2) or 2)
    gr.HTML(
        page_head(
            "Logs",
            "What FaceOff does, line by line. Use it to find the cause of a problem.",
        )
    )
    with gr.Row(elem_classes="fo-toolbar"):
        level = gr.Radio(
            list(LOG_LEVELS),
            value="All",
            show_label=False,
            container=False,
            elem_classes="fo-seg-inline",
            interactive=True,
        )
        search = gr.Textbox(
            show_label=False,
            placeholder="Find text",
            container=False,
            interactive=True,
            elem_classes=["fo-search", "fo-toolbar-fill"],
        )
        live = gr.Checkbox(
            True,
            label="Live",
            container=False,
            interactive=True,
            elem_classes="fo-live",
            min_width=80,
        )
        refresh = gr.Button("Refresh", size="sm", elem_classes="fo-btn", min_width=90)
        download = gr.DownloadButton(
            "Download", size="sm", elem_classes="fo-btn", min_width=100
        )
        clear = gr.Button(
            "Clear", size="sm", elem_classes=["fo-btn", "fo-danger"], min_width=80
        )
    first_body, first_stats = logs_view("All", "")
    stats = gr.HTML(first_stats)
    box = gr.Textbox(
        first_body,
        show_label=False,
        lines=24,
        max_lines=24,
        interactive=False,
        autoscroll=True,
        elem_id="fo-logbox",
        elem_classes="fo-mono",
        buttons=["copy"],
    )

    for trigger in (level.change, search.change, refresh.click):
        trigger(logs_view, [level, search], [box, stats], show_progress="hidden")
    # Timer-only handler: passive for the idle watchdog.
    # Off until the Logs page opens (studio_app turns it on and off with the nav).
    timer = gr.Timer(seconds, active=False)
    timer.tick(logs_tick, [live, level, search], [box, stats], show_progress="hidden")
    download.click(download_terminal_logs, outputs=download)
    clear.click(
        lambda lv, t: (clear_terminal_logs(), logs_view(lv, t))[1],
        [level, search],
        [box, stats],
    )
    return {
        "box": box,
        "timer": timer,
        "level": level,
        "search": search,
        "stats": stats,
    }
