"""'Shut Down FaceOff' button: stop the server and free GPU memory from the UI."""

import gradio as gr

from utils import server_lifecycle
from utils.config_manager import config

GOODBYE_HTML = (
    '<div class="face-swap-box"><strong>⏻ FaceOff has shut down.</strong><br/>'
    "GPU memory is freed. You can close this tab. To use FaceOff again, start "
    "it from the app menu (or <code>scripts/run-hardware.sh &lt;profile&gt; "
    "--ui</code>).</div>"
)


def _idle_note() -> str:
    minutes = config.get("ui", "idle_shutdown_minutes", default=30) or 0
    if minutes and float(minutes) > 0:
        return (
            f"FaceOff also shuts itself down after {float(minutes):g} minute(s) "
            "with nobody using it (never during a running swap). Change this "
            "under Settings → ui.idle_shutdown_minutes; 0 turns it off."
        )
    return "Idle auto-shutdown is off (Settings → ui.idle_shutdown_minutes)."


def ask_confirm():
    busy = server_lifecycle.busy_jobs() > 0
    warning = (
        "⚠️ A swap is running right now. Shutting down will **stop it** and "
        "the result will be lost."
        if busy
        else "Stop FaceOff and free its GPU memory?"
    )
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(value=warning, visible=True),
    )


def cancel_confirm():
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(value="", visible=False),
    )


def confirm_shutdown():
    server_lifecycle.request_shutdown("Shut Down button in the UI")
    return (
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(value=GOODBYE_HTML, visible=True),
    )


def create_shutdown_controls() -> dict:
    """Build and wire the shut-down row. Call inside the app's gr.Blocks."""
    with gr.Accordion("⏻ Shut Down FaceOff", open=False):
        gr.Markdown(_idle_note())
        shutdown_btn = gr.Button("⏻ Shut Down FaceOff", variant="stop", size="sm")
        with gr.Row(visible=False) as confirm_row:
            confirm_btn = gr.Button("Yes, shut down", variant="stop", size="sm")
            cancel_btn = gr.Button("Cancel", variant="secondary", size="sm")
        message = gr.Markdown(visible=False)
        goodbye = gr.HTML(visible=False)

    shutdown_btn.click(
        ask_confirm, outputs=[shutdown_btn, confirm_row, message], queue=False
    )
    cancel_btn.click(
        cancel_confirm, outputs=[shutdown_btn, confirm_row, message], queue=False
    )
    # Unqueued: must still answer while a long swap occupies the queue.
    confirm_btn.click(
        confirm_shutdown, outputs=[confirm_row, message, goodbye], queue=False
    )

    return {
        "shutdown_btn": shutdown_btn,
        "confirm_btn": confirm_btn,
        "cancel_btn": cancel_btn,
        "confirm_row": confirm_row,
        "message": message,
        "goodbye": goodbye,
    }
