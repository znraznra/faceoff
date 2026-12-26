"""Tests for the Shut Down button and the idle auto-shutdown."""

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from utils import server_lifecycle as lc


@pytest.fixture(autouse=True)
def fresh_state():
    lc._shutdown_requested.clear()
    lc._busy_jobs = 0
    lc.set_passive_fn_ids([])
    lc.touch()
    yield
    lc._shutdown_requested.clear()
    lc._busy_jobs = 0
    lc.set_passive_fn_ids([])


class TestActivity:
    def test_touch_resets_idle(self):
        lc._last_activity = time.monotonic() - 100
        assert lc.idle_seconds() >= 100
        lc.touch()
        assert lc.idle_seconds() < 1

    def test_busy_counts_and_touches_when_done(self):
        lc._last_activity = time.monotonic() - 100
        with lc.busy():
            assert lc.busy_jobs() == 1
        assert lc.busy_jobs() == 0
        assert lc.idle_seconds() < 1

    def test_busy_released_on_error(self):
        with pytest.raises(RuntimeError):
            with lc.busy():
                raise RuntimeError("boom")
        assert lc.busy_jobs() == 0

    def test_timer_ticks_are_not_user_events(self):
        lc.set_passive_fn_ids([7])
        assert lc.is_user_event(json.dumps({"fn_index": 3}).encode())
        assert not lc.is_user_event(json.dumps({"fn_index": 7}).encode())
        assert lc.is_user_event(b"not json")

    def test_passive_ids_from_blocks(self):
        blocks = SimpleNamespace(
            fns={
                1: SimpleNamespace(targets=[(10, "tick")]),
                2: SimpleNamespace(targets=[(11, "click")]),
                3: SimpleNamespace(targets=[(10, "tick"), (12, "change")]),
            }
        )
        assert lc.passive_fn_ids_for(blocks) == {1}

    def test_terminal_tab_timer_is_passive_in_real_app(self):
        """The real app's log-refresh timer must not count as activity."""
        import gradio as gr

        from ui.components.terminal_tab import create_terminal_tab

        with patch(
            "ui.components.terminal_tab._auto_refresh_seconds", return_value=2.0
        ):
            with gr.Blocks() as demo:
                create_terminal_tab()
        passive = lc.passive_fn_ids_for(demo)
        assert len(passive) == 1
        assert len(demo.fns) > 1


class TestMiddleware:
    def _run(self, path, body, method="POST"):
        seen = {}

        async def app(scope, receive, send):
            msg = await receive()
            seen["body"] = msg.get("body")

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        mw = lc.ActivityMiddleware(app)
        scope = {"type": "http", "method": method, "path": path}
        asyncio.run(mw(scope, receive, None))
        return seen

    def test_user_event_touches_and_body_passes_through(self):
        lc._last_activity = time.monotonic() - 100
        body = json.dumps({"fn_index": 3}).encode()
        seen = self._run("/gradio_api/queue/join", body)
        assert seen["body"] == body
        assert lc.idle_seconds() < 1

    def test_timer_event_does_not_touch(self):
        lc.set_passive_fn_ids([9])
        lc._last_activity = time.monotonic() - 100
        body = json.dumps({"fn_index": 9}).encode()
        seen = self._run("/gradio_api/queue/join", body)
        assert seen["body"] == body
        assert lc.idle_seconds() >= 100

    def test_upload_touches(self):
        lc._last_activity = time.monotonic() - 100
        self._run("/gradio_api/upload", b"xx")
        assert lc.idle_seconds() < 1

    def test_other_requests_ignored(self):
        lc._last_activity = time.monotonic() - 100
        self._run("/gradio_api/heartbeat/abc", b"", method="GET")
        assert lc.idle_seconds() >= 100


class TestShutdown:
    def test_request_shutdown_terminates_once(self):
        called = threading.Event()
        assert lc.request_shutdown("test", delay=0.0, terminate=called.set)
        assert called.wait(2)
        assert lc.shutdown_requested()
        assert not lc.request_shutdown("again", delay=0.0, terminate=called.set)

    def test_running_job_is_cancelled_first(self):
        with patch("processing.job_control.request_job_cancel") as cancel:
            with lc.busy():
                lc.request_shutdown("test", delay=0.0, terminate=lambda: None)
        cancel.assert_called_once()

    def test_idle_job_not_cancelled(self):
        with patch("processing.job_control.request_job_cancel") as cancel:
            lc.request_shutdown("test", delay=0.0, terminate=lambda: None)
        cancel.assert_not_called()


class TestIdleWatchdog:
    def test_disabled_with_zero(self):
        assert lc.start_idle_watchdog(0) is None

    def test_fires_after_idle(self):
        fired = threading.Event()
        lc.start_idle_watchdog(0.001, check_every=0.02, on_idle=lambda r: fired.set())
        assert fired.wait(2)

    def test_waits_while_busy(self):
        fired = threading.Event()
        with lc.busy():
            lc.start_idle_watchdog(
                0.001, check_every=0.02, on_idle=lambda r: fired.set()
            )
            assert not fired.wait(0.3)
        assert fired.wait(2)
        lc._shutdown_requested.set()  # stop any watcher thread


class TestShutdownButton:
    def test_confirm_warns_about_running_swap(self):
        from ui.components import shutdown_controls as sc

        _, _, msg = sc.ask_confirm()
        assert "free its GPU memory" in msg["value"]
        with lc.busy():
            _, _, msg = sc.ask_confirm()
        assert "swap is running" in msg["value"]

    def test_confirm_shuts_down(self):
        from ui.components import shutdown_controls as sc

        with patch.object(sc.server_lifecycle, "request_shutdown") as req:
            _, _, goodbye = sc.confirm_shutdown()
        req.assert_called_once()
        assert "has shut down" in goodbye["value"]

    def test_swap_wrapper_marks_busy(self):
        from ui.helpers.controls import swap_with_button_toggle

        seen = {}

        def fn(*args, progress=None):
            seen["busy"] = lc.busy_jobs()
            return "ok"

        list(swap_with_button_toggle(fn)())
        assert seen["busy"] == 1
        assert lc.busy_jobs() == 0
