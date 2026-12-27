"""
Server lifetime: the UI's Shut Down button and the idle auto-shutdown.

FaceOff keeps GPU models loaded, so a forgotten server holds VRAM and RAM
indefinitely. Two ways out:

* ``request_shutdown`` - the "Shut Down FaceOff" button. Cancels a running job,
  then stops the process the same way Ctrl+C / the launcher's --stop does
  (SIGTERM → main.py's cleanup handler).
* ``start_idle_watchdog`` - stops the server after ``ui.idle_shutdown_minutes``
  without user activity, but never while a swap or face scan is running.

Activity is any UI event a person triggers (clicks, uploads, edits). Timer
ticks such as the Terminal tab's log refresh are ignored, otherwise an open
browser tab would keep the server alive forever.
"""

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterable, Optional, Set

logger = logging.getLogger("FaceOff")

# After SIGTERM, give cleanup this long before forcing the exit.
FORCE_EXIT_AFTER_SEC = 20.0

_lock = threading.Lock()
_last_activity = time.monotonic()
_busy_jobs = 0
_shutdown_requested = threading.Event()
_passive_fn_ids: Set[int] = set()


# ---------------------------------------------------------------------------
# Activity and busy tracking
# ---------------------------------------------------------------------------


def touch() -> None:
    """Record user activity (resets the idle countdown)."""
    global _last_activity
    with _lock:
        _last_activity = time.monotonic()


def idle_seconds() -> float:
    with _lock:
        return time.monotonic() - _last_activity


def busy_jobs() -> int:
    with _lock:
        return _busy_jobs


@contextmanager
def busy():
    """Mark long work (swap, scan) so the idle watchdog never interrupts it."""
    global _busy_jobs
    with _lock:
        _busy_jobs += 1
    try:
        yield
    finally:
        with _lock:
            _busy_jobs -= 1
        touch()  # the idle countdown starts when the work ends


def set_passive_fn_ids(fn_ids: Iterable[int]) -> None:
    """Event handler ids that are not user activity (timer ticks)."""
    global _passive_fn_ids
    _passive_fn_ids = set(int(i) for i in fn_ids)


def passive_fn_ids_for(blocks) -> Set[int]:
    """Ids of a Gradio app's handlers fired by timers rather than people."""
    ids = set()
    for fn_id, block_fn in getattr(blocks, "fns", {}).items():
        targets = getattr(block_fn, "targets", None) or []
        if targets and all(event == "tick" for _, event in targets):
            ids.add(int(fn_id))
    return ids


def is_user_event(body: bytes) -> bool:
    """Does a /queue/join request body come from a person (not a timer)?"""
    try:
        fn_index = json.loads(body or b"{}").get("fn_index")
    except (ValueError, AttributeError):
        return True
    return fn_index is None or int(fn_index) not in _passive_fn_ids


class ActivityMiddleware:
    """ASGI middleware: user-triggered event joins and uploads reset the idle timer."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path.endswith("/upload"):
            touch()
            return await self.app(scope, receive, send)
        if not path.endswith("/queue/join"):
            return await self.app(scope, receive, send)

        # Event joins are small JSON bodies: read once, then replay downstream.
        chunks = []
        more = True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                return await self.app(scope, _replay([message]), send)
            chunks.append(message.get("body", b""))
            more = message.get("more_body", False)
        body = b"".join(chunks)
        if is_user_event(body):
            touch()
        replayed = [{"type": "http.request", "body": body, "more_body": False}]
        return await self.app(scope, _replay(replayed, receive), send)


def _replay(messages, receive=None):
    pending = list(messages)

    async def _receive():
        if pending:
            return pending.pop(0)
        if receive is not None:
            return await receive()
        return {"type": "http.disconnect"}

    return _receive


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------


def shutdown_requested() -> bool:
    return _shutdown_requested.is_set()


def _default_terminate() -> None:
    os.kill(os.getpid(), signal.SIGTERM)
    # If cleanup or a stuck thread keeps the interpreter alive, still go.
    killer = threading.Timer(FORCE_EXIT_AFTER_SEC, lambda: os._exit(0))
    killer.daemon = True
    killer.start()


def request_shutdown(
    reason: str,
    delay: float = 1.5,
    terminate: Optional[Callable[[], None]] = None,
) -> bool:
    """
    Stop the server after ``delay`` seconds (time for the UI to show a
    goodbye message). Cancels a running job first. Returns False if a
    shutdown is already on its way.
    """
    if _shutdown_requested.is_set():
        return False
    _shutdown_requested.set()
    logger.info("Shutting down FaceOff: %s", reason)
    try:
        from processing.job_control import request_job_cancel

        if busy_jobs():
            request_job_cancel()
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("Job cancel before shutdown failed: %s", exc)

    timer = threading.Timer(delay, terminate or _default_terminate)
    timer.daemon = True
    timer.start()
    return True


# Run by a helper process: wait for the old server to exit, then start it again.
_RELAUNCH_CODE = r"""
import os, subprocess, sys, time

pid, cwd, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]


def alive(p):
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, p)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(p, 0)
    except OSError:
        return False
    return True


deadline = time.time() + 90
while alive(pid) and time.time() < deadline:
    time.sleep(0.5)
time.sleep(1.0)  # let the OS release the port
subprocess.Popen(cmd, cwd=cwd)
"""


def relaunch_command() -> list:
    """The command that started this server (same interpreter and arguments)."""
    return [sys.executable, *sys.argv]


def _restart_terminate() -> None:
    """Start the relaunch helper, then stop this process as for a shutdown."""
    cmd = relaunch_command()
    try:
        subprocess.Popen(
            [sys.executable, "-c", _RELAUNCH_CODE, str(os.getpid()), os.getcwd(), *cmd],
            cwd=os.getcwd(),
            close_fds=True,
        )
        logger.info("Restart helper started; it runs: %s", " ".join(cmd))
    except Exception as exc:
        logger.error("Could not start the restart helper: %s", exc)
    _default_terminate()


def request_restart(reason: str, delay: float = 1.5) -> bool:
    """
    Stop the server like ``request_shutdown`` (running job cancelled, models
    released), then start it again with the same command, folder and
    environment. Returns False if a shutdown or restart is already on its way.
    """
    logger.info("Restart requested: %s", reason)
    return request_shutdown(
        f"restart ({reason})", delay=delay, terminate=_restart_terminate
    )


def start_idle_watchdog(
    idle_minutes: float,
    check_every: float = 30.0,
    on_idle: Optional[Callable[[str], object]] = None,
) -> Optional[threading.Thread]:
    """Shut down after ``idle_minutes`` without activity; 0 or less disables."""
    if not idle_minutes or idle_minutes <= 0:
        logger.info("Idle auto-shutdown disabled")
        return None
    limit = float(idle_minutes) * 60.0
    on_idle = on_idle or (lambda reason: request_shutdown(reason, delay=0.0))
    touch()

    def _watch():
        while not _shutdown_requested.wait(check_every):
            if busy_jobs() == 0 and idle_seconds() >= limit:
                on_idle(f"no activity for {idle_minutes:g} minute(s)")
                return

    thread = threading.Thread(target=_watch, name="idle-shutdown", daemon=True)
    thread.start()
    logger.info("Idle auto-shutdown after %g minute(s) without activity", idle_minutes)
    return thread
