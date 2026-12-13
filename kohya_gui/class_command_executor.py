import codecs
import itertools
import json
import collections
import subprocess
import sys
import threading
import time
from typing import BinaryIO, Callable, Deque, Dict, List, Optional, TextIO, Tuple

import gradio as gr
from gradio.context import get_blocks_context
import psutil

from .common_gui import output_message
from .custom_logging import setup_logging
from .redaction import redact_command
from .training_status import TrainingStatus

# Set up logging
log = setup_logging()

# How many trailing log lines to attach to a failure summary.
_DEFAULT_LOG_TAIL_LINES = 40

# Bytes read from the child's pipe at a time (read1 returns what is available).
_READ_CHUNK_BYTES = 8192


def tail_lines(text: Optional[str], max_lines: int = _DEFAULT_LOG_TAIL_LINES) -> str:
    """Return the last ``max_lines`` lines of ``text`` (empty-safe)."""
    if not text:
        return ""
    lines = text.splitlines()
    if max_lines <= 0:
        return ""
    return "\n".join(lines[-max_lines:])


def read_log_tail(path: str, max_lines: int = _DEFAULT_LOG_TAIL_LINES) -> str:
    """Read the last ``max_lines`` lines from a log file; empty if missing."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return tail_lines(f.read(), max_lines=max_lines)
    except OSError:
        return ""


def drain_stream_to_buffer(
    stream: BinaryIO,
    buffer: Deque[str],
    *,
    dest: Optional[TextIO] = None,
    on_frame: Optional[Callable[[str, bool], None]] = None,
) -> None:
    """Read bytes from ``stream`` into ``buffer`` by line, echoing to ``dest``.

    Used to tee subprocess output so a short failure tail is available without
    hiding live console logs. Safe to call on a background thread.

    Output is echoed as it arrives and never newline-translated, so a ``\\r``
    redraw (tqdm) stays on one console line. ``buffer`` gets one entry per
    ``\\n``-terminated line: the last ``\\r`` frame of it, not every frame.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""

    def feed(text: str) -> None:
        nonlocal pending
        if not text:
            return
        if dest is not None:
            try:
                dest.write(text)
                dest.flush()
            except (OSError, UnicodeEncodeError):
                # Console gone, or one that cannot show the text (legacy
                # Windows code page): drop it, keep draining.
                pass
        *lines, pending = (pending + text).split("\n")
        for line in lines:
            line = line.rstrip("\r").rsplit("\r", 1)[-1]
            buffer.append(line)
            if on_frame is not None:
                on_frame(line, False)
        if on_frame is not None and pending.strip("\r"):
            on_frame(pending.rstrip("\r").rsplit("\r", 1)[-1], True)
        # A long-lived tqdm bar sends many \r frames and no \n: keep only the
        # last frame (and any trailing \r, so a \r\n split across reads works).
        cut = pending.rstrip("\r").rfind("\r")
        if cut >= 0:
            pending = pending[cut + 1 :]

    try:
        while chunk := stream.read1(_READ_CHUNK_BYTES):
            feed(decoder.decode(chunk))
        feed(decoder.decode(b"", final=True))
        if pending:
            buffer.append(pending.rstrip("\r").rsplit("\r", 1)[-1])
    except (OSError, ValueError):
        # Stream closed underfoot (process exit) — ignore.
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def summarize_training_end(
    returncode: Optional[int],
    *,
    user_stopped: bool = False,
    log_tail: str = "",
) -> Tuple[str, str]:
    """Build a (level, message) pair for end-of-training status.

    Levels: ``info`` or ``error``. User-initiated stop is always reported
    as cancelled (info), even when the OS exit code is non-zero.
    """
    if user_stopped:
        return "info", "Training was stopped by the user."

    if returncode is None:
        return "info", "Training has ended."

    if returncode == 0:
        return "info", "Training has ended successfully (exit code 0)."

    msg = f"Training failed with exit code {returncode}."
    if log_tail and log_tail.strip():
        msg = f"{msg}\n\nLast log lines:\n{log_tail.strip()}"
    return "error", msg


def kill_process_tree(pid: int) -> bool:
    """Kill the process ``pid`` and all its children. True if it was killed.

    Shared by the training tabs (``CommandExecutor``) and the tool tabs
    (``ToolRunner``).
    """
    try:
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
        log.info("The running process has been terminated.")
        return True
    except psutil.NoSuchProcess:
        # Explicitly handle the case where the process does not exist
        log.info(
            "The process does not exist. It might have terminated before the kill command was issued."
        )
    except Exception as e:
        # General exception handling for any other errors
        log.info(f"Error when terminating process: {e}")
    return False


_executor_ids = itertools.count()
# id(root Blocks) -> the executors built in it
_executors: Dict[int, List["CommandExecutor"]] = {}

# Applies the poll's JSON to the page: the status lines and the Start/Stop
# enabled state. Done in the browser, not as component updates: an update
# marks its components pending, which restyles the whole (large) form.
_APPLY_STATUS_JS = """
(text) => {
    let data = {};
    try { data = JSON.parse(text || "{}"); } catch (e) { return []; }
    for (const [key, s] of Object.entries(data)) {
        const host = document.getElementById(`kohya-status-${key}`);
        if (host && host.dataset.kohyaHtml !== s.html) {
            const target = host.querySelector(".prose") || host;
            target.innerHTML = s.html;
            host.dataset.kohyaHtml = s.html;
        }
        const start = document.querySelector(`#kohya-start-${key}`);
        if (start) start.disabled = s.running;
        const stop = document.querySelector(`#kohya-stop-${key}`);
        if (stop) stop.disabled = !s.running;
    }
    return [];
}
"""


def install_status_poll(interval: float = 1.0) -> None:
    """One poll for the whole page, every `interval` seconds: the training
    status of every tab, and new sample images. Call it last, inside the Blocks
    whose tabs built the CommandExecutors."""
    blocks = get_blocks_context()
    if blocks is None:
        return
    executors = _executors.get(id(blocks.root_block), [])
    if not executors:
        return
    status_json = gr.Textbox(visible=False)
    viewers = [e for e in executors if e.samples is not None]
    signatures = [e.samples.signature for e in viewers]

    def poll(shown, *shown_signatures):
        text = json.dumps({e.key: e.snapshot() for e in executors}, sort_keys=True)
        out = [text if text != shown else gr.skip()]
        for executor, previous in zip(viewers, shown_signatures):
            signature = executor.samples.current_signature(
                executor.sample_dir, executor.status.started
            )
            out.append(signature if signature != previous else gr.skip())
        return out

    gr.Timer(interval).tick(
        poll,
        inputs=[status_json] + signatures,
        outputs=[status_json] + signatures,
        show_progress="hidden",
        queue=False,
    )
    # Browser-side only, and only when something changed.
    status_json.change(fn=None, inputs=[status_json], outputs=None, js=_APPLY_STATUS_JS)


class CommandExecutor:
    """
    A class to execute and manage commands.
    """

    def __init__(
        self,
        headless: bool = False,
        status_html: Optional[gr.HTML] = None,
        samples: Optional["SampleViewer"] = None,
    ):
        """
        Initialize the CommandExecutor.

        status_html: where to show the live training status. Without one, the
        status line is put above the buttons.
        samples: a SampleViewer that shows the run's sample images; the caller
        sets `sample_dir` before starting a run.
        """
        self.headless = headless
        self.process = None
        self._stopped_by_user = False
        self._output_lines: Deque[str] = collections.deque(
            maxlen=_DEFAULT_LOG_TAIL_LINES
        )
        self._tee_thread: Optional[threading.Thread] = None
        self.status = TrainingStatus()
        self.samples = samples
        self.sample_dir: Optional[str] = None

        # The status line and the buttons get ids that the page-wide poll
        # (install_status_poll) finds them by.
        self.key = f"run{next(_executor_ids)}"
        if status_html is None:
            status_html = gr.HTML(elem_classes=["kohya-run-status-host"])
        status_html.value = self.status.render_html()
        status_html.elem_id = f"kohya-status-{self.key}"
        self.status_html = status_html

        with gr.Row():
            self.button_run = gr.Button(
                "Start training",
                variant="primary",
                elem_id=f"kohya-start-{self.key}",
            )

            self.button_stop_training = gr.Button(
                "Stop training",
                visible=self.process is not None or headless,
                variant="stop",
                elem_id=f"kohya-stop-{self.key}",
            )

        blocks = get_blocks_context()
        if blocks is not None:  # not when built outside a UI (tests, scripts)
            _executors.setdefault(id(blocks.root_block), []).append(self)

    def snapshot(self) -> dict:
        """What the page shows for this executor; also notices an exit that no
        `wait_for_training_to_end` saw (the page was closed)."""
        running = self.is_running()
        if not running and self.status.state == "running":
            returncode = self.process.poll() if self.process is not None else None
            self.status.finish(returncode, self._stopped_by_user)
        return {"html": self.status.render_html(), "running": running}

    def execute_command(self, run_cmd: str, **kwargs):
        """
        Execute a command if no other command is currently running.

        Parameters:
        - run_cmd (str): The command to execute.
        - **kwargs: Additional keyword arguments to pass to subprocess.Popen.
        """
        if self.process and self.process.poll() is None:
            log.info("The command is already running. Please wait for it to finish.")
        else:
            # Reconstruct the safe command string for display
            log.info(f"Executing command: {redact_command(run_cmd)}")

            self._stopped_by_user = False
            self._output_lines = collections.deque(maxlen=_DEFAULT_LOG_TAIL_LINES)
            self._tee_thread = None

            # Tee child stdout/stderr into a ring buffer (and the console) so
            # failure summaries can include a traceback tail. Skip if the
            # caller already redirected either stream. The pipe stays binary:
            # text mode would turn every tqdm "\r" into a new line (#3607).
            tee_output = "stdout" not in kwargs and "stderr" not in kwargs
            popen_kwargs = dict(kwargs)
            if tee_output:
                popen_kwargs["stdout"] = subprocess.PIPE
                popen_kwargs["stderr"] = subprocess.STDOUT

            # Execute the command securely
            self.status.reset(running=True)
            self.process = subprocess.Popen(run_cmd, **popen_kwargs)
            log.debug("Command executed.")

            if tee_output and self.process.stdout is not None:
                self._tee_thread = threading.Thread(
                    target=drain_stream_to_buffer,
                    args=(self.process.stdout, self._output_lines),
                    kwargs={"dest": sys.stdout, "on_frame": self.status.feed},
                    name="command-executor-tee",
                    daemon=True,
                )
                self._tee_thread.start()

    def kill_command(self):
        """
        Kill the currently running command and its child processes.
        """
        if self.is_running():
            if kill_process_tree(self.process.pid):
                self._stopped_by_user = True
        else:
            self.process = None
            log.info("There is no running process to kill.")

        return gr.Button(visible=True), gr.Button(visible=False or self.headless)

    def _join_tee(self, timeout: float = 2.0) -> None:
        thread = self._tee_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _collect_log_tail(self) -> str:
        """Prefer teed process lines; fall back to GUI setup.log."""
        self._join_tee()
        if self._output_lines:
            return "\n".join(self._output_lines)
        # custom_logging writes the GUI log here (cwd-relative).
        return read_log_tail("setup.log", max_lines=_DEFAULT_LOG_TAIL_LINES)

    def wait_for_training_to_end(self):
        while self.is_running():
            time.sleep(1)
            log.debug("Waiting for training to end...")

        returncode: Optional[int] = None
        if self.process is not None:
            # Ensure returncode is populated after the process has exited.
            returncode = self.process.poll()
            if returncode is None:
                returncode = self.process.returncode

        self.status.finish(returncode, self._stopped_by_user)
        include_tail = returncode not in (None, 0) and not self._stopped_by_user
        log_tail = self._collect_log_tail() if include_tail else ""
        level, message = summarize_training_end(
            returncode,
            user_stopped=self._stopped_by_user,
            log_tail=log_tail,
        )

        if level == "error":
            log.error(message)
            output_message(msg=message, title="Training failed", headless=self.headless)
        else:
            log.info(message)

        return gr.Button(visible=True), gr.Button(visible=False or self.headless)

    def is_running(self):
        """
        Check if the command is currently running.

        Returns:
        - bool: True if the command is running, False otherwise.
        """
        return self.process is not None and self.process.poll() is None
