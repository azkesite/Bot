from __future__ import annotations

import asyncio
import threading

from rich.console import Console


class InputReader:
    """阻塞 input 只存在于守护线程，通过 Queue 唤醒 asyncio Runtime。"""

    def __init__(self, queue: asyncio.Queue[str], console: Console) -> None:
        self._queue = queue
        self._console = console
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._read_loop,
            args=(loop,),
            name="cli-input-reader",
            daemon=True,
        )
        self._thread.start()

    def _read_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        while not self._stop_event.is_set():
            try:
                text = self._console.input("[bold cyan]你 > [/]")
            except (EOFError, KeyboardInterrupt):
                text = "/exit"
            if self._stop_event.is_set():
                break
            try:
                loop.call_soon_threadsafe(self._queue.put_nowait, text)
            except RuntimeError:
                break
            if text.strip().lower() in {"/exit", "/quit"}:
                break

    def stop(self) -> None:
        # 标记停止；线程是 daemon，若正阻塞于系统 input，不会阻碍进程释放。
        self._stop_event.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.2)
