"""Barramento de eventos thread-safe para Server-Sent Events."""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._lock = threading.Lock()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        with self._lock:
            self._subs.append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [s for s in self._subs if s[1] is not q]

    def publish(self, event: str, data: Any) -> None:
        payload = json.dumps({"event": event, "data": data}, ensure_ascii=False, default=str)
        with self._lock:
            subs = list(self._subs)
        for loop, q in subs:
            def _put(q=q) -> None:
                if not q.full():
                    q.put_nowait(payload)
            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass  # loop fechado
