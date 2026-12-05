"""Event bus and SSE broadcaster with 256-event Last-Event-ID replay (S-11) and < 1s shutdown (C-20)."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sse_starlette.event import ServerSentEvent

from fused_engine.schemas import JobEventEnvelope

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

_TERMINAL = {"job.done", "job.failed", "job.cancelled", "job.interrupted", "engine.restarted"}


@dataclass
class EngineEvent:
    event_type: str
    data: dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    seq: int = 0

    def _json_payload(self) -> str:
        return json.dumps({"event_type": self.event_type, "timestamp": self.timestamp, **self.data})

    def to_sse_event(self) -> ServerSentEvent:
        sid = str(self.seq) if self.seq > 0 else None
        return ServerSentEvent(data=self._json_payload(), event=self.event_type, id=sid)


@dataclass(eq=False)
class _Subscriber:
    queue: asyncio.Queue[EngineEvent | None]
    loop: asyncio.AbstractEventLoop
    job_id: str | None = None


class EventBus:
    def __init__(self, queue_maxsize: int = 256, replay_buffer_size: int = 256) -> None:
        self._subscribers: set[_Subscriber] = set()
        self._thread_lock = threading.RLock()
        self._queue_maxsize = queue_maxsize
        self._ring_buffer: deque[EngineEvent] = deque(maxlen=replay_buffer_size)
        self._seq_counter = 0
        self._shutting_down = False

    def get_replay_window(self, last_event_id: int | str | None, job_id: str | None = None) -> tuple[list[EngineEvent], bool]:
        if last_event_id is None:
            return [], False
        try:
            min_seq = int(str(last_event_id).strip())
        except (ValueError, TypeError):
            return [], False
        if min_seq < 0:
            return [], False
        with self._thread_lock:
            snap = list(self._ring_buffer)
            seq_head = self._seq_counter
        oldest_available = snap[0].seq if snap else (seq_head + 1)
        gap_detected = seq_head > min_seq and oldest_available > min_seq + 1
        events = [ev for ev in snap if ev.seq > min_seq and (job_id is None or ev.data.get("job_id") in (None, job_id))]
        return events, gap_detected

    def get_replay_events(self, last_event_id: int | str | None, job_id: str | None = None) -> list[EngineEvent]:
        return self.get_replay_window(last_event_id, job_id=job_id)[0]

    async def subscribe_events(self, job_id: str | None = None, last_event_id: int | str | None = None) -> AsyncGenerator[EngineEvent, None]:
        sub = _Subscriber(asyncio.Queue(maxsize=self._queue_maxsize), asyncio.get_running_loop(), job_id)
        with self._thread_lock:
            if self._shutting_down:
                return
            self._subscribers.add(sub)
            replayed = self.get_replay_events(last_event_id, job_id=job_id)
        try:
            max_seq = max((ev.seq for ev in replayed), default=0)
            for ev in replayed:
                yield ev
            while not self._shutting_down:
                if (item := await sub.queue.get()) is None:
                    break
                if item.seq > max_seq:
                    max_seq = item.seq
                    yield item
        except GeneratorExit:
            pass
        finally:
            with self._thread_lock:
                self._subscribers.discard(sub)

    def publish_sync(self, event_type: str, data: dict[str, Any]) -> EngineEvent:
        ej = data.get("job_id")
        with self._thread_lock:
            self._subscribers.difference_update({s for s in self._subscribers if s.loop.is_closed()})
            self._seq_counter += 1
            ev = EngineEvent(event_type=event_type, data=data, seq=self._seq_counter)
            self._ring_buffer.append(ev)
            for s in list(self._subscribers):
                if (s.job_id in (None, ej) or ej is None) and s.loop.is_running() and not s.loop.is_closed():
                    with suppress(Exception):
                        s.loop.call_soon_threadsafe(self.put_subscriber_event, s.queue, ev)
        return ev

    def publish_job_event(self, event_type: str, job_id: str | None = None, kind: str | None = None, progress: float | None = 0.0, message: str = "", *, step: str | None = None, error: str | None = None, **extra: Any) -> EngineEvent:
        known = {k: v for k, v in extra.items() if k in JobEventEnvelope.model_fields}
        env = JobEventEnvelope(event_type=event_type, job_id=job_id, kind=kind, progress=progress, step=step, message=message, error=error, timestamp=datetime.now(UTC).isoformat(), **known)
        return self.publish_sync(event_type, {**env.model_dump(exclude_unset=True), **{k: v for k, v in extra.items() if k not in JobEventEnvelope.model_fields}})

    def shutdown(self) -> None:
        with self._thread_lock:
            self._shutting_down = True
            for s in list(self._subscribers):
                if s.loop.is_running() and not s.loop.is_closed():
                    with suppress(Exception):
                        s.loop.call_soon_threadsafe(self.put_subscriber_event, s.queue, None)

    def reset(self) -> None:
        with self._thread_lock:
            self._shutting_down = False

    @staticmethod
    def put_subscriber_event(queue: asyncio.Queue[EngineEvent | None], event: EngineEvent | None) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            evicted = False
            dq = getattr(queue, "_queue", None)
            if isinstance(dq, deque) and (prog := next((i for i in dq if i and i.event_type == "job.progress"), None)) is not None:
                dq.remove(prog)
                evicted = True
            elif event is None or event.event_type in _TERMINAL:
                if isinstance(dq, deque) and (non_term := next((i for i in dq if i is not None and i.event_type not in _TERMINAL), None)) is not None:
                    dq.remove(non_term)
                else:
                    with suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                evicted = True
            if evicted:
                with suppress(asyncio.QueueFull):
                    queue.put_nowait(event)


event_bus = EventBus()
