"""World streaming contract (async chunk lifecycle).

Core owns chunk lifecycle, ownership and async loading; Modules/Projects supply
the streaming policy (linear levels, open-world sectors, etc.) via a
``ChunkSource``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import auto, Enum
from typing import Any, Callable, Optional

from engine.tasks.handles import TaskHandle, TaskState


class ChunkStatus(Enum):
    UNLOADED = auto()
    LOADING = auto()
    LOADED = auto()
    FAILED = auto()
    CANCELLED = auto()


class ChunkSource:
    """Contract for a provider of streamable chunk content."""

    def load_chunk(self, key: str) -> Any:
        """Return the chunk content for ``key`` (runs on a worker)."""
        raise NotImplementedError

    def unload_chunk(self, key: str, data: Any) -> None:
        """Release chunk content (main thread)."""
        return None


class StaticChunkSource(ChunkSource):
    """In-memory chunk source useful for tests and small games."""

    def __init__(self, chunks: dict[str, Any]) -> None:
        self._chunks = dict(chunks)

    def load_chunk(self, key: str) -> Any:
        if key not in self._chunks:
            raise KeyError(f"Unknown chunk: {key}")
        return self._chunks[key]


@dataclass(slots=True)
class _ChunkEntry:
    key: str
    status: ChunkStatus = ChunkStatus.UNLOADED
    data: Any = None
    handle: Optional[TaskHandle] = None
    error: Optional[BaseException] = None


class WorldStreamer:
    """Manages async chunk loading/unloading with main-thread activation."""

    def __init__(
        self,
        world,
        source: ChunkSource,
        tasks,
        *,
        on_chunk_loaded: Optional[Callable[[str, Any], None]] = None,
        on_chunk_unloaded: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.world = world
        self.source = source
        self.tasks = tasks
        self._on_chunk_loaded = on_chunk_loaded
        self._on_chunk_unloaded = on_chunk_unloaded
        self._entries: dict[str, _ChunkEntry] = {}

    @property
    def active_chunks(self) -> tuple[str, ...]:
        return tuple(k for k, e in self._entries.items() if e.status is ChunkStatus.LOADED)

    def status_of(self, key: str) -> ChunkStatus:
        entry = self._entries.get(key)
        return entry.status if entry is not None else ChunkStatus.UNLOADED

    def request_chunk(self, key: str) -> TaskHandle:
        existing = self._entries.get(key)
        if existing is not None and existing.status in (ChunkStatus.LOADING, ChunkStatus.LOADED):
            return existing.handle
        entry = _ChunkEntry(key=key, status=ChunkStatus.LOADING)
        self._entries[key] = entry

        def _on_complete(handle: TaskHandle) -> None:
            if self._entries.get(key) is not entry:
                return
            if handle.state is TaskState.COMPLETED:
                try:
                    data = handle.result
                    entry.data = data
                    entry.status = ChunkStatus.LOADED
                    if self._on_chunk_loaded is not None:
                        self._on_chunk_loaded(key, data)
                except BaseException as exc:  # noqa: BLE001
                    entry.error = exc
                    entry.status = ChunkStatus.FAILED
            elif handle.state is TaskState.CANCELLED:
                entry.status = ChunkStatus.CANCELLED
            else:
                entry.error = handle.exception
                entry.status = ChunkStatus.FAILED

        handle = self.tasks.submit(
            self.source.load_chunk, key, on_complete=_on_complete, pool="io"
        )
        entry.handle = handle
        return handle

    def unload_chunk(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        if entry.handle is not None and entry.status is ChunkStatus.LOADING:
            self.tasks.cancel(entry.handle)
        if entry.status is ChunkStatus.LOADED and entry.data is not None:
            self.source.unload_chunk(key, entry.data)
            if self._on_chunk_unloaded is not None:
                self._on_chunk_unloaded(key)

    def update(self, dt: float) -> None:
        return None

    def shutdown(self) -> None:
        for key in list(self._entries):
            self.unload_chunk(key)


class SingleWorldStreamer(WorldStreamer):
    """Default single-world implementation (one chunk under key ``world``)."""

    DEFAULT_KEY = "world"

    def load_world(self) -> TaskHandle:
        return self.request_chunk(self.DEFAULT_KEY)


__all__ = [
    "ChunkStatus",
    "ChunkSource",
    "StaticChunkSource",
    "WorldStreamer",
    "SingleWorldStreamer",
]
