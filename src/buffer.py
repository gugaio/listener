from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class AudioChunk:
    index: int
    started_at: float
    frame_count: int
    sample_rate: int
    channels: int
    data: bytes

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.sample_rate

    @property
    def size_bytes(self) -> int:
        return len(self.data)


class AudioBuffer:
    def __init__(self, max_duration_seconds: float) -> None:
        if max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be greater than zero")

        self.max_duration_seconds = max_duration_seconds
        self._chunks: deque[AudioChunk] = deque()
        self._total_frames = 0
        self._total_bytes = 0
        self._sample_rate: int | None = None

    def append(self, chunk: AudioChunk) -> int:
        if self._sample_rate is None:
            self._sample_rate = chunk.sample_rate
        elif chunk.sample_rate != self._sample_rate:
            raise ValueError("all chunks in the buffer must use the same sample rate")

        self._chunks.append(chunk)
        self._total_frames += chunk.frame_count
        self._total_bytes += chunk.size_bytes

        return self._trim()

    def snapshot(self) -> list[AudioChunk]:
        return list(self._chunks)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def duration_seconds(self) -> float:
        if not self._sample_rate:
            return 0.0

        return self._total_frames / self._sample_rate

    def _trim(self) -> int:
        trimmed_chunks = 0

        while len(self._chunks) > 1 and self.duration_seconds > self.max_duration_seconds:
            removed = self._chunks.popleft()
            self._total_frames -= removed.frame_count
            self._total_bytes -= removed.size_bytes
            trimmed_chunks += 1

        return trimmed_chunks
