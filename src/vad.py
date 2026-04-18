from __future__ import annotations

import math
from dataclasses import dataclass

from buffer import AudioChunk


@dataclass(slots=True)
class SpeechSegment:
    segment_id: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    speech_chunks: int
    average_rms: float
    max_rms: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "segment_id": self.segment_id,
            "start_seconds": round(self.start_seconds, 3),
            "end_seconds": round(self.end_seconds, 3),
            "duration_seconds": round(self.duration_seconds, 3),
            "speech_chunks": self.speech_chunks,
            "average_rms": round(self.average_rms, 5),
            "max_rms": round(self.max_rms, 5),
        }


@dataclass(slots=True)
class ChunkVADResult:
    chunk_index: int
    rms: float
    is_speech: bool
    segment_started: bool = False
    completed_segment: SpeechSegment | None = None
    discarded_candidate: bool = False


def calculate_normalized_rms(data: bytes) -> float:
    if not data:
        return 0.0

    samples = memoryview(data).cast("h")

    if not samples:
        return 0.0

    square_sum = sum(sample * sample for sample in samples)
    mean_square = square_sum / len(samples)
    return math.sqrt(mean_square) / 32768.0


class VoiceActivityDetector:
    def __init__(
        self,
        threshold: float,
        min_speech_seconds: float,
        min_silence_seconds: float,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if min_speech_seconds <= 0:
            raise ValueError("min_speech_seconds must be greater than zero")
        if min_silence_seconds <= 0:
            raise ValueError("min_silence_seconds must be greater than zero")

        self.threshold = threshold
        self.min_speech_seconds = min_speech_seconds
        self.min_silence_seconds = min_silence_seconds

        self._active_start: float | None = None
        self._last_speech_end: float | None = None
        self._speech_chunks = 0
        self._speech_rms_total = 0.0
        self._speech_rms_max = 0.0
        self._next_segment_id = 1

    def process_chunk(self, chunk: AudioChunk) -> ChunkVADResult:
        chunk_end = chunk.started_at + chunk.duration_seconds
        rms = calculate_normalized_rms(chunk.data)
        is_speech = rms >= self.threshold
        segment_started = False
        completed_segment = None
        discarded_candidate = False

        if is_speech:
            if self._active_start is None:
                self._active_start = chunk.started_at
                self._speech_chunks = 0
                self._speech_rms_total = 0.0
                self._speech_rms_max = 0.0
                segment_started = True

            self._last_speech_end = chunk_end
            self._speech_chunks += 1
            self._speech_rms_total += rms
            self._speech_rms_max = max(self._speech_rms_max, rms)
        elif self._active_start is not None and self._last_speech_end is not None:
            silence_seconds = chunk_end - self._last_speech_end
            if silence_seconds >= self.min_silence_seconds:
                completed_segment, discarded_candidate = self._finalize_active_segment()

        return ChunkVADResult(
            chunk_index=chunk.index,
            rms=rms,
            is_speech=is_speech,
            segment_started=segment_started,
            completed_segment=completed_segment,
            discarded_candidate=discarded_candidate,
        )

    def flush(self) -> SpeechSegment | None:
        if self._active_start is None or self._last_speech_end is None:
            return None

        completed_segment, _discarded = self._finalize_active_segment()
        return completed_segment

    def _finalize_active_segment(self) -> tuple[SpeechSegment | None, bool]:
        if self._active_start is None or self._last_speech_end is None:
            return None, False

        duration_seconds = self._last_speech_end - self._active_start
        should_keep = duration_seconds >= self.min_speech_seconds
        completed_segment = None

        if should_keep:
            average_rms = self._speech_rms_total / self._speech_chunks
            completed_segment = SpeechSegment(
                segment_id=self._next_segment_id,
                start_seconds=self._active_start,
                end_seconds=self._last_speech_end,
                duration_seconds=duration_seconds,
                speech_chunks=self._speech_chunks,
                average_rms=average_rms,
                max_rms=self._speech_rms_max,
            )
            self._next_segment_id += 1

        self._active_start = None
        self._last_speech_end = None
        self._speech_chunks = 0
        self._speech_rms_total = 0.0
        self._speech_rms_max = 0.0

        return completed_segment, not should_keep
