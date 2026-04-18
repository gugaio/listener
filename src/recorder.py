from __future__ import annotations

import json
import logging
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from buffer import AudioBuffer, AudioChunk
from config import RecordingConfig
from vad import SpeechSegment, VoiceActivityDetector

LOGGER = logging.getLogger(__name__)
SAMPLE_WIDTH_BYTES = 2

try:
    import sounddevice as sd
except ImportError as exc:  # pragma: no cover - depends on local environment
    sd = None
    SOUNDDEVICE_IMPORT_ERROR = exc
else:
    SOUNDDEVICE_IMPORT_ERROR = None


@dataclass(slots=True)
class RecordingResult:
    output_path: str
    segments_path: str
    sample_rate: int
    duration_seconds: float
    frames_written: int
    chunks_processed: int
    buffered_duration_seconds: float
    buffered_chunks: int
    segment_count: int


def _save_segments_metadata(
    segments_path: Path,
    output_path: Path,
    config: RecordingConfig,
    sample_rate: int,
    segments: list[SpeechSegment],
) -> None:
    payload = {
        "audio_path": str(output_path),
        "sample_rate": sample_rate,
        "channels": config.channels,
        "vad": {
            "threshold": config.vad_threshold,
            "min_speech_seconds": config.vad_min_speech_seconds,
            "min_silence_seconds": config.vad_min_silence_seconds,
        },
        "segment_count": len(segments),
        "segments": [segment.to_dict() for segment in segments],
    }

    with segments_path.open("w", encoding="utf-8") as segments_file:
        json.dump(payload, segments_file, indent=2)
        segments_file.write("\n")


def _require_sounddevice():
    if sd is None:
        raise RuntimeError(
            "sounddevice is not installed. Install project dependencies before recording."
        ) from SOUNDDEVICE_IMPORT_ERROR

    return sd


def _resolve_sample_rate(sounddevice_module, config: RecordingConfig) -> int:
    if config.sample_rate is not None:
        return config.sample_rate

    device_info = sounddevice_module.query_devices(device=config.device, kind="input")
    default_sample_rate = int(device_info["default_samplerate"])

    if default_sample_rate <= 0:
        raise RuntimeError("Could not determine a valid sample rate for the input device.")

    return default_sample_rate


def list_input_devices() -> list[dict[str, object]]:
    sounddevice_module = _require_sounddevice()
    devices: list[dict[str, object]] = []

    for index, device in enumerate(sounddevice_module.query_devices()):
        if int(device["max_input_channels"]) <= 0:
            continue

        devices.append(
            {
                "index": index,
                "name": str(device["name"]),
                "channels": int(device["max_input_channels"]),
                "default_sample_rate": int(device["default_samplerate"]),
            }
        )

    return devices


def record_to_wav(config: RecordingConfig) -> RecordingResult:
    sounddevice_module = _require_sounddevice()
    output_path = config.output_path()
    segments_path = config.segments_path(output_path)
    sample_rate = _resolve_sample_rate(sounddevice_module, config)
    device_info = sounddevice_module.query_devices(device=config.device, kind="input")
    device_name = str(device_info["name"])
    audio_buffer = AudioBuffer(max_duration_seconds=config.buffer_seconds)
    vad = VoiceActivityDetector(
        threshold=config.vad_threshold,
        min_speech_seconds=config.vad_min_speech_seconds,
        min_silence_seconds=config.vad_min_silence_seconds,
    )
    segments: list[SpeechSegment] = []

    sounddevice_module.check_input_settings(
        device=config.device,
        channels=config.channels,
        samplerate=sample_rate,
        dtype="int16",
    )

    LOGGER.info("Recording started")
    LOGGER.info("Input device: %s", device_name)
    LOGGER.info("Sample rate: %s Hz | Channels: %s", sample_rate, config.channels)
    LOGGER.info(
        "Chunk size: %s frames | Buffer window: %.1f seconds",
        config.blocksize,
        config.buffer_seconds,
    )
    LOGGER.info(
        "VAD threshold: %.4f | Min speech: %.2fs | Min silence: %.2fs",
        config.vad_threshold,
        config.vad_min_speech_seconds,
        config.vad_min_silence_seconds,
    )
    LOGGER.info("Output file: %s", output_path)

    if config.duration is None:
        LOGGER.info("Recording until Ctrl+C")
    else:
        LOGGER.info("Recording for %.1f seconds", config.duration)

    frames_written = 0
    chunks_processed = 0
    started_at = time.monotonic()

    with sounddevice_module.RawInputStream(
        samplerate=sample_rate,
        blocksize=config.blocksize,
        device=config.device,
        channels=config.channels,
        dtype="int16",
    ) as stream:
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(config.channels)
            wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(sample_rate)

            try:
                while True:
                    if config.duration is not None:
                        elapsed = time.monotonic() - started_at
                        remaining_seconds = config.duration - elapsed

                        if remaining_seconds <= 0:
                            LOGGER.info("Requested duration reached")
                            break

                        remaining_frames = int(remaining_seconds * sample_rate)
                        frames_to_read = min(config.blocksize, max(1, remaining_frames))
                    else:
                        frames_to_read = config.blocksize

                    data, overflowed = stream.read(frames_to_read)
                    frame_count = len(data) // (SAMPLE_WIDTH_BYTES * config.channels)
                    chunk = AudioChunk(
                        index=chunks_processed + 1,
                        started_at=frames_written / sample_rate,
                        frame_count=frame_count,
                        sample_rate=sample_rate,
                        channels=config.channels,
                        data=bytes(data),
                    )
                    trimmed_chunks = audio_buffer.append(chunk)
                    vad_result = vad.process_chunk(chunk)

                    if overflowed:
                        LOGGER.warning("Input overflow detected while recording")

                    wav_file.writeframes(chunk.data)
                    frames_written += chunk.frame_count
                    chunks_processed += 1

                    if LOGGER.isEnabledFor(logging.DEBUG):
                        LOGGER.debug(
                            "Chunk %s received | start=%.3fs | duration=%.3fs | frames=%s | rms=%.4f | speech=%s | buffer=%.3fs/%s chunks",
                            chunk.index,
                            chunk.started_at,
                            chunk.duration_seconds,
                            chunk.frame_count,
                            vad_result.rms,
                            vad_result.is_speech,
                            audio_buffer.duration_seconds,
                            audio_buffer.chunk_count,
                        )
                    elif chunk.index == 1 or chunk.index % config.chunk_log_interval == 0:
                        LOGGER.info(
                            "Chunk %s received | duration=%.3fs | rms=%.4f | speech=%s | written=%.2fs | buffer=%.2fs/%s chunks",
                            chunk.index,
                            chunk.duration_seconds,
                            vad_result.rms,
                            vad_result.is_speech,
                            frames_written / sample_rate,
                            audio_buffer.duration_seconds,
                            audio_buffer.chunk_count,
                        )

                    if trimmed_chunks:
                        LOGGER.debug(
                            "Buffer trimmed %s old chunk(s) | buffer=%.3fs/%s chunks",
                            trimmed_chunks,
                            audio_buffer.duration_seconds,
                            audio_buffer.chunk_count,
                        )

                    if vad_result.segment_started:
                        LOGGER.info(
                            "Speech started | chunk=%s | time=%.3fs | rms=%.4f",
                            chunk.index,
                            chunk.started_at,
                            vad_result.rms,
                        )

                    if vad_result.completed_segment is not None:
                        segments.append(vad_result.completed_segment)
                        LOGGER.info(
                            "Speech segment detected | id=%s | start=%.3fs | end=%.3fs | duration=%.3fs | speech_chunks=%s",
                            vad_result.completed_segment.segment_id,
                            vad_result.completed_segment.start_seconds,
                            vad_result.completed_segment.end_seconds,
                            vad_result.completed_segment.duration_seconds,
                            vad_result.completed_segment.speech_chunks,
                        )
                    elif vad_result.discarded_candidate:
                        LOGGER.debug(
                            "Discarded short speech candidate ending at chunk %s",
                            chunk.index,
                        )
            except KeyboardInterrupt:
                LOGGER.info("Stop requested by user")

    final_segment = vad.flush()
    if final_segment is not None:
        segments.append(final_segment)
        LOGGER.info(
            "Speech segment detected at shutdown | id=%s | start=%.3fs | end=%.3fs | duration=%.3fs | speech_chunks=%s",
            final_segment.segment_id,
            final_segment.start_seconds,
            final_segment.end_seconds,
            final_segment.duration_seconds,
            final_segment.speech_chunks,
        )

    _save_segments_metadata(
        segments_path=segments_path,
        output_path=output_path,
        config=config,
        sample_rate=sample_rate,
        segments=segments,
    )

    duration_seconds = frames_written / sample_rate if sample_rate else 0.0
    LOGGER.info("Recording finished")
    LOGGER.info(
        "Processed %s chunks | Final buffer=%.2fs/%s chunks",
        chunks_processed,
        audio_buffer.duration_seconds,
        audio_buffer.chunk_count,
    )
    LOGGER.info("Saved %s speech segment(s) to %s", len(segments), segments_path)
    LOGGER.info("Saved %.2f seconds to %s", duration_seconds, output_path)

    return RecordingResult(
        output_path=str(output_path),
        segments_path=str(segments_path),
        sample_rate=sample_rate,
        duration_seconds=duration_seconds,
        frames_written=frames_written,
        chunks_processed=chunks_processed,
        buffered_duration_seconds=audio_buffer.duration_seconds,
        buffered_chunks=audio_buffer.chunk_count,
        segment_count=len(segments),
    )
