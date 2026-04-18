from array import array
from pathlib import Path
from types import SimpleNamespace
import wave

from config import RecordingConfig
from transcriber import (
    TranscriptEntry,
    TranscriptSubsegment,
    build_parakeet_subsegments,
    extract_wav_segment,
    resolve_asr_model_name,
)


def create_wave_file(path: Path, sample_rate: int = 1000, seconds: int = 1) -> Path:
    samples = array("h", list(range(sample_rate * seconds)))

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())

    return path


def test_extract_wav_segment_writes_expected_frame_count(tmp_path):
    source_path = create_wave_file(tmp_path / "source.wav")
    clip_path = tmp_path / "clip.wav"

    extract_wav_segment(
        audio_path=source_path,
        start_seconds=0.2,
        end_seconds=0.5,
        output_path=clip_path,
    )

    with wave.open(str(clip_path), "rb") as wav_file:
        assert wav_file.getframerate() == 1000
        assert wav_file.getnframes() == 300


def test_transcript_entry_serializes_subsegments():
    entry = TranscriptEntry(
        segment_id=2,
        start_seconds=1.0,
        end_seconds=2.4,
        text="hello world",
        language="en",
        language_probability=0.98,
        subsegments=[
            TranscriptSubsegment(start_seconds=1.0, end_seconds=1.6, text="hello"),
            TranscriptSubsegment(start_seconds=1.7, end_seconds=2.4, text="world"),
        ],
    )

    payload = entry.to_dict()

    assert payload["segment_id"] == 2
    assert payload["text"] == "hello world"
    assert payload["language"] == "en"
    assert payload["language_probability"] == 0.98
    assert payload["subsegments"] == [
        {"start_seconds": 1.0, "end_seconds": 1.6, "text": "hello"},
        {"start_seconds": 1.7, "end_seconds": 2.4, "text": "world"},
    ]


def test_resolve_asr_model_name_uses_engine_defaults():
    assert resolve_asr_model_name(RecordingConfig()) == "mlx-community/parakeet-tdt-0.6b-v3"


def test_build_parakeet_subsegments_offsets_relative_timestamps():
    subsegments = build_parakeet_subsegments(
        start_seconds=12.5,
        sentences=[
            SimpleNamespace(start=0.0, end=0.7, text="ola"),
            SimpleNamespace(start=0.8, end=1.4, text="mundo"),
        ],
    )

    assert [subsegment.to_dict() for subsegment in subsegments] == [
        {"start_seconds": 12.5, "end_seconds": 13.2, "text": "ola"},
        {"start_seconds": 13.3, "end_seconds": 13.9, "text": "mundo"},
    ]
