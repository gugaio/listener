from __future__ import annotations

import json
import logging
import math
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

from config import DEFAULT_PARAKEET_MODEL, RecordingConfig

LOGGER = logging.getLogger(__name__)

try:
    from parakeet_mlx import from_pretrained
except ImportError as exc:  # pragma: no cover - depends on local environment
    from_pretrained = None
    PARAKEET_MLX_IMPORT_ERROR = exc
else:
    PARAKEET_MLX_IMPORT_ERROR = None


@dataclass(slots=True)
class TranscriptSubsegment:
    start_seconds: float
    end_seconds: float
    text: str

    def to_dict(self) -> dict[str, float | str]:
        return {
            "start_seconds": round(self.start_seconds, 3),
            "end_seconds": round(self.end_seconds, 3),
            "text": self.text,
        }


@dataclass(slots=True)
class TranscriptEntry:
    segment_id: int
    start_seconds: float
    end_seconds: float
    text: str
    language: str | None
    language_probability: float | None
    subsegments: list[TranscriptSubsegment]

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "segment_id": self.segment_id,
            "start_seconds": round(self.start_seconds, 3),
            "end_seconds": round(self.end_seconds, 3),
            "text": self.text,
            "subsegments": [subsegment.to_dict() for subsegment in self.subsegments],
        }

        if self.language is not None:
            payload["language"] = self.language

        if self.language_probability is not None:
            payload["language_probability"] = round(self.language_probability, 5)

        return payload


@dataclass(slots=True)
class TranscriptResult:
    transcript_path: str
    entry_count: int
    detected_language: str | None
    model_name: str


def _require_parakeet_mlx():
    if from_pretrained is None:
        raise RuntimeError(
            "parakeet-mlx is not installed. Install project dependencies before transcribing with the Parakeet backend."
        ) from PARAKEET_MLX_IMPORT_ERROR

    return from_pretrained


def _load_segments(segments_path: Path) -> list[dict[str, object]]:
    with segments_path.open("r", encoding="utf-8") as segments_file:
        payload = json.load(segments_file)

    return list(payload.get("segments", []))


def extract_wav_segment(
    audio_path: Path,
    start_seconds: float,
    end_seconds: float,
    output_path: Path,
) -> Path:
    if end_seconds <= start_seconds:
        raise ValueError("end_seconds must be greater than start_seconds")

    with wave.open(str(audio_path), "rb") as source_wav:
        sample_rate = source_wav.getframerate()
        start_frame = max(0, int(start_seconds * sample_rate))
        end_frame = min(source_wav.getnframes(), math.ceil(end_seconds * sample_rate))
        frame_count = end_frame - start_frame

        if frame_count <= 0:
            raise ValueError("segment produced no frames")

        source_wav.setpos(start_frame)
        frames = source_wav.readframes(frame_count)

        with wave.open(str(output_path), "wb") as target_wav:
            target_wav.setnchannels(source_wav.getnchannels())
            target_wav.setsampwidth(source_wav.getsampwidth())
            target_wav.setframerate(sample_rate)
            target_wav.writeframes(frames)

    return output_path


def resolve_asr_model_name(config: RecordingConfig) -> str:
    if config.asr_model:
        return config.asr_model

    return DEFAULT_PARAKEET_MODEL


def build_parakeet_subsegments(
    start_seconds: float,
    sentences: list[object],
) -> list[TranscriptSubsegment]:
    subsegments: list[TranscriptSubsegment] = []

    for sentence in sentences:
        text = str(getattr(sentence, "text", "")).strip()
        if not text:
            continue

        subsegments.append(
            TranscriptSubsegment(
                start_seconds=start_seconds + float(getattr(sentence, "start")),
                end_seconds=start_seconds + float(getattr(sentence, "end")),
                text=text,
            )
        )

    return subsegments


class AudioTranscriber:
    def __init__(self, config: RecordingConfig) -> None:
        self.config = config
        self._model = None
        self._model_name = resolve_asr_model_name(config)
        self._detected_language: str | None = None

    def transcribe_recording(self, audio_path: Path, segments_path: Path) -> TranscriptResult:
        transcript_path = self.config.transcript_path(audio_path)
        segment_records = _load_segments(segments_path)
        entries: list[TranscriptEntry] = []

        LOGGER.info("Transcription started")
        LOGGER.info("ASR engine: parakeet")
        LOGGER.info("ASR model: %s", self._model_name)

        if segment_records:
            with tempfile.TemporaryDirectory(prefix="meeting-listener-") as temp_dir:
                temp_dir_path = Path(temp_dir)

                for segment_record in segment_records:
                    entry = self._transcribe_segment_record(
                        audio_path=audio_path,
                        segment_record=segment_record,
                        temp_dir=temp_dir_path,
                    )
                    entries.append(entry)
                    LOGGER.info(
                        "Transcript segment saved | id=%s | start=%.3fs | end=%.3fs | text_chars=%s",
                        entry.segment_id,
                        entry.start_seconds,
                        entry.end_seconds,
                        len(entry.text),
                    )

        self._save_transcript(
            transcript_path=transcript_path,
            audio_path=audio_path,
            segments_path=segments_path,
            entries=entries,
        )

        LOGGER.info("Transcription finished")
        LOGGER.info("Saved transcript with %s entries to %s", len(entries), transcript_path)

        return TranscriptResult(
            transcript_path=str(transcript_path),
            entry_count=len(entries),
            detected_language=self._detected_language,
            model_name=self._model_name,
        )

    def _transcribe_segment_record(
        self,
        audio_path: Path,
        segment_record: dict[str, object],
        temp_dir: Path,
    ) -> TranscriptEntry:
        segment_id = int(segment_record["segment_id"])
        start_seconds = float(segment_record["start_seconds"])
        end_seconds = float(segment_record["end_seconds"])
        clip_path = temp_dir / f"segment-{segment_id:04d}.wav"

        extract_wav_segment(
            audio_path=audio_path,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            output_path=clip_path,
        )

        return self._transcribe_with_parakeet(
            clip_path=clip_path,
            segment_id=segment_id,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )

    def _transcribe_with_parakeet(
        self,
        clip_path: Path,
        segment_id: int,
        start_seconds: float,
        end_seconds: float,
    ) -> TranscriptEntry:
        model = self._get_parakeet_model()
        output = model.transcribe(str(clip_path))
        sentences = list(getattr(output, "sentences", []))
        subsegments = build_parakeet_subsegments(start_seconds, sentences)
        text = str(getattr(output, "text", "")).strip()

        if not subsegments and text:
            subsegments = [
                TranscriptSubsegment(
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    text=text,
                )
            ]

        return TranscriptEntry(
            segment_id=segment_id,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            text=text,
            language=self._detected_language,
            language_probability=None,
            subsegments=subsegments,
        )

    def _get_parakeet_model(self):
        parakeet_loader = _require_parakeet_mlx()

        if self._model is None:
            LOGGER.info("Loading ASR model '%s' with parakeet-mlx", self._model_name)
            self._model = parakeet_loader(self._model_name)

        return self._model

    def _save_transcript(
        self,
        transcript_path: Path,
        audio_path: Path,
        segments_path: Path,
        entries: list[TranscriptEntry],
    ) -> None:
        payload = {
            "audio_path": str(audio_path),
            "segments_path": str(segments_path),
            "model": {
                "engine": "parakeet",
                "name": self._model_name,
                "language": self._detected_language,
            },
            "entry_count": len(entries),
            "full_text": "\n".join(entry.text for entry in entries if entry.text),
            "entries": [entry.to_dict() for entry in entries],
        }

        payload["model"].update(
            {
                "runtime": "parakeet_mlx",
                "timestamps": True,
            }
        )

        with transcript_path.open("w", encoding="utf-8") as transcript_file:
            json.dump(payload, transcript_file, indent=2)
            transcript_file.write("\n")
