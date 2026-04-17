from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_OUTPUT_DIR = Path("data/recordings")
DEFAULT_BLOCKSIZE = 1_024
DEFAULT_CHANNELS = 1
DEFAULT_BUFFER_SECONDS = 30.0
DEFAULT_CHUNK_LOG_INTERVAL = 10


@dataclass(slots=True)
class RecordingConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    filename: str | None = None
    duration: float | None = None
    device: str | int | None = None
    sample_rate: int | None = None
    channels: int = DEFAULT_CHANNELS
    blocksize: int = DEFAULT_BLOCKSIZE
    buffer_seconds: float = DEFAULT_BUFFER_SECONDS
    chunk_log_interval: int = DEFAULT_CHUNK_LOG_INTERVAL

    def ensure_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir

    def output_path(self, now: datetime | None = None) -> Path:
        timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
        filename = self.filename or f"recording-{timestamp}.wav"

        if not filename.lower().endswith(".wav"):
            filename = f"{filename}.wav"

        return self.ensure_output_dir() / filename
