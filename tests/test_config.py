from datetime import datetime

from config import RecordingConfig


def test_output_path_uses_timestamp_when_filename_is_missing(tmp_path):
    config = RecordingConfig(output_dir=tmp_path)

    output_path = config.output_path(now=datetime(2026, 4, 17, 9, 30, 45))

    assert output_path == tmp_path / "recording-20260417-093045.wav"
    assert tmp_path.exists()


def test_output_path_adds_wav_extension_to_custom_filename(tmp_path):
    config = RecordingConfig(output_dir=tmp_path, filename="meeting-notes")

    output_path = config.output_path(now=datetime(2026, 4, 17, 9, 30, 45))

    assert output_path == tmp_path / "meeting-notes.wav"


def test_segments_and_transcript_paths_are_derived_from_audio_path(tmp_path):
    config = RecordingConfig(output_dir=tmp_path)
    audio_path = tmp_path / "meeting.wav"

    assert config.segments_path(audio_path) == tmp_path / "meeting.segments.json"
    assert config.transcript_path(audio_path) == tmp_path / "meeting.transcript.json"
