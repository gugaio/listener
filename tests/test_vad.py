from array import array

import pytest

from buffer import AudioChunk
from vad import VoiceActivityDetector, calculate_normalized_rms


def build_chunk(index: int, started_at: float, amplitude: int, frame_count: int = 100) -> AudioChunk:
    samples = array("h", [amplitude] * frame_count)
    return AudioChunk(
        index=index,
        started_at=started_at,
        frame_count=frame_count,
        sample_rate=1000,
        channels=1,
        data=samples.tobytes(),
    )


def test_calculate_normalized_rms_returns_zero_for_silence():
    assert calculate_normalized_rms(build_chunk(1, 0.0, amplitude=0).data) == 0.0


def test_vad_closes_segment_after_trailing_silence():
    detector = VoiceActivityDetector(
        threshold=0.05,
        min_speech_seconds=0.15,
        min_silence_seconds=0.15,
    )

    detector.process_chunk(build_chunk(1, 0.0, amplitude=0))
    detector.process_chunk(build_chunk(2, 0.1, amplitude=5000))
    detector.process_chunk(build_chunk(3, 0.2, amplitude=6000))
    detector.process_chunk(build_chunk(4, 0.3, amplitude=0))
    result = detector.process_chunk(build_chunk(5, 0.4, amplitude=0))

    assert result.completed_segment is not None
    assert result.completed_segment.segment_id == 1
    assert result.completed_segment.start_seconds == pytest.approx(0.1)
    assert result.completed_segment.end_seconds == pytest.approx(0.3)
    assert result.completed_segment.duration_seconds == pytest.approx(0.2)
    assert result.completed_segment.speech_chunks == 2


def test_vad_discards_short_speech_candidate():
    detector = VoiceActivityDetector(
        threshold=0.05,
        min_speech_seconds=0.25,
        min_silence_seconds=0.15,
    )

    detector.process_chunk(build_chunk(1, 0.0, amplitude=5000))
    detector.process_chunk(build_chunk(2, 0.1, amplitude=0))
    result = detector.process_chunk(build_chunk(3, 0.2, amplitude=0))

    assert result.completed_segment is None
    assert result.discarded_candidate is True


def test_vad_flushes_open_segment_at_end_of_recording():
    detector = VoiceActivityDetector(
        threshold=0.05,
        min_speech_seconds=0.15,
        min_silence_seconds=0.3,
    )

    detector.process_chunk(build_chunk(1, 0.0, amplitude=5000))
    detector.process_chunk(build_chunk(2, 0.1, amplitude=5000))
    final_segment = detector.flush()

    assert final_segment is not None
    assert final_segment.start_seconds == pytest.approx(0.0)
    assert final_segment.end_seconds == pytest.approx(0.2)
    assert final_segment.duration_seconds == pytest.approx(0.2)
