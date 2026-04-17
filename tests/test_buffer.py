from buffer import AudioBuffer, AudioChunk


def build_chunk(index: int, started_at: float, frame_count: int, sample_rate: int = 16_000) -> AudioChunk:
    return AudioChunk(
        index=index,
        started_at=started_at,
        frame_count=frame_count,
        sample_rate=sample_rate,
        channels=1,
        data=b"\x00\x00" * frame_count,
    )


def test_buffer_keeps_only_recent_audio_window():
    audio_buffer = AudioBuffer(max_duration_seconds=0.25)

    audio_buffer.append(build_chunk(index=1, started_at=0.0, frame_count=1_600))
    audio_buffer.append(build_chunk(index=2, started_at=0.1, frame_count=1_600))
    trimmed = audio_buffer.append(build_chunk(index=3, started_at=0.2, frame_count=1_600))

    assert trimmed == 1
    assert audio_buffer.chunk_count == 2
    assert audio_buffer.duration_seconds == 0.2
    assert [chunk.index for chunk in audio_buffer.snapshot()] == [2, 3]


def test_buffer_keeps_latest_chunk_even_if_it_exceeds_window():
    audio_buffer = AudioBuffer(max_duration_seconds=0.05)

    trimmed = audio_buffer.append(build_chunk(index=1, started_at=0.0, frame_count=1_600))

    assert trimmed == 0
    assert audio_buffer.chunk_count == 1
    assert audio_buffer.duration_seconds == 0.1
