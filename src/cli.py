from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config import RecordingConfig
from recorder import list_input_devices, record_to_wav
from transcriber import AudioTranscriber

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def unit_float(value: str) -> float:
    parsed = float(value)
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("value must be between 0 and 1")
    return parsed


def parse_device(value: str | None) -> str | int | None:
    if value is None:
        return None

    return int(value) if value.isdigit() else value


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=LOG_FORMAT,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meeting-listener",
        description="Record microphone audio on macOS, detect speech, and transcribe segments with Parakeet MLX.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Set terminal log verbosity.",
    )

    subparsers = parser.add_subparsers(dest="command")

    devices_parser = subparsers.add_parser(
        "devices",
        help="List available input audio devices.",
    )
    devices_parser.set_defaults(command="devices")

    record_parser = subparsers.add_parser(
        "record",
        help="Start recording, detect speech segments, and transcribe them.",
    )
    record_parser.add_argument(
        "--duration",
        type=positive_float,
        help="Stop automatically after N seconds. If omitted, stop with Ctrl+C.",
    )
    record_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/recordings"),
        help="Directory where WAV files are saved.",
    )
    record_parser.add_argument(
        "--filename",
        help="Optional output filename. .wav is added automatically if needed.",
    )
    record_parser.add_argument(
        "--device",
        help="Input device index or name. Use the 'devices' command to inspect options.",
    )
    record_parser.add_argument(
        "--sample-rate",
        type=positive_int,
        help="Override the input sample rate in Hz. Defaults to the device sample rate.",
    )
    record_parser.add_argument(
        "--channels",
        type=positive_int,
        default=1,
        help="Number of input channels to capture.",
    )
    record_parser.add_argument(
        "--blocksize",
        type=positive_int,
        default=1024,
        help="Number of frames read from the device at a time.",
    )
    record_parser.add_argument(
        "--buffer-seconds",
        type=positive_float,
        default=30.0,
        help="Keep only the most recent N seconds in the in-memory chunk buffer.",
    )
    record_parser.add_argument(
        "--chunk-log-interval",
        type=positive_int,
        default=10,
        help="Emit an INFO chunk log every N chunks. Use DEBUG to log every chunk.",
    )
    record_parser.add_argument(
        "--vad-threshold",
        type=unit_float,
        default=0.015,
        help="Normalized RMS threshold used to classify a chunk as speech.",
    )
    record_parser.add_argument(
        "--vad-min-speech-seconds",
        type=positive_float,
        default=0.2,
        help="Discard speech candidates shorter than this duration.",
    )
    record_parser.add_argument(
        "--vad-min-silence-seconds",
        type=positive_float,
        default=0.5,
        help="Close an active speech segment after this much trailing silence.",
    )
    record_parser.add_argument(
        "--asr-model",
        help="Optional Parakeet MLX model override.",
    )
    record_parser.set_defaults(command="record")

    return parser


def handle_devices() -> int:
    devices = list_input_devices()

    if not devices:
        print("No input devices found.")
        return 1

    for device in devices:
        print(
            f"[{device['index']}] {device['name']} | "
            f"channels={device['channels']} | "
            f"default_sample_rate={device['default_sample_rate']} Hz"
        )

    return 0


def handle_record(args: argparse.Namespace) -> int:
    config = RecordingConfig(
        output_dir=args.output_dir,
        filename=args.filename,
        duration=args.duration,
        device=parse_device(args.device),
        sample_rate=args.sample_rate,
        channels=args.channels,
        blocksize=args.blocksize,
        buffer_seconds=args.buffer_seconds,
        chunk_log_interval=args.chunk_log_interval,
        vad_threshold=args.vad_threshold,
        vad_min_speech_seconds=args.vad_min_speech_seconds,
        vad_min_silence_seconds=args.vad_min_silence_seconds,
        asr_model=args.asr_model,
    )
    recording_result = record_to_wav(config)
    transcriber = AudioTranscriber(config)
    transcriber.transcribe_recording(
        audio_path=Path(recording_result.output_path),
        segments_path=Path(recording_result.segments_path),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    try:
        if args.command == "devices":
            return handle_devices()

        if args.command == "record":
            return handle_record(args)
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 1

    parser.print_help()
    return 1
