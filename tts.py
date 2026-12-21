from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if SRC.is_dir():
    sys.path.insert(0, str(SRC))

from tts_from_youtube.tts.microsoft_tts import DEFAULT_MICROSOFT_VOICE, run_tts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a UTF-8 .txt/.xml/.ssml file to Microsoft Edge TTS MP3.")
    parser.add_argument("input_file", type=Path, help="Input .txt, .xml, or .ssml file.")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output MP3 path. Defaults to input filename with .mp3.")
    parser.add_argument("--mode", choices=("auto", "plain", "ssml"), default="auto")
    parser.add_argument("--style", choices=("basic", "natural", "audiobook"), default="basic")
    parser.add_argument("--voice", default=DEFAULT_MICROSOFT_VOICE, help="Microsoft neural voice name.")
    args = parser.parse_args()
    run_tts(args.input_file, args.output, mode=args.mode, style=args.style, voice=args.voice)


if __name__ == "__main__":
    main()
