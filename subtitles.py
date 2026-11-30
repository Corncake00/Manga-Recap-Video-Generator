"""Word-level subtitle generation using faster-whisper.

Aligns TTS audio to get precise word timestamps, then generates
ASS subtitle files with 2-3 word animated chunks in TikTok/CapCut style.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import config

log = logging.getLogger(__name__)


@dataclass
class WordTiming:
    """A single word with its start and end timestamp."""
    word: str
    start: float  # seconds
    end: float    # seconds


@dataclass
class SubtitleChunk:
    """A group of words displayed together."""
    words: list[WordTiming]
    start: float
    end: float
    text: str = ""

    def __post_init__(self):
        self.text = " ".join(w.word for w in self.words)


def align_audio(audio_path: str | Path) -> list[WordTiming]:
    """Use faster-whisper to get word-level timestamps from audio."""
    from faster_whisper import WhisperModel

    audio_path = str(audio_path)
    log.info(f"Aligning audio: {audio_path}")

    model = WhisperModel(
        config.WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
    )

    segments, info = model.transcribe(
        audio_path,
        word_timestamps=True,
        language="en",
    )

    words: list[WordTiming] = []
    for segment in segments:
        if segment.words is None:
            continue
        for w in segment.words:
            cleaned = w.word.strip()
            if cleaned:
                words.append(WordTiming(
                    word=cleaned,
                    start=w.start,
                    end=w.end,
                ))

    log.info(f"Aligned {len(words)} words")
    return words


def chunk_words(
    words: list[WordTiming],
    words_per_chunk: int | None = None,
) -> list[SubtitleChunk]:
    """Group words into display chunks of N words each."""
    if words_per_chunk is None:
        words_per_chunk = config.SUBTITLE_WORDS_PER_CHUNK

    chunks: list[SubtitleChunk] = []
    for i in range(0, len(words), words_per_chunk):
        group = words[i:i + words_per_chunk]
        chunks.append(SubtitleChunk(
            words=group,
            start=group[0].start,
            end=group[-1].end,
        ))

    log.info(f"Created {len(chunks)} subtitle chunks")
    return chunks


def chunk_words_single(words: list[WordTiming]) -> list[SubtitleChunk]:
    """Create one-word-per-chunk groupings for v1.1 drawtext rendering."""
    chunks = []
    for w in words:
        chunks.append(SubtitleChunk(
            words=[w],
            start=w.start,
            end=w.end,
        ))
    log.info(f"Created {len(chunks)} single-word subtitle chunks (v1.1)")
    return chunks


def generate_word_timings_json(
    audio_path: str | Path,
    output_path: str | Path | None = None,
) -> tuple[Path, list[dict]]:
    """Generate word-level timing data as JSON for drawtext consumption.

    Returns:
        Tuple of (json_path, list of {word, start, end} dicts).
    """
    import json as _json

    if output_path is None:
        output_path = config.AUDIO_DIR / "word_timings.json"
    output_path = Path(output_path)

    words = align_audio(audio_path)
    timings = [
        {"word": w.word.upper(), "start": round(w.start, 3), "end": round(w.end, 3)}
        for w in words
    ]

    output_path.write_text(_json.dumps(timings, indent=2), encoding="utf-8")
    log.info(f"Word timings JSON saved: {output_path} ({len(timings)} words)")
    return output_path, timings


def _ass_timestamp(seconds: float) -> str:
    """Convert seconds to ASS timestamp format: H:MM:SS.cc"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _ass_color(hex_bgr: str) -> str:
    """Return ASS color string (already in ASS format)."""
    return hex_bgr


def _get_audio_duration(audio_path: str | Path) -> float:
    """Get audio duration in seconds using ffprobe."""
    import subprocess
    import json
    cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "json",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def generate_ass(
    chunks: list[SubtitleChunk],
    output_path: str | Path | None = None,
    manga_title: str | None = None,
    audio_path: str | Path | None = None,
    hook_text: str | None = None,
) -> Path:
    """Generate an ASS subtitle file from chunks.

    Style: Configured font, primary color strictly white, active word highlighted in yellow,
    black soft-blurred shadow offset 3px down-right, no hard outline,
    middle-center layout, up to 3 words per chunk.
    """
    if output_path is None:
        output_path = config.AUDIO_DIR / "subtitles.ass"
    output_path = Path(output_path)

    pri_color = getattr(config, "SUBTITLE_PRIMARY_COLOR", "&H00FFFFFF")
    highlight_color = getattr(config, "SUBTITLE_HIGHLIGHT_COLOR", "&H0000FFFF")
    out_color = getattr(config, "SUBTITLE_OUTLINE_COLOR", "&H00000000")
    font = config.SUBTITLE_FONT
    font_size = config.SUBTITLE_FONT_SIZE
    outline_w = getattr(config, "SUBTITLE_OUTLINE_WIDTH", 0)
    shadow_offset = getattr(config, "SUBTITLE_SHADOW_OFFSET", 3)
    shadow_blur = getattr(config, "SUBTITLE_SHADOW_BLUR", 2)
    res_x = config.VIDEO_WIDTH
    res_y = config.VIDEO_HEIGHT

    # Hook card style: large, centered, high-contrast
    hook_font_size = max(72, int(font_size * 1.2))

    # ASS header (Alignment 5 for middle-center)
    header = f"""[Script Info]
Title: Manga Recap Subtitles
ScriptType: v4.00+
PlayResX: {res_x}
PlayResY: {res_y}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{font_size},{pri_color},&H000000FF,{out_color},&H00000000,-1,0,0,0,100,100,1,0,1,{outline_w},{shadow_offset},5,40,40,0,1
Style: HookCard,{font},{hook_font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,2,0,1,6,3,5,60,60,180,1
Style: TitleStyle,Arial,38,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,3,2,9,40,40,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = [header.strip()]

    if hook_text:
        log.debug(f"hook_text received but not rendered into ASS (baked into thumbnail instead): '{hook_text[:60]}...'")

    for chunk in chunks:
        if not chunk.words:
            continue

        num_words = len(chunk.words)
        for i, active_w in enumerate(chunk.words):
            sub_start = active_w.start
            if i < num_words - 1:
                sub_end = max(active_w.end, chunk.words[i + 1].start)
            else:
                sub_end = max(active_w.end, chunk.end)

            if sub_end <= sub_start:
                continue

            start_ts = _ass_timestamp(sub_start)
            end_ts = _ass_timestamp(sub_end)

            # Format words: active TTS word in yellow, every other word strictly white
            formatted_words = []
            for idx, w_timing in enumerate(chunk.words):
                w_str = w_timing.word.upper()
                if idx == i:
                    formatted_words.append(rf"{{\c{highlight_color}}}{w_str}{{\c{pri_color}}}")
                else:
                    formatted_words.append(w_str)

            chunk_text_formatted = " ".join(formatted_words)

            # Pop animation on initial chunk entry (i == 0), smooth highlight transition thereafter
            if i == 0:
                anim = rf"{{\pos(540,1280)\bord{outline_w}\shad{shadow_offset}\blur{shadow_blur}\fscx80\fscy80\t(0,50,\fscx115\fscy115)\t(50,80,\fscx100\fscy100)}}"
            else:
                anim = rf"{{\pos(540,1280)\bord{outline_w}\shad{shadow_offset}\blur{shadow_blur}}}"

            display_text = f"{anim}{chunk_text_formatted}"
            line = f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{display_text}"
            lines.append(line)

    if manga_title and audio_path:
        try:
            total_dur = _get_audio_duration(audio_path)
            if total_dur > 0:
                start_sec = max(0.0, total_dur - 2.0)
                end_sec = total_dur
                start_ts = _ass_timestamp(start_sec)
                end_ts = _ass_timestamp(end_sec)
                display_text = rf"{{\rTitleStyle\an9\move(1300,80,1040,80,0,500)\fad(200,200)}}MANGA NAME: {{\c&H00FFFF&}}{manga_title.upper()}"
                line = f"Dialogue: 0,{start_ts},{end_ts},TitleStyle,,0,0,0,,{display_text}"
                lines.append(line)
        except Exception as e:
            log.warning(f"Could not add manga title subtitle overlay: {e}")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"ASS subtitles saved: {output_path} ({len(chunks)} chunks)")
    return output_path


def chunk_words_hormozi(
    words: list[WordTiming],
    max_words: int | None = None,
) -> list[SubtitleChunk]:
    """Group words into display chunks of 1 to 3 words each, ending early on punctuation."""
    if max_words is None:
        max_words = config.SUBTITLE_WORDS_PER_CHUNK
    
    chunks: list[SubtitleChunk] = []
    current_words: list[WordTiming] = []
    
    for w in words:
        current_words.append(w)
        # Check if we should end the chunk
        word_str = w.word.strip()
        ends_with_punc = any(word_str.endswith(char) for char in [".", ",", "!", "?", ";", ":"])
        
        if len(current_words) >= max_words or ends_with_punc:
            chunks.append(SubtitleChunk(
                words=current_words,
                start=current_words[0].start,
                end=current_words[-1].end,
            ))
            current_words = []
            
    if current_words:
        chunks.append(SubtitleChunk(
            words=current_words,
            start=current_words[0].start,
            end=current_words[-1].end,
        ))
        
    log.info(f"Created {len(chunks)} Hormozi subtitle chunks")
    return chunks


def generate_subtitles(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    manga_title: str | None = None,
    words_per_chunk: int | None = None,
    hook_text: str | None = None,
) -> Path:
    """Full pipeline: audio → word alignment → chunking → ASS file.

    Args:
        hook_text: If provided, a large curiosity hook card is injected at
                   0:00-0:03 before word-level captions start. Pass the
                   first sentence of the script hook for maximum impact.
    """
    words = align_audio(audio_path)
    if words_per_chunk is None:
        words_per_chunk = config.SUBTITLE_WORDS_PER_CHUNK
    # Use Hormozi chunking to break words into snappy 1-3 word bursts
    chunks = chunk_words_hormozi(words, max_words=words_per_chunk)
    return generate_ass(chunks, output_path, manga_title=manga_title, audio_path=audio_path, hook_text=hook_text)


# ── Standalone runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Generate subtitles from audio")
    parser.add_argument("audio", help="Path to MP3/WAV audio file")
    parser.add_argument("--output", default=None, help="Output ASS file path")
    parser.add_argument(
        "--words-per-chunk",
        type=int,
        default=config.SUBTITLE_WORDS_PER_CHUNK,
    )
    args = parser.parse_args()

    result = generate_subtitles(args.audio, args.output, words_per_chunk=args.words_per_chunk)
    print(f"Subtitles saved to: {result}")
