import asyncio
import logging
import re
import subprocess
from pathlib import Path

import config

log = logging.getLogger(__name__)

# Deferred / Safe ElevenLabs imports
try:
    from elevenlabs.client import ElevenLabs
    from elevenlabs.core.api_error import ApiError as ElevenLabsApiError
except ImportError:
    ElevenLabs = None
    ElevenLabsApiError = Exception


def _using_chatterbox() -> bool:
    """Return True if the configured TTS provider is Chatterbox."""
    return getattr(config, "TTS_PROVIDER", "elevenlabs").lower() == "chatterbox"


def _ensure_elevenlabs_imports():
    """Lazily import ElevenLabs SDK — only when actually using it."""
    global ElevenLabs, ElevenLabsApiError
    if ElevenLabs is None or ElevenLabsApiError is Exception:
        try:
            from elevenlabs.client import ElevenLabs as _EL
            from elevenlabs.core.api_error import ApiError as _ApiErr
            globals()["ElevenLabs"] = _EL
            globals()["ElevenLabsApiError"] = _ApiErr
        except ImportError:
            pass


# Mapping of common ElevenLabs voice names to their default voice IDs
STANDARD_VOICES = {
    "adam": "pNInz6obpgDQGcFmaJgB",
    "antoni": "ErXwobaYiN019PkySvjV",
    "arnold": "VR6AHRvjWBbahRxUNNJ7",
    "bella": "EXAVITQu4vr4xnSDxMaL",
    "dom": "AZnzlk1XvdvUeBnXmlld",
    "elli": "MF3mGyEYCl7XYWbV9VbO",
    "josh": "TxGEqn7nUJQDXebt33u7",
    "rachel": "21m00Tcm4TlvDq8ikWAM",
    "sam": "yoZ06aMxZJJ28mfd3POQ",
}


def _is_quota_or_auth_error(exc) -> bool:
    """Return True if the error is quota-exceeded or auth-related (worth retrying with backup key)."""
    status = getattr(exc, 'status_code', None)
    if status in (401, 402, 403, 429):
        return True
    err_str = (str(exc) + " " + str(getattr(exc, 'body', ''))).lower()
    return any(k in err_str for k in ("quota", "credit", "limit", "unauthorized", "401", "402", "403", "429"))


def _inject_pauses(text: str) -> str:
    """Inject natural pauses using punctuation."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if not sentences:
        return text

    parts = []
    for i, sentence in enumerate(sentences):
        sentence = sentence.strip()
        if not sentence:
            continue

        parts.append(sentence)

        if i == 0:
            parts.append('...')
        elif i < len(sentences) - 1:
            parts.append(' ')

    return ' '.join(parts)


_TEMPO_FACTOR = 1.33


def _extract_sentence_cuts(
    characters: list[str],
    start_times_s: list[float],
    end_times_s: list[float],
) -> list[float]:
    """Convert character-level alignment into sentence boundary timestamps (seconds)."""
    cuts: list[float] = []
    n = len(characters)
    for i, ch in enumerate(characters):
        if ch in ".!?":
            is_boundary = (i == n - 1) or (characters[i + 1] in (" ", "\n"))
            if is_boundary:
                cuts.append(end_times_s[i])
    return cuts


async def _generate_dummy_audio_with_cuts(
    text: str,
    output_path: str | Path | None = None,
) -> tuple[Path, list[float]]:
    """Generate a fast silent MP3 and sentence cut timestamps for testing without TTS loading."""
    if output_path is None:
        output_path = config.AUDIO_DIR / "recap.mp3"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    words = text.split()
    duration = max(5.0, len(words) / 3.3)

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", "anullsrc=r=44100:cl=stereo",
        "-t", f"{duration:.2f}",
        "-q:a", "9",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception as e:
        log.warning(f"FFmpeg dummy audio generation failed: {e}")

    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]
    cuts: list[float] = []
    if sentences:
        total_chars = sum(len(s) for s in sentences)
        cum = 0
        for s in sentences:
            cum += len(s)
            cuts.append(round((cum / max(1, total_chars)) * duration, 2))

    log.info(f"Dummy TTS generated: {output_path.name} ({duration:.1f}s silent audio, {len(cuts)} cuts)")
    return output_path, cuts


async def generate_audio_with_cuts(
    text: str,
    output_path: str | Path | None = None,
    voice: str | None = None,
    use_ssml: bool = True,
) -> tuple[Path, list[float]]:
    """Generate MP3 audio and sentence-boundary cut timestamps.

    Dispatches to Dummy TTS (fast testing), Chatterbox, or ElevenLabs.
    """
    provider = getattr(config, "TTS_PROVIDER", "elevenlabs").lower()
    if provider in ("dummy", "none", "fast", "mock"):
        return await _generate_dummy_audio_with_cuts(text, output_path=output_path)

    # ── Chatterbox dispatch ──
    if _using_chatterbox():
        from modules import tts_chatterbox
        return await tts_chatterbox.generate_audio_with_cuts(
            text, output_path=output_path, voice=voice, use_ssml=use_ssml,
        )

    # ── ElevenLabs path ──
    _ensure_elevenlabs_imports()
    if output_path is None:
        output_path = config.AUDIO_DIR / "recap.mp3"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if voice is None:
        voice = config.TTS_VOICE

    voice_id = STANDARD_VOICES.get(voice.lower(), voice)

    processed = _inject_pauses(text) if use_ssml else text

    keys_to_try = list(config.ELEVENLABS_API_KEYS)

    if not keys_to_try:
        raise ValueError(
            "No ElevenLabs API keys configured. Add ELEVENLABS_API_KEY to your .env file."
        )

    log.info(f"Text length: {len(text.split())} words")
    log.debug(f"Processed text:\n{processed[:500]}...")

    response = None
    success = False
    loop = asyncio.get_running_loop()

    for idx, api_key in enumerate(keys_to_try):
        is_backup = (idx > 0)
        key_label = f"backup {idx}" if is_backup else "primary"
        log.info(
            f"Generating TTS audio+timestamps with ElevenLabs ({key_label} API key) "
            f"voice={voice} (ID: {voice_id})"
        )

        try:
            client = ElevenLabs(api_key=api_key)
        except Exception as exc:
            log.warning(f"Could not initialize ElevenLabs client for {key_label} key: {exc}")
            continue

        def _call_api():
            nonlocal response
            response = client.text_to_speech.convert_with_timestamps(
                voice_id=voice_id,
                text=processed,
                model_id=getattr(config, "ELEVENLABS_MODEL", "eleven_flash_v2_5"),
                output_format="mp3_44100_128",
            )

        try:
            await loop.run_in_executor(None, _call_api)
            success = True
            break
        except Exception as exc:
            log.warning(
                f"ElevenLabs API error on {key_label} key ({getattr(exc, 'status_code', 'N/A')}): {exc}"
            )
            if idx < len(keys_to_try) - 1 and _is_quota_or_auth_error(exc):
                log.info("Attempting backup ElevenLabs API key...")
                continue
            elif idx < len(keys_to_try) - 1:
                log.info("Attempting backup ElevenLabs API key after error...")
                continue
            raise

    if not success:
        raise RuntimeError("ElevenLabs TTS generation failed with all configured API keys.")

    import base64
    audio_bytes = base64.b64decode(response.audio_base_64)
    output_path.write_bytes(audio_bytes)
    size_kb = output_path.stat().st_size / 1024
    log.info(f"Raw TTS saved: {output_path} ({size_kb:.1f} KB)")

    raw_cuts: list[float] = []
    try:
        alignment = response.normalized_alignment
        if alignment is not None:
            chars = getattr(alignment, "characters", None)
            starts = getattr(alignment, "character_start_times_seconds", None)
            ends = getattr(alignment, "character_end_times_seconds", None)
            if chars and starts and ends:
                raw_cuts = _extract_sentence_cuts(chars, starts, ends)
                log.info(f"Detected {len(raw_cuts)} sentence boundaries from TTS alignment")
    except Exception as exc:
        log.warning(f"Failed to extract TTS cut timestamps: {exc}")

    # Post-process: 1.33x tempo + silence removal
    temp_path = output_path.with_suffix(".processed.mp3")
    try:
        log.info("Post-processing audio: 1.33x tempo + silence removal...")
        cmd = [
            "ffmpeg", "-y",
            "-i", str(output_path),
            "-af", "atempo=1.33,silenceremove=stop_periods=-1:stop_duration=0.1:stop_threshold=-40dB",
            str(temp_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            output_path.unlink(missing_ok=True)
            temp_path.rename(output_path)
            log.info(f"Audio post-processing completed. Saved to {output_path}")
        else:
            log.error(f"FFmpeg post-processing failed: {res.stderr}")
            if temp_path.exists():
                temp_path.unlink()
    except Exception as exc:
        log.warning(f"Audio post-processing errored: {exc}")

    scaled_cuts = [round(c / _TEMPO_FACTOR, 3) for c in raw_cuts]
    return output_path, scaled_cuts