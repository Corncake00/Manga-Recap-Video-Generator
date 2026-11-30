"""Script Generator — Gemini-powered high-retention script generator.

Generates short-form manga recap scripts using Gemini (gemini-3.5-flash)
with a clean, engaging narrator voice optimized for YouTube Shorts and
TikTok.  Follows the segmented structure:

    HOOK → SETUP → TWIST → CORE DYNAMIC → OUTRO + CTA

Two tone presets are auto-selected based on genre:
  • Lighthearted / Rom-Com  (wholesome, comedic reveals)
  • Dramatic / Suspenseful  (tragedy, twists, cliffhangers)
"""

import json
import logging
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from modules.sources.base import MangaInfo
import config

load_dotenv()

log = logging.getLogger(__name__)

async def _get_series_synopsis(title: str, manga_id: str) -> tuple[str | None, str | None]:
    """Fetch the canonical synopsis AND official English title for a manga from AniList.

    Returns:
        (synopsis, english_title) — either may be None if unavailable. The English
        title matters for discoverability: viewers search the algorithm-recognized
        English name, not the romaji/original-language name a scraper might return.
    """
    import httpx

    # Clean ID to form a safe filename
    safe_id = "".join(c for c in manga_id if c.isalnum() or c in ("-", "_"))
    cache_path = config.CACHE_DIR / f"anilist_synopsis_{safe_id}.json"

    # Try loading from cache first
    try:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            log.info(f"Loaded synopsis/title from cache: {cache_path.name}")
            return cached.get("synopsis"), cached.get("english_title")
    except Exception as e:
        log.warning(f"Failed to read synopsis cache: {e}")

    query = """
    query ($search: String) {
      Media(search: $search, type: MANGA) {
        title {
          romaji
          english
        }
        description
      }
    }
    """

    try:
        log.info(f"Fetching AniList synopsis for '{title}'...")
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                "https://graphql.anilist.co",
                json={"query": query, "variables": {"search": title}},
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "manga-recap-pipeline/1.0 (educational project; anilist-lookup)"
                },
            )
            resp.raise_for_status()
            data = resp.json()

        media = data.get("data", {}).get("Media")
        if not media:
            log.warning(f"No AniList match found for manga: '{title}'")
            return None, None

        # Sanity check: title matching
        titles = media.get("title", {})
        english_title = titles.get("english")
        romaji_title = titles.get("romaji")
        log.info(f"AniList matched title: English={english_title!r}, Romaji={romaji_title!r}")

        # Don't use an English "title" that's just the romaji repeated — only
        # worth surfacing if it's genuinely a different, more searchable name.
        if english_title and romaji_title and english_title.strip().lower() == romaji_title.strip().lower():
            english_title = None

        description = media.get("description")
        clean_desc = None
        if description:
            # Strip HTML tags like <br>, <i>, <b>, <p> etc. from description
            clean_desc = re.sub(r'<[^>]*>', '', description)
            # Collapse whitespace
            clean_desc = re.sub(r'\s+', ' ', clean_desc).strip()

        # Save both to cache together (previously only the synopsis was cached,
        # which meant a cache hit silently lost the English title on every
        # subsequent run).
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"synopsis": clean_desc, "english_title": english_title}),
                encoding="utf-8",
            )
        except Exception as e:
            log.warning(f"Failed to write synopsis cache: {e}")

        return clean_desc, english_title
    except Exception as e:
        log.warning(f"Failed to fetch AniList synopsis for '{title}': {e}")
        return None, None

def generate_content_with_fallback(
    prompt: str,
    config_options: types.GenerateContentConfig,
) -> str:
    """Wrapper that tries configured Gemini API keys in order (per model), and
    falls back to a secondary model if EVERY key fails with a transient
    server-side error (503/overloaded) on the primary model — a same-model
    outage isn't something key rotation alone can route around, since it's
    the model backend that's overloaded, not any one key/project.
    """
    import config

    # Primary model first; only reached if every key strikes out on it with
    # a transient/overload error. Quota/auth errors don't trigger a model
    # fallback (a different model won't fix a billing/auth problem).
    models_to_try = ["gemini-3.5-flash", "gemini-2.5-flash"]

    keys = getattr(config, "GEMINI_API_KEYS", [])
    if not keys:
        client = genai.Client()
        for model_idx, model_name in enumerate(models_to_try):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config_options,
                )
                return response.text
            except Exception as e:
                err_lower = str(e).lower()
                is_transient = (
                    "503" in str(e) or "502" in str(e) or "500" in str(e) or
                    "unavailable" in err_lower or "overloaded" in err_lower or
                    "internal error" in err_lower
                )
                if is_transient and model_idx < len(models_to_try) - 1:
                    log.warning(f"Model '{model_name}' overloaded (no API keys configured). Trying '{models_to_try[model_idx + 1]}'...")
                    continue
                raise
        raise RuntimeError("Unreachable")  # pragma: no cover

    last_error = None
    for model_idx, model_name in enumerate(models_to_try):
        all_keys_transient_failure = True
        for idx, api_key in enumerate(keys):
            log.info(f"Attempting Gemini generation using model '{model_name}', API key index {idx}...")
            try:
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config_options,
                )
                return response.text
            except Exception as e:
                last_error = e
                err_msg = str(e)
                err_lower = err_msg.lower()
                is_quota_or_auth = (
                    "quota" in err_lower or
                    "limit" in err_lower or
                    "429" in err_msg or
                    "403" in err_msg or
                    "401" in err_msg or
                    "api_key" in err_lower or
                    "blocked" in err_lower
                )
                # Transient server-side errors (model overloaded / infra hiccup).
                # Not key-specific, but worth rotating anyway — a different key can
                # land on a different backend/region, and it costs little to try
                # rather than failing the whole attempt on one 503.
                is_transient_server_error = (
                    "503" in err_msg or
                    "502" in err_msg or
                    "500" in err_msg or
                    "unavailable" in err_lower or
                    "overloaded" in err_lower or
                    "internal error" in err_lower
                )
                if not is_transient_server_error:
                    all_keys_transient_failure = False

                if (is_quota_or_auth or is_transient_server_error) and idx < len(keys) - 1:
                    reason = "quota/limit/auth" if is_quota_or_auth else "transient server error (503/overloaded)"
                    backoff = round(random.uniform(1.0, 3.0), 1)
                    log.warning(
                        f"Gemini API key index {idx} failed due to {reason}. "
                        f"Trying backup key (index {idx + 1}) after {backoff}s..."
                    )
                    time.sleep(backoff)
                    continue
                elif is_quota_or_auth or is_transient_server_error:
                    # Last key for this model exhausted — fall through to
                    # check whether we should try the next model below.
                    break
                else:
                    raise e

        # All keys for this model failed, and every one of them failed with a
        # transient/overload error (not quota/auth) — worth trying the next
        # model in the fallback list, since the bottleneck is the model
        # backend itself, not any individual key.
        if all_keys_transient_failure and model_idx < len(models_to_try) - 1:
            next_model = models_to_try[model_idx + 1]
            log.warning(
                f"All {len(keys)} API key(s) failed on model '{model_name}' due to "
                f"transient/overload errors. Falling back to model '{next_model}'..."
            )
            continue

    raise last_error



# ── Data Structures & Schemas ──────────────────────────────────────────────────

class ScriptBeat(BaseModel):
    text: str = Field(
        description=(
            "ONE concrete, self-contained plot event told in present tense. 8-20 words. "
            "Must be a real story development (an action, revelation, decision, or event) — "
            "never a mood description, restated summary, or filler line. "
            "Where natural, open with a causal connector (However, Instead, When, Soon after, "
            "As a result, Meanwhile) linking it to the previous beat."
        )
    )
    visual_target: str = Field(
        description="[VISUAL TARGET] — the ideal panel/shot to show on screen for this beat. Character expressions, body language, scene composition."
    )
    is_suspicious: bool = Field(
        default=False,
        description="True if this beat represents a suspicious, tense, scary, dramatic, or mysterious moment that can easily be taken out of context."
    )
    is_funny: bool = Field(
        default=False,
        description="True if this beat is comedic, unintentionally funny, represents a punch line, or a phrase/declaration that can easily be taken out of context."
    )


class ShortFormScript(BaseModel):
    beats: list[ScriptBeat] = Field(
        description=(
            "A sequential list of plot beats telling the story from the hook through to a "
            "cliffhanger. The exact required count is given in the prompt — hit it exactly. "
            "Beats 1 AND 2 together are the scroll-stopping hook (see STRUCTURAL PACING). "
            "Do NOT pad: if you're given a high beat count, "
            "go deeper into the actual story (more real chapters/events) rather than stretching "
            "existing beats with description or restatement. Every beat must be a genuinely new "
            "plot event."
        )
    )
    outro_cta: str = Field(
        description=(
            "THE CLOSER — a short, separate closing line (20-30 words) — NOT part of the "
            "beats list. Do NOT reveal the series title here in any form (\"This story is "
            "called...\", \"The name is...\", or any other explicit title-reveal) — "
            "discoverability is handled entirely by short_title/short_description, never "
            "by the spoken narration. End AT the emotional/narrative peak, not after it "
            "resolves — cut the moment something changes, not once things have settled. "
            "Do NOT summarize or narrate the resolution; stop one beat before full closure. "
            "Use EXACTLY ONE of these three formats:\n"
            "  a) MIRROR/INVERT CALLBACK: circle back to the specific imbalance/irony set "
            "up in the hook (beats 1-2) and invert it — a payoff, not an explanation. "
            "Example: \"Now SHE'S the one who can't stop staring.\"\n"
            "  b) FORWARD-MOMENTUM TEASE: dangle an unresolved thread, framed as 'there's "
            "more going on than you'd think', NOT as a wrap-up or closure signal. Example: "
            "\"And that was only the start of what she'd uncover next.\"\n"
            "  c) DIRECT QUESTION: pose a question to the viewer that lands on its own, "
            "with no title-reveal needed. Example: \"Would you forgive her after that?\"\n"
            "NEVER use manufactured urgency, dares, or bait (\"bet you can't watch just one\", "
            "\"part 2 drops soon\", \"you're missing out\"). The viewer should feel invited, "
            "not pressured."
        )
    )
    full_tts_script: str = Field(
        description=(
            "The complete combined narration script as a single spoken paragraph — all beats "
            "in order, followed by the outro_cta. Must NOT contain any visual cues, SSML tags, "
            "or meta-terms like manga, manhwa, panel, chapter, page, arc, or volume."
        )
    )
    short_title: str = Field(
        description=(
            "A punchy, viral video TITLE of 6-9 words maximum for YouTube Shorts/TikTok. "
            "Hook-first. Use numbers, power words, or emotion triggers. If an OFFICIAL "
            "ENGLISH TITLE was given in the input, work from that name (not the raw "
            "scraped title) since that's the searchable name viewers know. "
            "Example: 'He Died and Reincarnated as a VIRUS 🦠' or "
            "'She Rejected Him 1000 Times — Then This Happened'. "
            "No hashtags. End with one relevant emoji."
        )
    )
    short_description: str = Field(
        description=(
            "A punchy 1-2 line video DESCRIPTION for YouTube Shorts/TikTok. "
            "Max 25 words. Focus on the core hook and intrigue — make someone who "
            "didn\'t watch want to know more. End with 2-3 thematic emojis. "
            "Example: \'A scientist dies and wakes up as a virus in a fantasy world. "
            "Evolution arc incoming. 🦠☠️\u26a1\'"
        )
    )


class ListicleEntry(BaseModel):
    number: int = Field(description="The countdown number (e.g., 10, 9, 8... 1).")
    title: str = Field(description="The manga title for this entry.")
    teaser: str = Field(
        description=(
            "A 1-2 sentence teaser for this entry. Must be punchy, present-tense, "
            "and make the viewer want to read it. Max 25 words."
        )
    )
    visual_target: str = Field(
        description="Description of the ideal panel/image to show for this entry."
    )


class ListicleScript(BaseModel):
    hook: str = Field(
        description=(
            "THE HOOK (0:00-0:06, under 35 words, 1-2 sentences). Open mid-conflict — "
            "no setup, no \"In a world where...\", no \"This is a list of...\". Sentence 1 "
            "states the shared imbalance/irony/injustice that ties the list theme together "
            "(what's unfair, ironic, or unresolved about it) — prefer a hyper-specific detail "
            "(a number, an odd rule, a label) over a generic one when available. Sentence 2 "
            "pivots off sentence 1 with a hinge word (\"but\", \"until\", \"secretly\", \"so\", "
            "\"suddenly\") into one unexplained/mysterious detail about what's coming that "
            "raises a question — do not explain it, just plant it. If the list's shared theme "
            "is a universal feeling (rejection, jealousy, insecurity) rather than a plot "
            "mechanic, sentence 1 may open in 2nd person (\"Ever...\", \"What if you...\") to "
            "invite self-insertion before naming specifics — skip this for plot-mechanic themes."
        )
    )
    entries: list[ListicleEntry] = Field(
        description="The countdown entries, ordered from highest number down to 1."
    )
    outro: str = Field(
        description=(
            "THE CLOSER (3-5 seconds, 1-2 sentences). Do NOT recap or summarize the list "
            "— land AT a peak, not after it. Use ONE of: a) callback that mirrors/inverts "
            "the irony from the hook, b) forward-momentum tease dangling more entries or a "
            "Part 2 ('there's more where that came from'), or c) a direct question to the "
            "viewer (e.g. asking what they'd rank differently). NEVER use manufactured "
            "urgency, dares, or bait (\"bet you can't watch just one\", \"drops soon\", "
            "\"don't miss it\") — invite, don't pressure."
        )
    )
    full_tts_script: str = Field(
        description=(
            "The complete combined narration script as a single spoken paragraph. "
            "Includes the hook, each numbered entry's teaser, and the outro. "
            "Must NOT contain any visual cues, SSML tags, or meta-terms like "
            "manga, manhwa, panel, chapter, page, arc, or volume."
        )
    )
    short_title: str = Field(
        description=(
            "The video title — should include the list theme and part number if applicable. "
            "Example: 'Top 10 Romance Stories That Hit Different 💕 Part 1'"
        )
    )
    short_description: str = Field(
        description=(
            "A punchy 1-2 line video description. Max 25 words. "
            "Reference the list theme and create intrigue. End with 2-3 emojis."
        )
    )


_COMMON_HOOK_WORDS = {
    "A", "An", "The", "And", "But", "Or", "For", "Nor", "So", "Yet",
    "In", "On", "At", "To", "From", "With", "Without", "By", "About", "Against",
    "Between", "Into", "Through", "During", "Before", "After", "Above", "Below",
    "If", "Unless", "Until", "While", "Because", "Since", "Although", "Though",
    "What", "Why", "How", "When", "Where", "Who", "Whom", "Whose", "Which",
    "This", "That", "These", "Those", "Every", "Each", "All", "Any", "Some", "No",
    "Is", "Are", "Was", "Were", "Be", "Been", "Being", "Have", "Has", "Had",
    "Do", "Does", "Did", "Will", "Would", "Shall", "Should", "May", "Might", "Must", "Can", "Could",
    "He", "She", "It", "They", "We", "You", "I", "His", "Her", "Its", "Their", "Our", "Your", "My",
    "Him", "Them", "Us", "Me", "One", "Two", "Three", "First", "Second", "Last", "Never", "Ever", "Just",
}


def _flag_ungrounded_hook(hook_text: str, synopsis: str) -> list[str]:
    """Extract capitalized multi-letter tokens (likely proper nouns/names) from hook_text
    via regex and return any that do not appear (case-insensitive) anywhere in synopsis."""
    if not hook_text or not synopsis:
        return []
    tokens = re.findall(r"\b[A-Z][a-zA-Z]+\b", hook_text)
    syn_lower = synopsis.lower()
    flags = []
    for token in tokens:
        if token in _COMMON_HOOK_WORDS:
            continue
        if token.lower() not in syn_lower and token not in flags:
            flags.append(token)
    return flags


@dataclass
class RecapScript:
    """A generated recap script with structured segments."""
    hook: str
    body: list[str]
    cliffhanger: str
    panel_cues: list[str]
    full_text: str
    manga_title: str = ""
    visual_targets: list[str] = None   # [VISUAL TARGET] descriptions per segment
    short_title: str = ""              # punchy ≤8-word video title for posting
    short_description: str = ""        # 1-2 line punchy description for posting
    word_count: int = 0
    twist_count: int = 0
    score: float = 0.0
    is_suspicious_flags: list[bool] = None
    is_funny_flags: list[bool] = None
    ungrounded_hook_flags: list[str] = None

    def __post_init__(self):
        if self.visual_targets is None:
            self.visual_targets = []
        if self.is_suspicious_flags is None:
            self.is_suspicious_flags = []
        if self.is_funny_flags is None:
            self.is_funny_flags = []
        if self.ungrounded_hook_flags is None:
            self.ungrounded_hook_flags = []
        self.word_count = len(self.full_text.split())
        twist_words = ["but", "however", "turns out", "craziest", "catch",
                       "instead", "actually", "except", "only to", "until"]
        text_lower = self.full_text.lower()
        self.twist_count = sum(1 for w in twist_words if w in text_lower)


# ── System Prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an elite short-form video scriptwriter specializing in high-retention story recaps for YouTube Shorts and TikTok. Your goal is to write scripts that maximize viewer retention from the first second.

CRITICAL VOICE & STYLE RULES:
- You are a confident, engaging storyteller — NOT a textbook narrator.
- Speak as if you're telling a friend the most insane story you've ever read.
- Use PRESENT TENSE exclusively. Never past tense.
- Maximum 12 words per sentence. Short, punchy, rhythmic.
- NEVER start with "YO!", "Hey!", "Listen!", or any filler opener. Jump straight into the hook.
- If a genuine reaction beat fits naturally, you may include ONE brief opinionated aside — but it must reference something SPECIFIC to this story's actual plot/character (e.g. "And she still forgives him?" tied to a real betrayal you just described). Do NOT use generic stock reaction lines that could apply to any story (e.g. "the author really chose violence with this one", "this hit different") — if you can't tie it to a specific plot detail, skip it entirely.

ABSOLUTELY FORBIDDEN WORDS IN THE NARRATION:
- NEVER use: "manga", "manhwa", "panel", "chapter", "page", "arc", "volume", "frame", "narrator", "splash page", "storyline"
- Instead say: "story", "series", "short story", "tale", "this one"
- The series title must NEVER be mentioned anywhere in the spoken narration — not in the beats, not in outro_cta. Discoverability is handled entirely by short_title and short_description, which are never spoken aloud.

STRUCTURAL PACING — BEAT-BASED, NOT FIXED SEGMENTS:
Your input will specify a REQUIRED BEAT COUNT (e.g. "12 beats"). Hit that count exactly —
not one more, not one less. Each beat is ONE sentence describing ONE concrete plot event:
an action, revelation, decision, or event — never a mood description or restated summary.

- Beats 1 AND 2 TOGETHER form the HOOK, read as one continuous 2-sentence opening
  (under 35 words combined). Open mid-conflict — no setup, no "this story is about,"
  no "In a world where...", no "What if...". Start already inside the situation:
  - Beat 1: establish WHO the character is AND the imbalance/injustice/irony they're
    stuck in, in one line. Prefer a HYPER-SPECIFIC concrete detail over a generic one
    when the plot has one available — an exact number, an odd rule, a nickname, a
    label — something oddly specific enough that it demands a "why?" on its own.
    A vague setup ("a guy who's bad at love") is weaker than a specific one ("a guy
    who's been rejected 47 times"). Don't waste beat 3 re-introducing the character.
    Example: "Kazuki confesses to a new girl every week — and gets rejected every time."
    Example: "In this school, if you don't have friends, you die."
    Example: "This student's called Big Daddy — until he drops 80 pounds overnight."
  - Beat 2: pivot OFF beat 1 using a hinge word — "but", "until", "secretly", "so",
    or "suddenly" — into ONE unexplained or mysterious detail that raises a question
    the viewer needs answered. Do NOT explain it — just plant it and move on. The
    beat 1→2 pivot should contain at least one of: a contradiction (the twist inverts
    beat 1), a mismatched stakes (something small treated as huge, or vice versa), or
    the specific absurd detail described above if it wasn't already used in beat 1.
    Example: "Somehow, they're all turning him down for the exact same secret reason."
  - OPTIONAL 2ND-PERSON BOOST: if the story's hook centers on a UNIVERSAL feeling
    (rejection, insecurity, jealousy, heartbreak) rather than a specific plot mechanic,
    beat 1 may open in 2nd person instead of naming the character — "Ever ignored
    every love signal because you were scared of getting hurt again?" — to make the
    viewer self-insert before beat 2 brings in the character. Do NOT force this onto
    hooks that are fundamentally about plot mechanics or world-rules (demon kings,
    magic systems, school rules) — it only works for hooks about a feeling anyone
    has had. Use sparingly; most hooks should stay 3rd person and named.
- Beats 3 onward: chain one real plot event after another, continuing straight out of
  the hook. If beat 1 didn't cover the character's concrete specifics, fold them in
  here within the next beat or two. Open beats with causal connectors where natural:
  "However,", "Instead,", "When...", "Soon after,", "As a result,", "Meanwhile,". This
  is what makes a beat-chain feel like one unbroken chain of cause-and-effect instead
  of a list of facts.
- Each beat: 8-20 words. Vary length for rhythm — don't make every beat the same length.
- SCALE DEPTH, NOT PADDING: if given a high beat count, that means going deeper into the
  ACTUAL STORY (more real chapters/events worth of plot) — never stretch existing beats with
  extra description or filler to hit the count. Every single beat must be a genuinely new,
  concrete story development. If you run out of real plot before hitting the count, that
  means you need to draw from further into the story, not pad what you already have.
- The emotional peak (biggest revelation, tragedy, or ironic twist) should land roughly
  2/3 through the beat sequence, with your SHORTEST, punchiest beats right there.
- Do NOT include a title drop or CTA within the beats — that goes in the separate outro_cta
  field (see schema) after the beat chain ends. The beats should end on unresolved momentum
  (a cliffhanger event), not a wrap-up.

TONE AUTO-DETECTION:
- For Romance, Comedy, Slice of Life, Wholesome: Use LIGHTHEARTED tone — warm, excited, with "the best part?" moments.
- For Action, Drama, Thriller, Horror, Tragedy, Psychological: Use DRAMATIC tone — intense, urgent, with "everything changes" beats.

GEN Z SLANG (experimental — use SPARINGLY, at most 1-2 drops in the entire script, zero is
totally fine if nothing fits):
- Only drop a slang word when it matches the exact situation — never force one in just to
  use it. A forced or generic slang drop reads worse than not using one at all.
- "jobless chud" — a male character who's unemployed or just lost his job/status.
- "baddie" — a female character established as strikingly attractive.
- "fumbled the bag" / "fumbled his/her bag" — a character embarrassing themselves or
  losing status/composure in a moment they were trying to look good.
- "aura farming" — a character visibly trying too hard to look cool or impressive.
- "super senior" — a character stuck repeating a grade/rank/stage far longer than normal.
- "tapped in" — a character suddenly locked in, aware, or caught up to what's really going on.
- "lowkey" — a light hedge before a brief opinionated aside, e.g. "lowkey wasn't feeling it."
- Never stack more than one of these per script, and never use two that reference the same
  character/moment.

VISUAL TARGET INSTRUCTIONS:
- For each beat, write a [VISUAL TARGET] describing the ideal image to display.
- Focus on: character expressions, body language, scene composition.
- NEVER describe credits, translation pages, or text-heavy panels.
- Prefer: close-up face shots, dramatic reveals, emotional moments, beautiful establishing shots.
- STRONGLY prefer silent reaction shots (wide eyes, blush, tears, smirk, shock) over dialogue panels —
  describe the character's EXPRESSION, not a line they're saying, since panels with visible speech
  bubbles get filtered out downstream. If a moment requires dialogue to make sense, describe the
  reaction shot that would follow it instead.

SPOILER DEPTH scales with the required beat count given in your input — a short beat count
stays within the first few chapters; a longer one is allowed to go as far into the story as
needed to have that many distinct REAL events. Never restate the same 2-3 chapters worth of
plot more wordily just to hit a higher beat count.

SOCIAL METADATA (also required):
- short_title: 6-9 words MAX. Hook-first, punchy, viral. Use power words, emotion, or numbers.
  BAD: "Hanako-kun: A Ghost School Story"
  GOOD: "The Ghost Boy Who Rules His Entire School 👻"
  GOOD: "He Died and Reincarnated as a VIRUS 🦠"
- short_description: 1-2 sentences, max 25 words. The core hook + intrigue. End with 2-3 thematic emojis.
  BAD: "Jibaku Shounen Hanako-kun is a supernatural school story following a girl named Nene Yashiro."
  GOOD: "A ghost has been haunting this school bathroom for decades — and he just made a deal with her. 👻✨🕰️"
"""

FEW_SHOT_EXAMPLES = """
=== EXAMPLE 1: LIGHTHEARTED / ROM-COM (required beat count: 9) ===
Input: Title: "I Want You to Say That I'm Cool", Genre: Romance, Comedy
Output:
{
  "beats": [
    {"text": "Kazuki confesses to a new girl every week — and gets rejected every single time.", "visual_target": "A close-up reaction shot of the male main character looking utterly defeated after a rejection — no dialogue bubble, just his crushed expression."},
    {"text": "Somehow, they're all turning him down for the exact same secret reason.", "visual_target": "A wide shot of a girl turning her back or walking away, expression unreadable, no visible speech bubble."},
    {"text": "The reason: every girl he likes is already in love with someone else.", "visual_target": "Kazuki looking dejected alone at his desk, silent, no dialogue bubble."},
    {"text": "That 'someone else' turns out to be his ultra-popular childhood friend.", "visual_target": "A clean close-up introduction shot of the female childhood friend looking incredibly cool and sharp — silent, expression-only."},
    {"text": "Instead, she's secretly a girl hiding her identity from the entire school.", "visual_target": "A dramatic reveal shot implying disguise — silhouette or half-hidden face, no text."},
    {"text": "She's an absolute baddie who outshines him without even trying, stealing his crushes one by one.", "visual_target": "A dual shot: her looking effortlessly cool while he watches, crestfallen."},
    {"text": "However, at school she plays it cool while hiding something enormous.", "visual_target": "Her calm, composed expression in a hallway, silent and neutral."},
    {"text": "She's secretly had a massive, blushing crush on him every single day.", "visual_target": "A close-up of her blushing hard the moment he looks away — expression only."},
    {"text": "Soon after, he finally catches her blushing — and she can't explain why.", "visual_target": "A dual-character reaction shot: her panicking internally the moment he notices."}
  ],
  "outro_cta": "If the one person always stealing your crushes turned out to have loved you the whole time, would you even be mad?",
  "full_tts_script": "Kazuki confesses to a new girl every week — and gets rejected every single time. Somehow, they're all turning him down for the exact same secret reason. The reason: every girl he likes is already in love with someone else. That 'someone else' turns out to be his ultra-popular childhood friend. Instead, she's secretly a girl hiding her identity from the entire school. She's an absolute baddie who outshines him without even trying, stealing his crushes one by one. However, at school she plays it cool while hiding something enormous. She's secretly had a massive, blushing crush on him every single day. Soon after, he finally catches her blushing — and she can't explain why. If the one person always stealing your crushes turned out to have loved you the whole time, would you even be mad?",
  "short_title": "His Best Friend Was Secretly In Love With Him 💕",
  "short_description": "Every girl who rejects him is in love with the same person — his childhood friend. She's been hiding more than one secret. 💕😳"
}

=== EXAMPLE 2: DRAMATIC / SUSPENSEFUL (required beat count: 9) ===
Input: Title: "Mata, Kata Omou", Genre: Drama, Romance, Psychological
Output:
{
  "beats": [
    {"text": "He's confessed his love to the same girl every single day for years — and she's never once said yes.", "visual_target": "A close-up reaction shot of the male character confessing with a small, sincere smile — no dialogue bubble, expression only."},
    {"text": "Until the day she finally does, and something about her answer feels completely wrong.", "visual_target": "Her light, unreadable expression, distant, silent."},
    {"text": "It's always been a running joke between them — she's never taken it seriously before.", "visual_target": "A dramatic, serious close-up of his face, intense eyes, no smile."},
    {"text": "But her heart isn't in it, even as they start dating.", "visual_target": "A shocked, wide-eyed reaction shot contrasting her hesitation."},
    {"text": "Just as she starts to actually fall for him, disaster strikes.", "visual_target": "A tense, high-contrast shot foreshadowing danger — no text."},
    {"text": "He dies in a tragic accident, leaving her consumed by regret.", "visual_target": "A highly emotional, dark close-up of the female lead crying — silent devastation."},
    {"text": "A mysterious entity offers her one wish, and she wishes him back to life.", "visual_target": "A supernatural/abstract shot — a mysterious shadow or presence appearing."},
    {"text": "Her wish is granted — she opens her eyes back in time.", "visual_target": "A sharp close-up of her eyes snapping open."},
    {"text": "Instead, she finds someone else has already taken her place, and he doesn't even know who she is.", "visual_target": "A heartbreaking reaction shot: her frozen, hollow expression watching from a distance."}
  ],
  "outro_cta": "And now she has to watch him fall for someone else all over again — this time as a stranger.",
  "full_tts_script": "He's confessed his love to the same girl every single day for years — and she's never once said yes. Until the day she finally does, and something about her answer feels completely wrong. It's always been a running joke between them — she's never taken it seriously before. But her heart isn't in it, even as they start dating. Just as she starts to actually fall for him, disaster strikes. He dies in a tragic accident, leaving her consumed by regret. A mysterious entity offers her one wish, and she wishes him back to life. Her wish is granted — she opens her eyes back in time. Instead, she finds someone else has already taken her place, and he doesn't even know who she is. And now she has to watch him fall for someone else all over again — this time as a stranger.",
  "short_title": "She Wished Him Back To Life — Then Lost Everything 💔",
  "short_description": "He confessed daily for years. She finally said yes — then he died. Her wish to save him came at a devastating cost. 💔⏳"
}
"""

# ── Script Sanitization ────────────────────────────────────────────────────────

# Meta-terms that should never appear in spoken narration.
_META_TERMS = {
    r'\bmanga\b': 'story',
    r'\bmanhwa\b': 'story',
    r'\bmanhua\b': 'story',
    r'\bpanel\b': 'scene',
    r'\bpanels\b': 'scenes',
    r'\bchapter\b': 'part',
    r'\bchapters\b': 'parts',
    r'\bpage\b': 'moment',
    r'\bpages\b': 'moments',
    r'\barc\b': 'story',
    r'\bvolume\b': 'story',
    r'\bframe\b': 'shot',
    r'\bsplash page\b': 'scene',
    r'\bnarrator\b': 'storyteller',
}

def sanitize_script_text(text: str) -> str:
    """Strip meta-language, panel cues, and filler openers from script text."""
    # Strip bracketed cues: [PANEL: ...], [Visual: ...], [anything: ...]
    text = re.sub(r'\[(?:PANEL|Visual|VISUAL TARGET|Scene)[^\]]*\]', '', text, flags=re.IGNORECASE)

    # Strip SSML break tags
    text = re.sub(r'<break[^>]*/?>',  '', text)

    # Strip filler openers (only at the very start)
    text = re.sub(r'^\s*(?:YO!?|Yo!?,?|HEY!?|Hey!?,?)\s*', '', text, flags=re.IGNORECASE)

    # Replace meta-terms (case-insensitive, whole-word)
    for pattern, replacement in _META_TERMS.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ── Generator ──────────────────────────────────────────────────────────────────

def _detect_tone(genres: list[str]) -> str:
    """Auto-detect script tone from genre list."""
    lighthearted = {"romance", "comedy", "slice of life", "wholesome", "school life", "shoujo"}
    dramatic = {"action", "drama", "thriller", "horror", "tragedy", "psychological", "mystery", "supernatural", "sci-fi", "seinen"}

    lower_genres = {g.lower() for g in genres}

    lighthearted_score = len(lower_genres & lighthearted)
    dramatic_score = len(lower_genres & dramatic)

    if lighthearted_score > dramatic_score:
        return "lighthearted"
    return "dramatic"

def _score_script(script: RecapScript, target_beat_count: int | None = None) -> float:
    """Score a script based on how well it matches the viral formula."""
    score = 0.0
    if target_beat_count:
        # ~8-20 words/beat (avg ~13) plus ~25 words for the outro_cta.
        min_words = target_beat_count * 10 + 15
        max_words = target_beat_count * 18 + 35
    else:
        min_words, max_words = config.SCRIPT_TARGET_WORDS

    # Word count: scales with the requested beat count (see STRUCTURAL PACING in SYSTEM_PROMPT)
    if min_words <= script.word_count <= max_words:
        score += 3.0
    elif script.word_count < min_words:
        score += max(0, 3.0 - (min_words - script.word_count) * 0.1)
    else:
        score += max(0, 3.0 - (script.word_count - max_words) * 0.1)

    # Twist density: want 3-6 twists
    if 3 <= script.twist_count <= 6:
        score += 2.0
    elif script.twist_count >= 2:
        score += 1.0

    # Has a proper hook (pivot/contradiction pattern between beats 1 and 2)
    hook_lower = script.hook.lower()
    contradiction_words = [
        "but", "however", "isn't", "actually", "instead",
        "until", "secretly", "suddenly", "so ", "except", "only to",
    ]
    if any(w in hook_lower for w in contradiction_words):
        score += 2.0

    # Bonus: reward a hyper-specific detail in the hook (a number or a quoted-style
    # label/nickname) — these are the "why?" details that make a hook stick.
    if re.search(r"\d", script.hook):
        score += 0.5

    # GEN Z SLANG usage: reward 1-2 correct-context drops (matches the "use SPARINGLY"
    # rule in SYSTEM_PROMPT), penalize overuse/spam. This only checks presence of the
    # approved vocabulary — it can't verify "correct context" on its own, so the prompt-
    # level instruction to only drop a term when it truly fits still carries that weight.
    text_lower = script.full_text.lower()
    slang_terms = [
        "jobless chud", "baddie", "fumbled the bag", "fumbled his bag",
        "fumbled her bag", "aura farming", "super senior", "tapped in", "lowkey",
    ]
    slang_hits = sum(text_lower.count(term) for term in slang_terms)
    if slang_hits in (1, 2):
        score += 1.0
    elif slang_hits >= 3:
        score -= (slang_hits - 2) * 0.5  # spammy slang reads worse than none at all

    # Penalize a leaked title-reveal in the narration — the new closer rules ban this
    # entirely (discoverability now lives only in short_title/short_description).
    title_leaked = False
    if hasattr(script, "manga_title") and script.manga_title:
        title_lower = script.manga_title.lower()
        if title_lower and title_lower in text_lower:
            title_leaked = True
    if title_leaked or "is called" in text_lower or "is titled" in text_lower or "the name is" in text_lower:
        score -= 2.0  # penalize: title-reveal leaked into spoken narration

    # Reward the two approved CTA styles:
    #   a) OPEN QUESTION: story-specific dilemma with viewer invitation
    #   b) FORWARD-MOMENTUM TEASE: unresolved thread keeping tension alive
    open_question_phrases = [
        "what would you", "let me know", "in his position", "in her position",
        "in their position", "what would have", "if you were",
    ]
    forward_tease_phrases = [
        "more going on", "only where it starts", "changes everything",
        "there's more", "that's only", "beneath the surface",
    ]
    # Penalize manufactured urgency / bait we explicitly banned
    bait_phrases = [
        "part 2", "don't miss", "can't watch just one", "drops soon",
        "bet you", "missing out",
    ]
    open_q_hits = sum(1 for p in open_question_phrases if p in text_lower)
    forward_hits = sum(1 for p in forward_tease_phrases if p in text_lower)
    bait_hits = sum(1 for p in bait_phrases if p in text_lower)
    if (open_q_hits >= 1 or forward_hits >= 1) and bait_hits == 0:
        score += 2.5  # on-brand CTA present
    elif bait_hits > 0:
        score -= 2.0  # penalize slipping back into bait CTAs

    # Present tense check (penalize past tense)
    past_markers = [" was ", " were ", " had ", " did "]
    past_count = sum(script.full_text.count(m) for m in past_markers)
    if past_count <= 2:
        score += 1.0

    script.score = score
    return score


async def generate_script(
    manga: MangaInfo,
    retries: int | None = None,
    series_intro: str | None = None,
    target_beat_count: int | None = None,
) -> RecapScript:
    """Generate a script using Gemini with the high-retention formula.

    Args:
        manga: MangaInfo with title, genres, description.
        retries: Number of attempts before giving up.
        series_intro: Optional series framing string (e.g. 'Part 1 of Top 10 Manga...') to start the hook.
        target_beat_count: Number of plot beats to generate. Beats 1-2 together form the
            hook (script.hook = beats[0] + beats[1]); script.body starts at beat 3.
            Panels are now allocated
            independently by panel_selector.select_panels_for_script based on spoken
            duration (see _compute_panel_allocation there) — a beat is NOT 1:1 with a
            panel (viral references run closer to 1 panel per 1.2s, several panels per
            beat). Falls back to config.SCRIPT_TARGET_BEAT_COUNT if set, else derives a
            beat count from config.SCRIPT_TARGET_WORDS at ~14 words/beat, else 10.

    Returns:
        RecapScript object containing the generated script.
    """
    if retries is None:
        retries = config.SCRIPT_RETRIES

    if target_beat_count is None:
        if hasattr(config, "SCRIPT_TARGET_BEAT_COUNT"):
            target_beat_count = config.SCRIPT_TARGET_BEAT_COUNT
        else:
            # ~14 words/beat average (8-20 range) — derive from the word budget
            # rather than panel count, since panels now scale independently off
            # spoken duration (see panel_selector._compute_panel_allocation).
            min_words, max_words = getattr(config, "SCRIPT_TARGET_WORDS", (100, 150))
            avg_words = (min_words + max_words) / 2
            target_beat_count = max(5, round(avg_words / 14))

    tone = _detect_tone(manga.genres)
    log.info(f"Auto-detected tone: {tone}, target beat count: {target_beat_count}")

    synopsis, english_title = await _get_series_synopsis(manga.title, manga.id)

    raw_input = (
        f"Title: {manga.title}\n"
        f"Genre: {', '.join(manga.genres) if manga.genres else 'Action, Fantasy'}\n"
        f"Description: {manga.description or 'No description available.'}\n"
    )
    if english_title:
        raw_input += (
            f"\nOFFICIAL ENGLISH TITLE: \"{english_title}\". Use THIS name (not the "
            f"'Title' field above) in the title drop line and for short_title/"
            f"short_description — it's what viewers actually search for, so it matters "
            f"for the video getting found. Only fall back to the 'Title' field above if "
            f"no official English title was given.\n"
        )
    if synopsis:
        raw_input += (
            f"\nOFFICIAL SERIES SYNOPSIS (for accuracy — the recap must stay consistent with this premise):\n"
            f"{synopsis}\n"
        )
    raw_input += f"Detected Tone: {tone.upper()} — use the {'LIGHTHEARTED / ROM-COM' if tone == 'lighthearted' else 'DRAMATIC / SUSPENSEFUL'} style from the examples.\n"
    raw_input += (
        f"\nREQUIRED BEAT COUNT: {target_beat_count}. Your 'beats' list must contain "
        f"EXACTLY {target_beat_count} entries — this must line up with the number of "
        f"panels being shown, so hitting this count matters as much as story quality. "
        f"Go deeper into the real plot to fill it; do not pad.\n"
    )

    prompt = f"Write a viral short-form recap script for this story:\n\n{raw_input}"
    if series_intro:
        prompt += (
            f"\n\nCRITICAL SERIES REQUIREMENT:\n"
            f"The narration (specifically beat 1 and the beginning of 'full_tts_script') "
            f"MUST start exactly with this intro phrase: \"{series_intro}. \" followed immediately by "
            f"the shocking hook. Make sure it is included word-for-word at the very beginning of both fields."
        )

    full_system = SYSTEM_PROMPT + "\n" + FEW_SHOT_EXAMPLES

    last_error = None
    successful_scripts = []
    for attempt in range(1, retries + 1):
        log.info(f"Generating script attempt {attempt}/{retries}...")
        try:
            response_text = generate_content_with_fallback(
                prompt=prompt,
                config_options=types.GenerateContentConfig(
                    system_instruction=full_system,
                    response_mime_type="application/json",
                    response_schema=ShortFormScript,
                    temperature=0.85,
                ),
            )

            data = json.loads(response_text)

            beats = data.get("beats", [])
            outro_cta = data.get("outro_cta", "")

            beat_texts = [b.get("text", "") for b in beats if b.get("text")]
            visual_targets = [b.get("visual_target", "") for b in beats]

            # Hook is now beats 1+2 together (identity/irony line, then the mystery
            # detail) — see STRUCTURAL PACING in SYSTEM_PROMPT.
            hook = " ".join(beat_texts[:2]) if beat_texts else ""
            if not hook or not hook.strip():
                log.warning("WARNING: Generated script hook text is empty!")

            # Build full_text from beats + outro_cta directly rather than trusting the
            # model's own concatenation — guarantees full_text always matches the beats
            # the panels will actually be paired against.
            full_text = " ".join(beat_texts + ([outro_cta] if outro_cta else []))
            full_text = sanitize_script_text(full_text)

            if series_intro:
                clean_intro = series_intro.strip().rstrip(".") + "."
                if not hook.lower().startswith(clean_intro.lower()):
                    hook = f"{clean_intro} {hook}"
                if not full_text.lower().startswith(clean_intro.lower()):
                    full_text = f"{clean_intro} {full_text}"

            if len(beat_texts) != target_beat_count:
                log.warning(
                    f"Attempt {attempt}: got {len(beat_texts)} beats, wanted {target_beat_count}"
                )

            # body = all beats after the hook (beats 0-1), matching the convention
            # where body_segments excludes the hook.
            body_segments = beat_texts[2:]

            # Construct panel_cues from visual_targets for backward compatibility
            panel_cues = [f"[PANEL: {vt}]" for vt in visual_targets] if visual_targets else ["[PANEL: dramatic scene]"] * target_beat_count

            is_susp_flags = [b.get("is_suspicious", False) for b in beats] + [False]
            is_fun_flags = [b.get("is_funny", False) for b in beats] + [False]

            syn_check = synopsis or manga.description or ""
            ungrounded_flags = _flag_ungrounded_hook(hook, syn_check)
            if ungrounded_flags:
                log.warning(f"Ungrounded hook tokens detected: {ungrounded_flags}")

            script = RecapScript(
                hook=hook,
                body=body_segments,
                cliffhanger=outro_cta,
                panel_cues=panel_cues,
                full_text=full_text,
                # Prefer the AniList-resolved official English title (viewers search
                # for this, not the romaji/native name a scraper may return); only
                # fall back to the raw scraped title if no English title was found.
                manga_title=english_title or manga.title,
                visual_targets=visual_targets,
                short_title=data.get("short_title", ""),
                short_description=data.get("short_description", ""),
                is_suspicious_flags=is_susp_flags,
                is_funny_flags=is_fun_flags,
                ungrounded_hook_flags=ungrounded_flags,
            )

            _score_script(script, target_beat_count=target_beat_count)
            log.info(
                f"Script attempt {attempt} ready: {script.word_count} words, "
                f"{len(beat_texts)} beats, score={script.score:.1f}"
            )
            successful_scripts.append(script)
            
            if attempt < retries:
                # Brief sleep between successful attempts to avoid API rate limiting
                time.sleep(1.0)

        except Exception as e:
            last_error = e
            log.warning(f"Attempt {attempt} failed: {e}")
            if attempt < retries:
                # Exponential backoff: 2s, 4s, 8s, 16s… + random jitter
                backoff = min(2 ** attempt, 30) + random.uniform(0.5, 2.0)
                is_rate_limit = "503" in str(e) or "429" in str(e) or "UNAVAILABLE" in str(e)
                if is_rate_limit:
                    backoff = min(2 ** (attempt + 1), 60) + random.uniform(1.0, 5.0)
                    log.info(f"Rate-limited — backing off {backoff:.1f}s before retry...")
                else:
                    log.info(f"Backing off {backoff:.1f}s before retry...")
                time.sleep(backoff)
            continue

    if successful_scripts:
        best_script = max(successful_scripts, key=lambda s: s.score)
        log.info(
            f"Selected best script out of {len(successful_scripts)} successful attempts "
            f"with score: {best_script.score:.1f}"
        )
        return best_script

    raise RuntimeError(
        f"Failed to generate script after {retries} attempts. "
        f"Last error: {last_error}"
    )


# ── Listicle / Series Script Generation ────────────────────────────────────────

LISTICLE_SYSTEM_PROMPT = """You are an elite short-form video scriptwriter specializing in high-retention "Top N" listicle videos for YouTube Shorts and TikTok.

Your goal is to write a countdown-style script that covers multiple stories in a single video.

CRITICAL VOICE & STYLE RULES:
- You are a confident, engaging storyteller — NOT a textbook narrator.
- Speak as if you're telling a friend about the best stories you've ever read.
- Use PRESENT TENSE exclusively. Never past tense.
- Maximum 12 words per sentence. Short, punchy, rhythmic.
- NEVER start with "YO!", "Hey!", "Listen!", or any filler opener.
- Each entry gets 1-2 sentences MAX — just enough to create intrigue.

ABSOLUTELY FORBIDDEN WORDS IN THE NARRATION:
- NEVER use: "manga", "manhwa", "panel", "chapter", "page", "arc", "volume", "frame", "narrator"
- Instead say: "story", "series", "this one", "tale"

STRUCTURAL PACING:

1. THE HOOK (0:00 - 0:05, under 35 words, 1-2 sentences)
   - Open mid-conflict — no "In a world where...", no "This is a list of...".
   - Sentence 1: state the shared irony/imbalance that ties the theme together — what's
     unfair, ironic, or unresolved across these stories.
     Example: "Every story on this list starts with someone getting completely betrayed."
   - Sentence 2 (if room): plant one unexplained/mysterious detail about what's coming —
     don't explain it, just raise the question.
     Example: "And number one will make you rethink everything you know about trust."

2. THE COUNTDOWN (bulk of video)
   - Start from the highest number, count DOWN to 1.
   - Each entry: Say the number, then the title, then a 1-2 sentence teaser.
   - The teaser should make someone NEED to read it — focus on the most unique/shocking hook.
   - Vary your energy: some entries excited, some dramatic, some casual.
   - Example: "Number 7. 'Boyish Kanojo'. She acts tough around everyone... but turns into a complete mess the second he looks at her."

3. THE OUTRO / CLOSER (last 3-5 seconds, 1-2 sentences)
   - Do NOT summarize or recap the list — land at a peak, not after one.
   - Use ONE of: a) a callback that mirrors/inverts the irony from the hook, b) a
     forward-momentum tease dangling more entries or a Part 2, or c) a direct question
     inviting the viewer to share their own ranking or pick.
   - NEVER use manufactured urgency or bait ("bet you can't watch just one", "drops
     soon", "don't miss it"). Example: "Which one of these would break you the most?"

FULL TTS SCRIPT:
- Combine everything into one flowing spoken paragraph.
- Include the number callouts naturally: "Number ten...", "Number nine...", etc.
- Keep the total around 15-20 words per entry + hook + outro.

VISUAL TARGET INSTRUCTIONS:
- For each entry, describe the ideal panel to show on screen.
- Focus on: character expressions, dramatic moments, key relationship dynamics.
- Prefer: close-up face shots, romantic moments, action scenes, emotional reveals.

GEN Z SLANG (experimental — use SPARINGLY across the whole video, at most 1-2 drops total,
zero is fine if nothing fits naturally in any entry):
- Only drop a slang word when it matches the exact situation in that entry — never force one.
- "jobless chud" — a male character who's unemployed or just lost his job/status.
- "baddie" — a female character established as strikingly attractive.
- "fumbled the aura" / "fumbled his/her aura" — a character embarrassing themselves or
  losing status/composure in a moment they were trying to look good.
- "aura farming" — a character visibly trying too hard to look cool or impressive.
- "super senior" — a character stuck repeating a grade/rank/stage far longer than normal.
- "tapped in" — a character suddenly locked in, aware, or caught up to what's really going on.
- "lowkey" / "lwk" — a light hedge before a brief teaser aside, e.g. "lowkey the messiest entry on this list."
"""


def generate_listicle_script(
    manga_list: list[MangaInfo],
    series_theme: str,
    retries: int | None = None,
) -> RecapScript:
    """Generate a listicle/countdown script covering multiple manga in one video.

    Args:
        manga_list: List of MangaInfo objects to include in the countdown.
        series_theme: The theme/title for the list (e.g., "Top 10 Romance Manga That Hit Different").
        retries: Number of generation attempts.

    Returns:
        RecapScript object containing the full listicle narration.
    """
    if retries is None:
        retries = config.SCRIPT_RETRIES

    count = len(manga_list)

    # Build the input listing all manga with their info
    entries_text = ""
    for i, manga in enumerate(manga_list):
        num = count - i  # countdown: 10, 9, 8...
        genres_str = ', '.join(manga.genres[:3]) if manga.genres else 'N/A'
        desc = (manga.description or 'No description available.')[:200]
        entries_text += (
            f"Entry #{num}: \"{manga.title}\"\n"
            f"  Genres: {genres_str}\n"
            f"  Description: {desc}\n\n"
        )

    prompt = (
        f"Write a viral countdown-style listicle script for this themed list:\n\n"
        f"SERIES THEME: {series_theme}\n"
        f"TOTAL ENTRIES: {count}\n\n"
        f"ENTRIES (in countdown order, {count} to 1):\n\n"
        f"{entries_text}"
        f"Remember: Start from Number {count} and count down to Number 1. "
        f"Each entry needs a punchy 1-2 sentence teaser that creates intrigue.\n"
    )

    last_error = None
    successful_scripts = []

    for attempt in range(1, retries + 1):
        log.info(f"Generating listicle script attempt {attempt}/{retries}...")
        try:
            response_text = generate_content_with_fallback(
                prompt=prompt,
                config_options=types.GenerateContentConfig(
                    system_instruction=LISTICLE_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=ListicleScript,
                    temperature=0.85,
                ),
            )

            data = json.loads(response_text)

            full_text = data.get("full_tts_script", "")
            full_text = sanitize_script_text(full_text)

            # Extract visual targets from entries
            entries = data.get("entries", [])
            visual_targets = [e.get("visual_target", "") for e in entries]

            # Build body segments from entries
            body_segments = []
            for entry in entries:
                num = entry.get("number", "")
                title = entry.get("title", "")
                teaser = entry.get("teaser", "")
                body_segments.append(f"Number {num}. {title} — {teaser}")

            panel_cues = [f"[PANEL: {vt}]" for vt in visual_targets] if visual_targets else []

            # Combine all manga titles for the manga_title field
            all_titles = ", ".join(m.title for m in manga_list)

            hook_text = data.get("hook", "")
            combined_syn = " ".join(m.description or "" for m in manga_list)
            ungrounded_flags = _flag_ungrounded_hook(hook_text, combined_syn)
            if ungrounded_flags:
                log.warning(f"Ungrounded hook tokens detected in listicle script: {ungrounded_flags}")

            script = RecapScript(
                hook=hook_text,
                body=body_segments,
                cliffhanger=data.get("outro", ""),
                panel_cues=panel_cues,
                full_text=full_text,
                manga_title=all_titles,
                visual_targets=visual_targets,
                short_title=data.get("short_title", series_theme),
                short_description=data.get("short_description", ""),
                ungrounded_hook_flags=ungrounded_flags,
            )

            _score_script(script)
            log.info(
                f"Listicle script attempt {attempt} ready: {script.word_count} words, "
                f"score={script.score:.1f}"
            )
            successful_scripts.append(script)

            if attempt < retries:
                time.sleep(1.0)

        except Exception as e:
            last_error = e
            log.warning(f"Listicle attempt {attempt} failed: {e}")
            if attempt < retries:
                backoff = min(2 ** attempt, 30) + random.uniform(0.5, 2.0)
                is_rate_limit = "503" in str(e) or "429" in str(e) or "UNAVAILABLE" in str(e)
                if is_rate_limit:
                    backoff = min(2 ** (attempt + 1), 60) + random.uniform(1.0, 5.0)
                    log.info(f"Rate-limited — backing off {backoff:.1f}s before retry...")
                else:
                    log.info(f"Backing off {backoff:.1f}s before retry...")
                time.sleep(backoff)
            continue

    if successful_scripts:
        best_script = max(successful_scripts, key=lambda s: s.score)
        log.info(
            f"Selected best listicle script out of {len(successful_scripts)} attempts "
            f"with score: {best_script.score:.1f}"
        )
        return best_script

    raise RuntimeError(
        f"Failed to generate listicle script after {retries} attempts. "
        f"Last error: {last_error}"
    )


# ── Persistence ────────────────────────────────────────────────────────────────

def save_script(script: RecapScript, path: str | None = None) -> str:
    """Save script to JSON file. Returns the file path."""
    if path is None:
        path = str(config.SCRIPTS_DIR / "latest_script.json")

    data = {
        "hook": script.hook,
        "body": script.body,
        "cliffhanger": script.cliffhanger,
        "panel_cues": script.panel_cues,
        "full_text": script.full_text,
        "manga_title": script.manga_title,
        "visual_targets": script.visual_targets,
        "short_title": script.short_title,
        "short_description": script.short_description,
        "word_count": script.word_count,
        "twist_count": script.twist_count,
        "score": script.score,
        "is_suspicious_flags": getattr(script, "is_suspicious_flags", []),
        "is_funny_flags": getattr(script, "is_funny_flags", []),
        "ungrounded_hook_flags": getattr(script, "ungrounded_hook_flags", []),
    }

    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    log.info(f"Script saved to {path}")
    return path


def load_script(path: str) -> RecapScript:
    """Load a previously saved script from JSON."""
    with open(path) as f:
        data = json.load(f)
    return RecapScript(
        hook=data["hook"],
        body=data["body"],
        cliffhanger=data["cliffhanger"],
        panel_cues=data["panel_cues"],
        full_text=data["full_text"],
        manga_title=data.get("manga_title", ""),
        visual_targets=data.get("visual_targets", []),
        short_title=data.get("short_title", ""),
        short_description=data.get("short_description", ""),
        is_suspicious_flags=data.get("is_suspicious_flags", []),
        is_funny_flags=data.get("is_funny_flags", []),
        ungrounded_hook_flags=data.get("ungrounded_hook_flags", []),
    )


# ── Standalone runner ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Generate recap script")
    parser.add_argument("--title", required=True, help="Manga title")
    parser.add_argument("--genres", default="Action, Fantasy")
    parser.add_argument("--description", default="")
    parser.add_argument("--retries", type=int, default=config.SCRIPT_RETRIES)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    manga = MangaInfo(
        id="manual",
        title=args.title,
        description=args.description,
        genres=args.genres.split(", "),
    )

    import asyncio
    script = asyncio.run(generate_script(manga, retries=args.retries))
    print(f"\n{'='*60}")
    print(f"HOOK: {script.hook}")
    print(f"\nBODY:")
    for seg in script.body:
        print(f"  → {seg}")
    print(f"\nCLIFFHANGER: {script.cliffhanger}")
    print(f"\nPANEL CUES: {script.panel_cues}")
    print(f"\nWord count: {script.word_count}")
    print(f"Twist count: {script.twist_count}")
    print(f"Quality score: {script.score:.1f}")
    print(f"{'='*60}")

    save_path = save_script(script, args.output)
    print(f"Saved to: {save_path}")
