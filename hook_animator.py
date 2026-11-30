"""AI Hook Animator module using Playwright browser automation.

Automates web-based AI video generation (e.g. Grok Imagine Video / remove-sora-watermark AI Studio)
to convert a static manga panel into a ~4-5 second idle-animated MP4 video hook.
"""

import argparse
import asyncio
import base64
import logging
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

from playwright.async_api import TimeoutError as PlaywrightTimeoutError, async_playwright

import config

log = logging.getLogger(__name__)

# Constants & Paths
STORAGE_STATE_PATH = config.BASE_DIR / "storage_state.json"
CACHE_HOOKS_DIR = config.BASE_DIR / "cache" / "hooks"
MANUAL_HOOKS_DIR = config.BASE_DIR / "cache" / "intermediate_hooks"
DEBUG_DIR = config.BASE_DIR / "cache" / "debug"
TARGET_URL = "https://www.removesorawatermark.online/grok-imagine-video-1-5-video-generator"
STUDIO_URL = "https://www.removesorawatermark.online/ai-studio?tab=create&mode=video"

DEFAULT_HOOK_PROMPT = (
    "Static single shot. Do not reframe, recompose, crop, zoom, or change the camera angle — "
    "preserve the exact original portrait framing, composition, and 9:16 aspect ratio of the source image "
    "for the entire clip, no stretching or compressing. The character stays in the exact original pose and position.\n"
    "Idle animation only:\n"
    "Breathing: chest and shoulders rise and fall gently, slow natural rhythm.\n"
    "Blink: one slow, deliberate blink around the midpoint of the clip — eyelids fully close then reopen over about half a second. "
    "This is the only eye movement besides the glow below.\n"
    "Hair: a few loose strands sway subtly, minimal air movement.\n"
    "Hand: the raised hand near the hair shows a small shift or twitch of the fingers — not a full gesture.\n"
    "Eyes: color subtly glows pink, fading in softly partway through and holding steady — no flashing or pulsing.\n"
    "No background motion, no added elements, no changes to line art or composition. Motion stays minimal and seamlessly loopable, like a living photo.\n"
    "Duration: 6 seconds."
)


async def wait_for_manual_hook_async(
    panel_paths: Path | list[Path],
    manga_slug: str,
) -> tuple[Path, Path]:
    """Prepare a manual browser handoff and wait for the returned MP4.

    The input panels and the user's downloaded video live in a run-specific
    cache directory. The caller removes that directory after the final
    recap has been rendered.
    """
    if isinstance(panel_paths, Path):
        panel_paths = [panel_paths]
    
    handoff_dir = MANUAL_HOOKS_DIR / manga_slug
    handoff_dir.mkdir(parents=True, exist_ok=True)

    # Never accidentally consume a video left over from a previous run.
    for old_video in handoff_dir.glob("*.mp4"):
        try:
            old_video.unlink()
        except OSError as e:
            raise RuntimeError(f"Cannot remove stale manual hook {old_video}: {e}") from e

    # Copy all candidate panels
    for i, p_path in enumerate(panel_paths, 1):
        source_path = handoff_dir / f"candidate_{i}_{p_path.name}"
        shutil.copy2(p_path, source_path)

    print("\n  ┌─ MANUAL ANIMATED HOOK ─────────────────────────────────────")
    print(f"  │ Pick one of these {len(panel_paths)} panels to animate:")
    for i, p_path in enumerate(panel_paths, 1):
        print(f"  │   {i}. {handoff_dir / f'candidate_{i}_{p_path.name}'}")
    print(f"  │ Upload your choice to the animation website:")
    print(f"  │   {TARGET_URL}")
    print(f"  │ Then save/download the resulting MP4 into:")
    print(f"  │   {handoff_dir}")
    print("  │ The pipeline will continue automatically when an MP4 appears.")
    print("  │ Press Ctrl-C to cancel this run.")
    print("  └─────────────────────────────────────────────────────────────\n")

    while True:
        candidates = sorted(
            (p for p in handoff_dir.glob("*.mp4") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for candidate in candidates:
            try:
                if candidate.stat().st_size > 0:
                    log.info("Manual animated hook found: %s", candidate.name)
                    return candidate, handoff_dir
            except OSError:
                continue
        await asyncio.sleep(2)


def cleanup_manual_hook_dir(handoff_dir: Path | None) -> None:
    """Remove a completed manual hook handoff directory."""
    if handoff_dir and handoff_dir.exists():
        shutil.rmtree(handoff_dir)
        log.info("Cleaned up manual hook handoff: %s", handoff_dir)

# Generation time varies substantially with queue load.  The old fixed
# 150-second loop expired without logging anything, then retried the exact
# same request.  Keep it configurable so a slow queue can be tolerated
# without requiring a code change.
GENERATION_TIMEOUT_SECONDS = float(
    getattr(config, "HOOK_GENERATION_TIMEOUT_SECONDS", 300)
)
POLL_INTERVAL_SECONDS = 3


async def _human_delay(min_sec: float = 0.8, max_sec: float = 2.0):
    """Introduce natural human-like delay between actions for anti-bot hygiene."""
    await asyncio.sleep(random.uniform(min_sec, max_sec))


async def collect_daily_rewards(page) -> None:
    """Attempt to claim daily login bonus/rewards if check-in button is visible."""
    try:
        log.info("Checking for daily reward / check-in button...")
        selectors = [
            "button:has-text('Claim')",
            "button:has-text('Check-in')",
            "button:has-text('Daily Reward')",
            "button:has-text('Sign in')",
        ]
        for sel in selectors:
            btn = page.locator(sel).first
            if await btn.is_visible(timeout=1500):
                log.info(f"Clicking daily reward button ({sel})...")
                await btn.click()
                await _human_delay(1.0, 2.5)
                break
    except Exception as e:
        log.debug(f"Daily reward check skipped: {e}")


async def _save_video_element(page, output_video_path: Path) -> bool:
    """Save the first usable video element, including blob URLs.

    ``urllib`` cannot download a browser-local ``blob:`` URL.  In that case
    fetch the blob inside the page and return its bytes as base64.  For normal
    HTTP URLs, retain the browser's cookies/user agent by using page.evaluate
    as well.
    """
    video = page.locator("video").first
    if await video.count() == 0:
        return False

    try:
        media_url = await video.evaluate(
            """video => video.currentSrc || video.src ||
            (video.querySelector('source') && video.querySelector('source').src) || ''"""
        )
    except Exception:
        return False

    if not media_url or not str(media_url).startswith(("http", "blob:", "data:")):
        return False

    try:
        encoded = await video.evaluate(
            """async video => {
                const url = video.currentSrc || video.src ||
                    (video.querySelector('source') && video.querySelector('source').src);
                if (!url) return '';
                if (url.startsWith('data:')) return url.split(',', 2)[1] || '';
                const response = await fetch(url);
                if (!response.ok) throw new Error(`video fetch failed: ${response.status}`);
                const bytes = new Uint8Array(await response.arrayBuffer());
                let binary = '';
                const chunk = 0x8000;
                for (let i = 0; i < bytes.length; i += chunk) {
                    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
                }
                return btoa(binary);
            }"""
        )
        if encoded:
            output_video_path.write_bytes(base64.b64decode(encoded))
            return output_video_path.exists() and output_video_path.stat().st_size > 0
    except Exception as e:
        log.debug(f"Video element found but could not be downloaded ({media_url}): {e}")
    return False


CHROME_DATA_DIR = config.BASE_DIR / "cache" / "chrome_user_data"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36"
)


async def _launch_browser_context(p, headless: bool = False):
    """Launch stealth Chrome persistent context bypassing Google SSO anti-bot checks."""
    CHROME_DATA_DIR.mkdir(parents=True, exist_ok=True)

    stealth_args = [
        "--disable-blink-features=AutomationControlled",
        "--no-sandbox",
        "--disable-infobars",
        "--disable-dev-shm-usage",
        # Chrome can abort before Playwright gets a page when Crashpad tries
        # to write the user's global crash settings (notably on macOS with a
        # restricted terminal/sandbox).
        "--disable-crash-reporter",
        "--disable-breakpad",
    ]
    ignore_args = ["--enable-automation"]

    # Try launching real installed Google Chrome first for maximum Google SSO anti-bot bypass
    try:
        log.info("Launching installed Google Chrome with anti-bot stealth settings...")
        context = await p.chromium.launch_persistent_context(
            user_data_dir=str(CHROME_DATA_DIR),
            channel="chrome",
            headless=headless,
            args=stealth_args,
            ignore_default_args=ignore_args,
            viewport={"width": 1280, "height": 800},
            user_agent=DEFAULT_USER_AGENT,
        )
        return context
    except Exception as chrome_err:
        log.warning(f"Could not launch channel='chrome': {chrome_err}. Falling back to standard Chromium...")
        context = await p.chromium.launch_persistent_context(
            user_data_dir=str(CHROME_DATA_DIR),
            headless=headless,
            args=stealth_args,
            ignore_default_args=ignore_args,
            viewport={"width": 1280, "height": 800},
            user_agent=DEFAULT_USER_AGENT,
        )
        return context


async def generate_animated_hook_async(
    panel_path: Path,
    prompt_text: str = DEFAULT_HOOK_PROMPT,
    output_dir: Optional[Path] = None,
    headless: bool = True,
    max_retries: int = 1,
) -> Optional[Path]:
    """Automate AI video generation for a panel image using Playwright.

    Args:
        panel_path: Path to static input panel PNG/JPG.
        prompt_text: Idle animation prompt text.
        output_dir: Directory to save generated MP4 clip.
        headless: Run browser in headless mode.
        max_retries: Number of retries on failure before falling back.

    Returns:
        Path to local MP4 video file on success, or None on failure (triggering static fallback).
    """
    panel_path = Path(panel_path)
    if not panel_path.exists():
        log.error(f"Panel image not found: {panel_path}")
        return None

    if output_dir is None:
        output_dir = CACHE_HOOKS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    output_video_path = output_dir / f"hook_animated_{panel_path.stem}.mp4"

    # Return cached video if already generated
    if output_video_path.exists() and output_video_path.stat().st_size > 0:
        log.info(f"Using cached animated hook video: {output_video_path.name}")
        return output_video_path

    log.info(f"Starting AI hook animation for panel: {panel_path.name}...")
    print(f"  🎬 Automating AI video generation for hook panel ({panel_path.name})...")

    for attempt in range(1, max_retries + 2):
        if attempt > 1:
            log.info(f"Retrying AI video generation (attempt {attempt}/{max_retries + 1})...")

        try:
            async with async_playwright() as p:
                context = await _launch_browser_context(p, headless=headless)
                page = context.pages[0] if context.pages else await context.new_page()

                log.info(f"Navigating to {STUDIO_URL}...")
                await page.goto(STUDIO_URL, wait_until="domcontentloaded", timeout=45000)
                await _human_delay(1.5, 3.0)

                # Attempt daily rewards check
                await collect_daily_rewards(page)

                # Locate file input element
                file_input = page.locator("input[type='file']").first
                if not await file_input.count():
                    # Fallback to general studio upload target
                    await page.goto(TARGET_URL, wait_until="domcontentloaded", timeout=45000)
                    await _human_delay(1.5, 2.5)
                    file_input = page.locator("input[type='file']").first

                if await file_input.count():
                    log.info("Uploading panel image...")
                    await file_input.set_input_files(str(panel_path))
                    await _human_delay(1.0, 2.0)
                else:
                    log.warning("File input element not immediately found — looking for upload area...")
                    upload_btn = page.locator("text=/upload|reference/i").first
                    if await upload_btn.is_visible(timeout=3000):
                        async with page.expect_file_chooser() as fc_info:
                            await upload_btn.click()
                        file_chooser = await fc_info.value
                        await file_chooser.set_files(str(panel_path))

                # Fill prompt text
                prompt_box = page.locator("textarea, input[type='text']").first
                if await prompt_box.is_visible(timeout=5000):
                    log.info("Entering idle animation prompt...")
                    await prompt_box.click()
                    await prompt_box.fill(prompt_text)
                    await _human_delay(0.5, 1.2)

                # Click generate button
                gen_button = page.locator("button:has-text('Generate'), button:has-text('Create'), button[type='submit']").first
                if await gen_button.is_visible(timeout=5000):
                    log.info("Clicking Generate button...")
                    await gen_button.click()
                    print("  ⌛ Waiting for AI video generation to complete (~30-90s)...")
                else:
                    log.warning("Generate button not found with primary selectors — attempting form submit...")

                # Wait for completed video element or a download link.
                # The site may take longer than 150s when its queue is busy,
                # and completed media is often exposed as a browser blob URL.
                video_downloaded = False
                start_time = time.time()
                deadline = start_time + GENERATION_TIMEOUT_SECONDS
                log.info(
                    "Waiting up to %.0fs for generated video...",
                    GENERATION_TIMEOUT_SECONDS,
                )
                while time.time() < deadline:
                    await asyncio.sleep(POLL_INTERVAL_SECONDS)

                    if await _save_video_element(page, output_video_path):
                        log.info("Downloaded generated video from video element.")
                        video_downloaded = True
                        break

                    # is_visible(timeout=...) raises when the link is not
                    # present yet; that is normal during polling.
                    dl_link = page.locator("a[download], a:has-text('Download')").first
                    try:
                        visible = await dl_link.is_visible(timeout=500)
                    except PlaywrightTimeoutError:
                        visible = False
                    if visible:
                        try:
                            async with page.expect_download(timeout=30000) as dl_info:
                                await dl_link.click()
                            dl = await dl_info.value
                            await dl.save_as(str(output_video_path))
                            video_downloaded = True
                            break
                        except PlaywrightTimeoutError:
                            log.debug("Download control appeared but produced no download yet.")

                if not video_downloaded:
                    log.warning(
                        "AI video did not become downloadable within %.0fs; retrying.",
                        GENERATION_TIMEOUT_SECONDS,
                    )

                await context.close()

                if video_downloaded and output_video_path.exists() and output_video_path.stat().st_size > 0:
                    log.info(f"Successfully generated AI animated video hook: {output_video_path.name}")
                    print(f"  ✅ AI animated video hook ready: {output_video_path.name}")
                    return output_video_path

        except Exception as e:
            log.warning(f"Playwright automation attempt {attempt} failed: {e}")
            try:
                screenshot_path = DEBUG_DIR / f"animator_error_attempt_{attempt}.png"
                if 'page' in locals() and not page.is_closed():
                    await page.screenshot(path=str(screenshot_path))
                    log.info(f"Saved diagnostic error screenshot to {screenshot_path.name}")
            except Exception:
                pass

    log.warning("AI video generation failed after retries — falling back to static hook panel.")
    print("  ⚠ AI video generation unavailable — falling back to static panel hook.")
    return None


def generate_animated_hook(
    panel_path: Path,
    prompt_text: str = DEFAULT_HOOK_PROMPT,
    output_dir: Optional[Path] = None,
    headless: bool = True,
) -> Optional[Path]:
    """Synchronous wrapper for generate_animated_hook_async."""
    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(lambda: asyncio.run(generate_animated_hook_async(
                    panel_path=panel_path,
                    prompt_text=prompt_text,
                    output_dir=output_dir,
                    headless=headless,
                )))
                return future.result()
        else:
            return asyncio.run(generate_animated_hook_async(
                panel_path=panel_path,
                prompt_text=prompt_text,
                output_dir=output_dir,
                headless=headless,
            ))
    except Exception as e:
        log.error(f"Error executing generate_animated_hook: {e}")
        return None


async def interactive_login():
    """Launch a headed browser for the user to sign into Google account once and save storage state."""
    log.info("Launching headed browser for interactive login setup...")
    print(f"\n{'='*60}")
    print("  INTERACTIVE LOGIN SETUP")
    print("  Please log into your Google account in the opened browser window.")
    print("  Close the browser window when finished to save your login session.")
    print(f"{'='*60}\n")

    async with async_playwright() as p:
        context = await _launch_browser_context(p, headless=False)
        page = context.pages[0] if context.pages else await context.new_page()

        await page.goto("https://www.removesorawatermark.online/grok-imagine-video-1-5-video-generator")

        # Wait until user closes page or browser
        try:
            while len(context.pages) > 0 and not page.is_closed():
                await asyncio.sleep(1)
        except Exception:
            pass

        # Save storage state
        await context.storage_state(path=str(STORAGE_STATE_PATH))
        print(f"\n  ✓ Login session saved to {STORAGE_STATE_PATH}")
        await context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Hook Animator - Playwright Automation")
    parser.add_argument("--login", action="store_true", help="Launch headed browser to log in and save storage state")
    parser.add_argument("--panel", type=str, help="Path to test panel image")
    args = parser.parse_args()

    if args.login:
        asyncio.run(interactive_login())
    elif args.panel:
        res = generate_animated_hook(Path(args.panel), headless=False)
        print("Result:", res)
    else:
        parser.print_help()
