#!/usr/bin/env python3
"""
TikTok Voiceover Agent

Analyzes your video with Claude vision, writes a viral TikTok script,
generates a human-sounding voiceover via ElevenLabs, and merges it with
your video using ffmpeg.

Usage:
    python tiktok_voiceover_agent.py --video clip.mp4 [OPTIONS]

Options:
    --video PATH    Input video file (MP4, MOV, AVI, etc.)
    --niche TEXT    Content niche: fitness, cooking, finance, motivation, etc.
    --style TEXT    Script style: hype|calm|storytelling|educational|inspirational
    --voice TEXT    ElevenLabs voice name (default: auto-matched to style)
    --mute          Mute original video audio (default: blend at 15% volume)
    --output PATH   Output file (default: tiktok_TIMESTAMP.mp4)
    --verbose       Show Claude thinking and extra logs

Requirements:
    ANTHROPIC_API_KEY and ELEVENLABS_API_KEY env vars; ffmpeg installed
"""

import anthropic
import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

try:
    from elevenlabs.client import ElevenLabs
    from elevenlabs import save as el_save
except ImportError:
    print("Missing dependency: pip install elevenlabs", file=sys.stderr)
    sys.exit(1)

# ─── Clients ───────────────────────────────────────────────────────────────────

anthropic_client = anthropic.Anthropic()
el_client = ElevenLabs(api_key=os.environ.get("ELEVENLABS_API_KEY", ""))

# Style → ElevenLabs voice name mapping
VOICE_MAP: dict[str, str] = {
    "hype":          "Adam",
    "calm":          "Rachel",
    "storytelling":  "Josh",
    "educational":   "Daniel",
    "inspirational": "Bella",
}
DEFAULT_VOICE = "Rachel"

# ─── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a viral TikTok content strategist and scriptwriter. You create scripts that consistently reach millions of views by applying proven retention and hook mechanics.

**The Viral Script Framework:**

Hook (0–3 sec) — grab or lose the viewer here:
- Pattern interrupt: say something unexpected or counterintuitive
- Bold claim: "Nobody tells you this", "This changed everything"
- Direct address: "If you do X, stop right now"
- Open loop: start a story mid-action, withhold the payoff

Retention Architecture (rest of video):
- Reset attention every 5–7 seconds with "but here's the thing", "plot twist", "wait"
- Mix short punchy lines (4–6 words) with one longer payoff sentence
- Each section ends on a micro-hook that pulls the viewer forward

Tone Rules:
- Write exactly how a real person talks out loud — not how they write
- Active voice, present tense, contractions ("you're", "it's", "don't")
- Max ~12 words per sentence for fast-paced content
- 150–170 words per minute speaking pace — calibrate to the video duration

Emotional Levers to Use:
- Curiosity gap: hint at the payoff without giving it yet
- Social proof: "top 1%", "most people don't know..."
- FOMO: what they're leaving on the table
- Transformation: frame as a before/after journey

IMPORTANT: Return valid JSON only — no markdown code fences, no preamble, no trailing text.

{
  "hook": "opening 1–2 sentences that grab attention in the first 3 seconds",
  "script": "complete voiceover text, natural spoken language, no stage directions or parentheticals",
  "voice_style": "hype|calm|storytelling|educational|inspirational",
  "estimated_duration_seconds": <integer matching script length to speaking pace>,
  "viral_techniques": ["list of specific techniques used in this script"],
  "caption": "TikTok caption text followed by relevant hashtags"
}"""

# ─── Frame Extraction ──────────────────────────────────────────────────────────

def _get_video_duration(video_path: str) -> float:
    """Return video duration in seconds via ffprobe."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "quiet", "-print_format", "json",
            "-show_streams", "-show_format", video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video" and "duration" in stream:
            return float(stream["duration"])
    return float(info.get("format", {}).get("duration", 30.0))


def _video_has_audio(video_path: str) -> bool:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", video_path],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def extract_frames(video_path: str, num_frames: int = 8) -> tuple[list[dict], float]:
    """Extract evenly-spaced frames as base64 JPEG image blocks for Claude."""
    duration = _get_video_duration(video_path)
    frames: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        for i in range(num_frames):
            timestamp = duration * (i + 0.5) / num_frames
            frame_path = os.path.join(tmp, f"frame_{i:02d}.jpg")
            subprocess.run(
                [
                    "ffmpeg", "-ss", f"{timestamp:.3f}", "-i", video_path,
                    "-vframes", "1", "-q:v", "3", "-vf", "scale=720:-1",
                    frame_path, "-y",
                ],
                capture_output=True, check=True,
            )
            img_data = base64.standard_b64encode(Path(frame_path).read_bytes()).decode()
            frames.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": img_data},
            })

    return frames, duration


# ─── Script Generation ─────────────────────────────────────────────────────────

def generate_script(
    frames: list[dict],
    duration: float,
    niche: str,
    style: str,
    verbose: bool,
) -> dict:
    """Ask Claude to analyze the video frames and return a viral TikTok script JSON."""
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"These {len(frames)} frames are extracted evenly from a {duration:.1f}-second video.\n"
                f"Niche: {niche or 'general — infer from the visuals'}\n"
                f"Desired style: {style or 'auto-detect from content'}\n\n"
                "Analyze what's happening in the video, then write a viral TikTok voiceover "
                "script that fits within the video duration. Return valid JSON only."
            ),
        },
        *frames,
    ]

    if verbose:
        print("   Sending frames to Claude…", flush=True)

    response = anthropic_client.messages.create(
        model="claude-opus-4-7",
        max_tokens=4096,
        thinking={"type": "enabled", "budget_tokens": 8000},
        system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": content}],
    )

    if verbose:
        for block in response.content:
            if block.type == "thinking":
                snippet = block.thinking[:400].replace("\n", " ")
                print(f"\n   [thinking] {snippet}…", flush=True)

    for block in response.content:
        if block.type == "text":
            text = block.text.strip()
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                match = re.search(r"\{[\s\S]*\}", text)
                if match:
                    return json.loads(match.group())
                raise ValueError(f"Claude did not return valid JSON:\n{text}")

    raise ValueError("No text block found in Claude response")


# ─── Voiceover Generation ──────────────────────────────────────────────────────

def generate_voiceover(script_data: dict, voice_override: str, audio_path: str) -> None:
    """Convert the script to speech using ElevenLabs and save to audio_path."""
    style = script_data.get("voice_style", "calm")
    voice = voice_override or VOICE_MAP.get(style, DEFAULT_VOICE)
    script_text = script_data["script"]

    print(f"   Voice: {voice}  |  Style: {style}", flush=True)

    audio = el_client.generate(
        text=script_text,
        voice=voice,
        model="eleven_turbo_v2_5",
    )
    el_save(audio, audio_path)


# ─── Video Assembly ────────────────────────────────────────────────────────────

def merge_audio_video(
    video_path: str,
    audio_path: str,
    output_path: str,
    mute_original: bool,
) -> None:
    """Mix the voiceover with the original video audio and write the final file."""
    has_audio = _video_has_audio(video_path)
    mix_original = has_audio and not mute_original

    if mix_original:
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex",
            "[0:a]volume=0.15[orig];[orig][1:a]amix=inputs=2:duration=first[out]",
            "-map", "0:v",
            "-map", "[out]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-map", "0:v",
            "-map", "1:a",
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-1000:]}")


# ─── Main Pipeline ─────────────────────────────────────────────────────────────

def run(
    video: str,
    niche: str,
    style: str,
    voice: str,
    mute: bool,
    output: str,
    verbose: bool,
) -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output or f"tiktok_{stamp}.mp4"

    print("\n🎬 Step 1 — Extracting video frames…", flush=True)
    frames, duration = extract_frames(video)
    print(f"   {len(frames)} frames from {duration:.1f}s video", flush=True)

    print("\n✍️  Step 2 — Generating viral TikTok script (Claude)…", flush=True)
    script_data = generate_script(frames, duration, niche, style, verbose)

    print("\n📋 Script:")
    print(f"   Hook      : {script_data.get('hook', '')}")
    print(f"   Style     : {script_data.get('voice_style', '')}")
    print(f"   ~Duration : {script_data.get('estimated_duration_seconds', '?')}s")
    print(f"   Techniques: {', '.join(script_data.get('viral_techniques', []))}")
    print(f"\n{script_data.get('script', '')}\n")

    print("\n🎙️  Step 3 — Creating human voiceover (ElevenLabs)…", flush=True)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        audio_path = f.name
    try:
        generate_voiceover(script_data, voice, audio_path)
        print(f"   Audio written to temp file", flush=True)

        print("\n🎞️  Step 4 — Merging voiceover with video…", flush=True)
        merge_audio_video(video, audio_path, output_path, mute)
    finally:
        os.unlink(audio_path)

    print(f"\n✅ Done!  →  {Path(output_path).resolve()}")
    print(f"\n📱 Caption for TikTok:\n\n{script_data.get('caption', '')}\n")


# ─── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add a viral human AI voiceover to your TikTok video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --video clip.mp4\n"
            "  %(prog)s --video clip.mp4 --niche fitness --style hype\n"
            "  %(prog)s --video clip.mp4 --voice Josh --mute --output final.mp4"
        ),
    )
    parser.add_argument("--video", required=True, metavar="PATH",
                        help="Input video file (MP4, MOV, AVI, etc.)")
    parser.add_argument("--niche", metavar="TEXT", default="",
                        help="Content niche: fitness, cooking, finance, motivation, etc.")
    parser.add_argument("--style", metavar="TEXT", default="",
                        choices=["hype", "calm", "storytelling", "educational", "inspirational", ""],
                        help="Voiceover style (default: auto-detected from content)")
    parser.add_argument("--voice", metavar="NAME", default="",
                        help="ElevenLabs voice name (default: auto-matched to style)")
    parser.add_argument("--mute", action="store_true",
                        help="Mute original video audio entirely")
    parser.add_argument("--output", metavar="PATH", default="",
                        help="Output video path (default: tiktok_TIMESTAMP.mp4)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show Claude thinking and extra debug output")

    args = parser.parse_args()

    if not Path(args.video).exists():
        print(f"Error: video not found — {args.video}", file=sys.stderr)
        sys.exit(1)

    if subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0:
        print("Error: ffmpeg not found. Install: brew install ffmpeg  (or apt install ffmpeg)", file=sys.stderr)
        sys.exit(1)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)

    if not os.environ.get("ELEVENLABS_API_KEY"):
        print("Error: ELEVENLABS_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)

    print("🎯 TikTok Voiceover Agent")
    print("=" * 60)
    print(f"Video   : {args.video}")
    if args.niche:
        print(f"Niche   : {args.niche}")
    if args.style:
        print(f"Style   : {args.style}")
    if args.voice:
        print(f"Voice   : {args.voice}")
    print(f"Output  : {args.output or 'tiktok_TIMESTAMP.mp4'}")
    print("Models  : claude-opus-4-7  +  ElevenLabs eleven_turbo_v2_5")
    print("=" * 60)

    run(
        video=args.video,
        niche=args.niche,
        style=args.style,
        voice=args.voice,
        mute=args.mute,
        output=args.output,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
