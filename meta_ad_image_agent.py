#!/usr/bin/env python3
"""
Meta Ad Image Agent

Analyzes reference Meta ad images you like, extracts their visual style, then
generates similar ad images featuring your products using AI image generation.

Setup:
    pip install anthropic fal-client
    export ANTHROPIC_API_KEY="your-key"
    export FAL_KEY="your-fal-key"   # free key at fal.ai

Usage:
    python meta_ad_image_agent.py \\
        --reference-ads ad1.jpg ad2.jpg \\
        --product-images product.png \\
        --product-desc "Premium wireless headphones" \\
        --count 3 --format landscape

    # Without a product image (text-to-image):
    python meta_ad_image_agent.py \\
        --reference-ads inspo1.jpg inspo2.jpg \\
        --product-desc "Organic skincare serum by GlowLab" \\
        --count 5 --format square
"""

import anthropic
import argparse
import base64
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

client = anthropic.Anthropic()

# ─── Constants ─────────────────────────────────────────────────────────────────

META_AD_SIZES: dict[str, tuple[int, int]] = {
    "landscape": (1200, 628),   # Facebook news feed, link ads
    "square":    (1080, 1080),  # Instagram / Facebook feed
    "story":     (1080, 1920),  # Instagram / Facebook Stories & Reels
}

# fal.ai models
FAL_MODEL_WITH_IMAGE = "fal-ai/flux-pro/kontext"   # image-conditioned generation
FAL_MODEL_TEXT_ONLY  = "fal-ai/flux/dev"           # text-to-image

# ─── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a world-class Meta advertising creative director and AI art director.
Your expertise spans performance marketing, visual design, and generating AI image prompts
for Meta ads (Facebook, Instagram, Stories, Reels).

═══ YOUR ANALYSIS FRAMEWORK ═══

When examining REFERENCE ADS, extract every visual element:
• Aesthetic category: minimalist / bold-graphic / lifestyle / product-hero / UGC-style / luxury / playful
• Color palette: dominant background tone (warm/cool, bright/muted), accent colors, text color if visible
• Composition: product placement (centered, off-center, left/right, floating, hands-holding, lifestyle scene)
• Lighting: studio clean / natural warm / dramatic / flat matte / high-contrast
• Background treatment: solid color / gradient / blurred environment / textured / lifestyle scene
• Visual density: generous negative space vs information-rich
• Mood & emotion: aspirational / practical / urgent / friendly / premium / playful
• Text/copy style: large headline overlay / minimal label / badge-sticker / no text
• Depth cues: flat 2D feel vs 3D depth / shadows / reflections

When examining PRODUCT IMAGES, note:
• Shape, color, material finish (matte/glossy/transparent)
• Key visual differentiators that should appear in the ad
• Brand tier signals (packaging style, materials, etc.)

═══ PROMPT WRITING RULES ═══

Write image generation prompts that are:
1. Highly specific and visual — concrete nouns and adjectives, no abstract concepts
2. Structured: [main subject & action] + [lighting] + [background] + [color palette] + [mood] + [quality tags]
3. 150–300 words for complex scenes; shorter for simple product-hero shots
4. End every prompt with: "professional advertising photography, Meta ad creative, ultra sharp, high resolution"
5. Negative prompt: "text, watermark, logo, blurry, low quality, distorted, cartoon, ugly, out of frame"

═══ WORKFLOW ═══

Step 1 — Load every image file listed in the user message using `load_image`.
Step 2 — Analyze all reference ads as a set; identify the unifying visual language.
Step 3 — Analyze product images; understand how the product should be featured.
Step 4 — Plan the requested number of distinct variations:
         each variation should have a unique compositional angle or scene treatment
         while staying true to the reference ad aesthetic.
Step 5 — Call `generate_ad_image` for each variation with a complete, specific prompt.
Step 6 — Call `save_results` with a full markdown report (style analysis + variation notes + A/B testing tips).
"""

# ─── Tool Definitions ──────────────────────────────────────────────────────────

TOOLS: list[dict] = [
    {
        "name": "load_image",
        "description": (
            "Load a local image file so you can visually analyze it. "
            "Call this for every reference ad image and every product image before analyzing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Absolute or relative path to the image file (PNG, JPG, JPEG, WebP)",
                },
                "label": {
                    "type": "string",
                    "description": "Descriptive label, e.g. 'Reference Ad 1' or 'Product – Front View'",
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "generate_ad_image",
        "description": (
            "Generate a Meta ad image using fal.ai Flux. "
            "Provide a highly detailed, visual image generation prompt based on your style analysis. "
            "If a product image path is available, pass it as `product_image_path` and the model "
            "will use it as a visual base (image-conditioned generation). "
            "The generated image is saved to the output directory automatically."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "Detailed image generation prompt (150–300 words). "
                        "Must be highly visual and specific — lighting, colors, composition, mood, background."
                    ),
                },
                "negative_prompt": {
                    "type": "string",
                    "description": "Elements to avoid in the generated image",
                },
                "product_image_path": {
                    "type": "string",
                    "description": (
                        "Optional path to a product image. When provided, the model uses it "
                        "as a visual base (flux-kontext image conditioning) so the product "
                        "appears in the generated ad."
                    ),
                },
                "format": {
                    "type": "string",
                    "enum": ["landscape", "square", "story"],
                    "description": (
                        "Meta ad format — "
                        "landscape=1200×628 (Facebook news feed), "
                        "square=1080×1080 (Instagram/Facebook feed), "
                        "story=1080×1920 (Stories & Reels)"
                    ),
                },
                "variation_name": {
                    "type": "string",
                    "description": "Short descriptive name for this variation, e.g. 'Lifestyle Close-Up'",
                },
            },
            "required": ["prompt", "format", "variation_name"],
        },
    },
    {
        "name": "save_results",
        "description": (
            "Save a markdown report summarising the style analysis, each variation generated, "
            "and A/B testing recommendations. Call this once after all images are generated."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": (
                        "Full markdown report covering: style analysis of reference ads, "
                        "product visual notes, description of each generated variation, "
                        "A/B testing recommendations, and next steps."
                    ),
                },
            },
            "required": ["summary"],
        },
    },
]

# ─── Tool Handlers ──────────────────────────────────────────────────────────────

_MEDIA_TYPES = {
    ".png":  "image/png",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif":  "image/gif",
}


def _handle_load_image(file_path: str, label: str = "") -> list[dict]:
    path = Path(file_path)
    if not path.exists():
        return [{"type": "text", "text": f"Error: file not found — {file_path}"}]

    media_type = _MEDIA_TYPES.get(path.suffix.lower())
    if not media_type:
        return [{"type": "text", "text": f"Error: unsupported format '{path.suffix}'. Use PNG, JPG, or WebP."}]

    try:
        image_data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        size_kb = path.stat().st_size / 1024
        display_label = label or path.name
        return [
            {"type": "text", "text": f"Image loaded: {display_label} ({size_kb:.1f} KB)"},
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
        ]
    except Exception as exc:
        return [{"type": "text", "text": f"Error loading image: {exc}"}]


def _handle_generate_ad_image(
    prompt: str,
    format: str,
    variation_name: str,
    output_dir: Path,
    product_image_path: str = "",
    negative_prompt: str = "text, watermark, logo, blurry, low quality, distorted, ugly, out of frame",
) -> str:
    try:
        import fal_client  # type: ignore[import]
    except ImportError:
        return (
            "fal-client not installed — run: pip install fal-client\n\n"
            f"Prompt for manual use:\n{prompt}"
        )

    if not os.environ.get("FAL_KEY"):
        return (
            "FAL_KEY environment variable not set — get a free key at fal.ai\n\n"
            f"Prompt for manual use:\n{prompt}"
        )

    width, height = META_AD_SIZES.get(format, META_AD_SIZES["landscape"])
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in variation_name.lower())[:30]
    output_path = output_dir / f"ad_{safe_name}_{timestamp}.jpg"

    try:
        if product_image_path and Path(product_image_path).exists():
            print("    Uploading product image to fal.ai…", flush=True)
            image_url = fal_client.upload_file(product_image_path)
            print(f"    Generating with image reference ({FAL_MODEL_WITH_IMAGE})…", flush=True)
            result = fal_client.subscribe(
                FAL_MODEL_WITH_IMAGE,
                arguments={
                    "prompt": prompt,
                    "image_url": image_url,
                    "guidance_scale": 3.5,
                    "num_inference_steps": 28,
                    "output_format": "jpeg",
                    "num_images": 1,
                },
            )
        else:
            print(f"    Generating from text prompt ({FAL_MODEL_TEXT_ONLY})…", flush=True)
            result = fal_client.subscribe(
                FAL_MODEL_TEXT_ONLY,
                arguments={
                    "prompt": prompt,
                    "image_size": {"width": width, "height": height},
                    "num_inference_steps": 28,
                    "guidance_scale": 3.5,
                    "num_images": 1,
                    "enable_safety_checker": True,
                    "output_format": "jpeg",
                },
            )

        image_url = result["images"][0]["url"]
        urllib.request.urlretrieve(image_url, output_path)
        return f"Saved: {output_path.resolve()}  ({format} {width}×{height})"

    except Exception as exc:
        return f"Generation failed: {exc}\n\nPrompt was:\n{prompt}"


def _handle_save_results(summary: str, output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"ad_report_{timestamp}.md"
    try:
        report_path.write_text(summary, encoding="utf-8")
        return f"Report saved: {report_path.resolve()}"
    except Exception as exc:
        return f"Error saving report: {exc}"


def _execute_tool(
    name: str,
    inputs: dict,
    output_dir: Path,
    product_image_paths: list[str],
) -> list[dict] | str:
    if name == "load_image":
        return _handle_load_image(inputs["file_path"], inputs.get("label", ""))

    if name == "generate_ad_image":
        # Use the first product image as default when not explicitly specified
        product_path = inputs.get("product_image_path", "")
        if not product_path and product_image_paths:
            product_path = product_image_paths[0]
        return _handle_generate_ad_image(
            prompt=inputs["prompt"],
            format=inputs.get("format", "landscape"),
            variation_name=inputs.get("variation_name", "variation"),
            output_dir=output_dir,
            product_image_path=product_path,
            negative_prompt=inputs.get(
                "negative_prompt",
                "text, watermark, logo, blurry, low quality, distorted, ugly, out of frame",
            ),
        )

    if name == "save_results":
        return _handle_save_results(inputs["summary"], output_dir)

    return f"Unknown tool: {name}"


# ─── Agent Runner ──────────────────────────────────────────────────────────────

def run_agent(
    reference_ads: list[str],
    product_images: list[str],
    product_desc: str,
    count: int,
    format: str,
    output_dir: Path,
    verbose: bool,
) -> None:
    parts: list[str] = []

    if reference_ads:
        parts.append("**Reference Meta ad images (call `load_image` for each):**")
        parts.extend(f"- {p}" for p in reference_ads)

    if product_images:
        parts.append("\n**Product images (call `load_image` for each):**")
        parts.extend(f"- {p}" for p in product_images)

    if product_desc:
        parts.append(f"\n**Product / brand description:** {product_desc}")

    parts.append(
        f"\n**Task:** Generate {count} distinct Meta ad variation(s) in **{format}** format "
        f"({META_AD_SIZES[format][0]}×{META_AD_SIZES[format][1]} px)."
    )
    parts.append(
        "\n**Workflow reminder:**\n"
        "1. Call `load_image` for every file listed above.\n"
        "2. Deeply analyze the reference ad style (colors, composition, mood, lighting).\n"
        "3. Note the product's visual characteristics.\n"
        f"4. Plan {count} compositionally distinct variations that all match the reference style.\n"
        "5. Call `generate_ad_image` for each variation (include `product_image_path` when a product image is available).\n"
        "6. Call `save_results` with a complete markdown report."
    )

    messages: list[dict] = [{"role": "user", "content": "\n".join(parts)}]

    print(f"\nStarting analysis and generation…\n" + "─" * 60)

    MAX_ITERATIONS = 50
    for iteration in range(MAX_ITERATIONS):
        if verbose:
            print(f"\n[iteration {iteration + 1}]", flush=True)

        try:
            with client.messages.stream(
                model="claude-opus-4-7",
                max_tokens=16000,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                system=[{
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }],
                tools=TOOLS,
                messages=messages,
            ) as stream:
                _stream_to_terminal(stream, verbose)
                response = stream.get_final_message()

        except anthropic.APIError as exc:
            print(f"\nAPI error: {exc}", file=sys.stderr)
            raise

        stop_reason = response.stop_reason

        if stop_reason == "pause_turn":
            print("\nContinuing…", flush=True)
            messages.append({"role": "assistant", "content": response.content})
            continue

        if stop_reason == "end_turn":
            print("\n\nDone!", flush=True)
            break

        if stop_reason == "tool_use":
            tool_results: list[dict] = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                _print_tool_call(block.name, block.input)
                result = _execute_tool(block.name, block.input, output_dir, product_images)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

                if block.name in ("generate_ad_image", "save_results") and isinstance(result, str):
                    print(f"  {result}", flush=True)

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
            continue

        print(f"\nUnexpected stop reason: {stop_reason}", file=sys.stderr)
        break
    else:
        print(f"\nReached iteration limit ({MAX_ITERATIONS})", file=sys.stderr)


def _stream_to_terminal(stream, verbose: bool) -> None:
    in_thinking = False
    for event in stream:
        if event.type == "content_block_start":
            btype = event.content_block.type
            if btype == "thinking":
                in_thinking = True
                if verbose:
                    print("\n[thinking] ", end="", flush=True)
            elif btype == "text" and in_thinking:
                in_thinking = False
                if verbose:
                    print()
        elif event.type == "content_block_delta":
            if event.delta.type == "text_delta":
                print(event.delta.text, end="", flush=True)
            elif event.delta.type == "thinking_delta" and verbose:
                print(".", end="", flush=True)


def _print_tool_call(name: str, inputs: dict) -> None:
    icons = {
        "load_image":        "🖼  ",
        "generate_ad_image": "🎨 ",
        "save_results":      "💾 ",
    }
    icon = icons.get(name, "🔧 ")
    detail = ""
    if name == "load_image":
        detail = f" ({inputs.get('file_path', '')})"
    elif name == "generate_ad_image":
        detail = f" [{inputs.get('variation_name', '')}] — {inputs.get('format', '')}"
    print(f"\n{icon}Tool: {name}{detail}", flush=True)


# ─── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Meta ad images in the visual style of ads you love.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --reference-ads ad1.jpg ad2.jpg \\\n"
            "           --product-images product.png \\\n"
            "           --product-desc 'Premium wireless headphones'\n\n"
            "  %(prog)s --reference-ads inspo.jpg \\\n"
            "           --product-desc 'Organic skincare serum by GlowLab' \\\n"
            "           --count 5 --format square\n\n"
            "Setup:\n"
            "  pip install anthropic fal-client\n"
            "  export ANTHROPIC_API_KEY='your-key'\n"
            "  export FAL_KEY='your-fal-key'  # free at fal.ai"
        ),
    )
    parser.add_argument(
        "--reference-ads", nargs="+", metavar="PATH", default=[],
        help="Reference Meta ad images whose style you want to replicate (PNG/JPG/WebP)",
    )
    parser.add_argument(
        "--product-images", nargs="+", metavar="PATH", default=[],
        help="Your product images — used as visual base for generation (optional)",
    )
    parser.add_argument(
        "--product-desc", metavar="TEXT", default="",
        help="Description of your product and brand (e.g. 'Premium wireless headphones for music lovers')",
    )
    parser.add_argument(
        "--count", type=int, default=3, metavar="N",
        help="Number of ad image variations to generate (default: 3)",
    )
    parser.add_argument(
        "--format", choices=["landscape", "square", "story"], default="landscape",
        help=(
            "Meta ad format: "
            "landscape (1200×628, Facebook news feed), "
            "square (1080×1080, Instagram/Facebook feed), "
            "story (1080×1920, Stories & Reels) — default: landscape"
        ),
    )
    parser.add_argument(
        "--output-dir", metavar="PATH", default="generated_ads",
        help="Directory for generated images and report (default: generated_ads/)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show Claude's thinking process",
    )

    args = parser.parse_args()

    if not args.reference_ads and not args.product_desc:
        parser.print_help()
        print("\nError: provide at least --reference-ads or --product-desc.", file=sys.stderr)
        sys.exit(1)

    for p in args.reference_ads + (args.product_images or []):
        if not Path(p).exists():
            print(f"Error: image not found: {p}", file=sys.stderr)
            sys.exit(1)

    # Check fal.ai availability
    has_fal = False
    try:
        import fal_client  # type: ignore[import]  # noqa: F401
        has_fal = bool(os.environ.get("FAL_KEY"))
    except ImportError:
        pass

    w, h = META_AD_SIZES[args.format]

    print("Meta Ad Image Agent")
    print("=" * 60)
    if args.reference_ads:
        print(f"Reference ads  : {', '.join(args.reference_ads)}")
    if args.product_images:
        print(f"Product images : {', '.join(args.product_images)}")
    if args.product_desc:
        print(f"Product        : {args.product_desc}")
    print(f"Variations     : {args.count}")
    print(f"Format         : {args.format}  ({w}×{h} px)")
    print(f"Output dir     : {args.output_dir}/")
    print(f"Image gen      : {'fal.ai Flux (enabled)' if has_fal else 'DISABLED — set FAL_KEY to generate images'}")
    print(f"Model          : claude-opus-4-7 (adaptive thinking, effort=high)")
    print("=" * 60)

    if not has_fal:
        print(
            "\nNote: Image generation is disabled.\n"
            "  The agent will still analyze your reference ads and generate detailed\n"
            "  image prompts you can copy into any AI image generator.\n"
            "\n  To enable generation:\n"
            "    pip install fal-client\n"
            "    export FAL_KEY='your-key'   # free at fal.ai\n"
        )

    run_agent(
        reference_ads=args.reference_ads,
        product_images=args.product_images or [],
        product_desc=args.product_desc,
        count=args.count,
        format=args.format,
        output_dir=Path(args.output_dir),
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
