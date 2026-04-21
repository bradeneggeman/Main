#!/usr/bin/env python3
"""
Competitor Design Analysis Agent

Analyzes competitor product designs and generates conversion-optimized
design recommendations for your brand using Claude's vision and web capabilities.

Usage:
    python competitor_design_agent.py --urls https://competitor.com [OPTIONS]

Options:
    --urls URL [URL ...]           Competitor website URLs to analyze
    --screenshots PATH [PATH ...]  Local screenshot files (PNG, JPG, WebP)
    --brand TEXT                   Brief description of your brand/product
    --output PATH                  Report output path (default: design_report_TIMESTAMP.md)
    --verbose                      Show thinking progress

Examples:
    python competitor_design_agent.py --urls https://stripe.com https://braintree.com
    python competitor_design_agent.py --screenshots comp1.png comp2.png --brand "SaaS analytics tool"
    python competitor_design_agent.py --urls https://competitor.com --screenshots local.png \\
        --brand "B2B project management SaaS" --output my_report.md
"""

import anthropic
import argparse
import base64
import sys
from datetime import datetime
from pathlib import Path

client = anthropic.Anthropic()

# ─── System Prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an elite UX/UI designer and conversion rate optimization (CRO) specialist with deep expertise in:

**Design Analysis Skills:**
- Visual hierarchy, layout composition, and grid systems
- Color psychology, brand perception, and palette construction
- Typography systems, readability, and font pairing
- Spacing, whitespace, and visual rhythm
- Responsive/mobile-first design patterns
- Component and interaction design

**CRO Expertise:**
- Above-the-fold optimization and first-impression engineering
- CTA design: placement, copy, color contrast, size, and psychological triggers
- Trust signals: social proof, security badges, testimonials, case studies, guarantees
- Value proposition clarity, messaging hierarchy, and benefit-led copywriting
- Form design optimization and friction reduction
- Pricing page psychology: anchoring, decoy pricing, plan comparison
- Micro-interactions, scroll behavior, and engagement patterns
- Mobile UX: thumb zones, touch targets, swipe patterns

**Competitor Analysis Framework:**
For each competitor, systematically examine:
1. **Visual Identity** — Primary/secondary/accent colors (provide hex values), font stack, icon style, imagery
2. **Layout Architecture** — Grid, section flow, above-fold content, content hierarchy
3. **Conversion Elements** — CTA button design (color, size, copy, placement), form design
4. **Trust Architecture** — Testimonials, logos, review counts, security badges, guarantees
5. **Value Communication** — Headline clarity, features vs. benefits balance, pricing transparency
6. **Navigation UX** — Menu structure, sticky nav, mobile patterns, search
7. **Engagement Hooks** — Animations, parallax, sticky CTAs, exit-intent, chat widgets
8. **Performance Signals** — Image optimization, skeleton screens, lazy loading cues
9. **Mobile Experience** — Breakpoint behavior, touch target sizes, tap-to-call, app store links

**Recommendation Standards:**
All recommendations must be:
- **Specific**: Exact hex values, font names, pixel/rem sizes, copy suggestions
- **Prioritized**: Labeled Critical / High / Medium / Low by conversion impact
- **Evidence-backed**: Reference psychological principles, heuristics, or known CRO findings
- **Testable**: Include A/B test hypothesis and measurable success metric
- **Differentiated**: Help the brand stand out, not just copy competitors

**Report Structure (always follow this):**
1. Executive Summary (key findings in 3–5 bullets)
2. Competitor Analysis (one sub-section per competitor with all 9 framework points)
3. Cross-Competitor Patterns & Insights (what everyone does, gaps in the market)
4. Prioritized Design Recommendations (grouped by impact level)
5. Design System Specifications (colors, type scale, spacing, component specs)
6. A/B Testing Roadmap (top 5 tests with hypothesis + metric)
7. Implementation Priority Matrix (effort vs. impact grid)
"""

# ─── Tool Definitions ──────────────────────────────────────────────────────────

TOOLS: list[dict] = [
    # Server-side: fetch live competitor pages (HTML, CSS, metadata)
    {
        "type": "web_fetch_20260209",
        "name": "web_fetch",
    },
    # Server-side: search for additional competitor context (mobile views, pricing, etc.)
    {
        "type": "web_search_20260209",
        "name": "web_search",
    },
    # Custom: load a local screenshot for Claude's vision analysis
    {
        "name": "load_screenshot",
        "description": (
            "Load a local screenshot image file so Claude can visually analyze its design. "
            "Returns the image for direct visual inspection of layout, colors, typography, and UX patterns."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the screenshot file (PNG, JPG, JPEG, WebP, or GIF)",
                },
                "label": {
                    "type": "string",
                    "description": "Descriptive label for this screenshot, e.g. 'Competitor A – Pricing Page'",
                },
            },
            "required": ["file_path"],
        },
    },
    # Custom: save the completed report to disk
    {
        "name": "save_report",
        "description": (
            "Save the complete design analysis and recommendations report as a markdown file. "
            "Call this once the full analysis is complete and the report is ready."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Full markdown content of the design analysis report",
                },
                "filename": {
                    "type": "string",
                    "description": "Output filename (optional — overrides the --output flag if provided)",
                },
            },
            "required": ["content"],
        },
    },
]

# ─── Tool Handlers ─────────────────────────────────────────────────────────────

_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _handle_load_screenshot(file_path: str, label: str = "") -> list[dict]:
    """Read an image file and return multipart content (text + image) for Claude."""
    path = Path(file_path)
    if not path.exists():
        return [{"type": "text", "text": f"Error: file not found — {file_path}"}]

    media_type = _MEDIA_TYPES.get(path.suffix.lower())
    if not media_type:
        return [{
            "type": "text",
            "text": f"Error: unsupported format '{path.suffix}'. Use PNG, JPG, WebP, or GIF.",
        }]

    try:
        image_data = base64.standard_b64encode(path.read_bytes()).decode("utf-8")
        size_kb = path.stat().st_size / 1024
        display_label = label or path.name
        return [
            {
                "type": "text",
                "text": f"Screenshot ready for analysis: {display_label} ({size_kb:.1f} KB)",
            },
            {
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": image_data},
            },
        ]
    except Exception as exc:
        return [{"type": "text", "text": f"Error loading screenshot: {exc}"}]


def _handle_save_report(content: str, filename: str, cli_output_path: str) -> str:
    """Write the report to disk and return a status message."""
    if filename:
        out = Path(filename)
    elif cli_output_path:
        out = Path(cli_output_path)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = Path(f"design_report_{stamp}.md")

    try:
        out.write_text(content, encoding="utf-8")
        return f"Report saved: {out.resolve()} ({len(content):,} characters)"
    except Exception as exc:
        return f"Error saving report: {exc}"


def _execute_tool(name: str, inputs: dict, cli_output_path: str) -> list[dict] | str:
    """Dispatch a custom tool call and return the result."""
    if name == "load_screenshot":
        return _handle_load_screenshot(inputs["file_path"], inputs.get("label", ""))
    if name == "save_report":
        return _handle_save_report(inputs["content"], inputs.get("filename", ""), cli_output_path)
    return f"Unknown tool: {name}"


# ─── Agent Runner ──────────────────────────────────────────────────────────────

def run_agent(
    urls: list[str],
    screenshots: list[str],
    brand_info: str,
    output_path: str,
    verbose: bool,
) -> None:
    """Main agentic loop: stream responses, handle tools, loop until done."""

    # Build the initial user message
    parts: list[str] = []
    if urls:
        parts.append("**Competitor URLs:**")
        parts.extend(f"- {u}" for u in urls)
    if screenshots:
        parts.append("\n**Local screenshots:**")
        parts.extend(f"- {p}" for p in screenshots)
    if brand_info:
        parts.append(f"\n**My brand context:** {brand_info}")

    user_message = (
        "Please perform a thorough competitor design analysis and generate "
        "conversion-optimized design recommendations.\n\n"
        + "\n".join(parts)
        + "\n\n"
        "**Workflow:**\n"
        "1. For each URL, use `web_fetch` to retrieve and analyze the page "
        "(and `web_search` for supplementary context like mobile screenshots or pricing details).\n"
        "2. For each screenshot path, call `load_screenshot` so you can visually inspect it.\n"
        "3. After analyzing all inputs, produce a comprehensive report following the full "
        "Report Structure from your instructions.\n"
        "4. Call `save_report` with the complete markdown report when finished."
    )

    messages: list[dict] = [{"role": "user", "content": user_message}]

    print("\n🔍 Starting competitor design analysis…\n" + "─" * 60)

    MAX_ITERATIONS = 30
    for iteration in range(MAX_ITERATIONS):
        if verbose:
            print(f"\n[iteration {iteration + 1}]", flush=True)

        try:
            with client.messages.stream(
                model="claude-opus-4-7",
                max_tokens=64000,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                tools=TOOLS,
                messages=messages,
            ) as stream:
                _stream_to_terminal(stream, verbose)
                response = stream.get_final_message()

        except anthropic.APIError as exc:
            print(f"\n❌ API error: {exc}", file=sys.stderr)
            raise

        stop_reason = response.stop_reason

        # Server-side tool loop hit its iteration cap — re-send to continue
        if stop_reason == "pause_turn":
            print("\n⏸  Continuing…", flush=True)
            messages.append({"role": "assistant", "content": response.content})
            continue

        # Agent finished its response naturally
        if stop_reason == "end_turn":
            print("\n\n✅ Analysis complete!", flush=True)
            break

        # Claude wants to call one or more custom tools
        if stop_reason == "tool_use":
            tool_results: list[dict] = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                _print_tool_call(block.name, block.input)
                result = _execute_tool(block.name, block.input, output_path)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

                if block.name == "save_report" and isinstance(result, str):
                    print(f"  📄 {result}", flush=True)

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
            continue

        print(f"\n⚠️  Unexpected stop reason: {stop_reason}", file=sys.stderr)
        break

    else:
        print(f"\n⚠️  Reached iteration limit ({MAX_ITERATIONS})", file=sys.stderr)


def _stream_to_terminal(stream, verbose: bool) -> None:
    """Print streaming events to the terminal."""
    in_thinking = False

    for event in stream:
        if event.type == "content_block_start":
            btype = event.content_block.type
            if btype == "thinking":
                in_thinking = True
                if verbose:
                    print("\n💭 [thinking] ", end="", flush=True)
            elif btype == "server_tool_use":
                name = getattr(event.content_block, "name", "")
                label = {"web_fetch": "🌐 Fetching page…", "web_search": "🔎 Searching…"}.get(name, f"⚙️  {name}…")
                print(f"\n{label}", flush=True)
            elif btype == "text" and in_thinking:
                in_thinking = False
                if verbose:
                    print()  # newline after thinking dots

        elif event.type == "content_block_delta":
            if event.delta.type == "text_delta":
                print(event.delta.text, end="", flush=True)
            elif event.delta.type == "thinking_delta" and verbose:
                print(".", end="", flush=True)


def _print_tool_call(name: str, inputs: dict) -> None:
    icons = {"load_screenshot": "🖼 ", "save_report": "💾 "}
    icon = icons.get(name, "🔧 ")
    detail = ""
    if name == "load_screenshot":
        detail = f" ({inputs.get('file_path', '')})"
    elif name == "save_report":
        detail = f" ({len(inputs.get('content', '')):,} chars)"
    print(f"\n{icon}Tool: {name}{detail}", flush=True)


# ─── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze competitor designs and generate CRO-optimized recommendations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --urls https://stripe.com https://braintree.com\n"
            "  %(prog)s --screenshots comp1.png comp2.png --brand 'SaaS analytics tool'\n"
            "  %(prog)s --urls https://competitor.com --brand 'B2B SaaS' --output report.md"
        ),
    )
    parser.add_argument("--urls", nargs="+", metavar="URL", default=[],
                        help="Competitor website URLs to analyze")
    parser.add_argument("--screenshots", nargs="+", metavar="PATH", default=[],
                        help="Local screenshot files to analyze (PNG, JPG, WebP)")
    parser.add_argument("--brand", metavar="TEXT", default="",
                        help="Brief description of your brand and product")
    parser.add_argument("--output", metavar="PATH", default="",
                        help="Report output path (default: design_report_TIMESTAMP.md)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show thinking process and extra debug output")

    args = parser.parse_args()

    if not args.urls and not args.screenshots:
        parser.print_help()
        print("\n❌ Provide at least one --urls or --screenshots argument.", file=sys.stderr)
        sys.exit(1)

    for p in args.screenshots:
        if not Path(p).exists():
            print(f"❌ Screenshot not found: {p}", file=sys.stderr)
            sys.exit(1)

    print("🎯 Competitor Design Analysis Agent")
    print("=" * 60)
    if args.urls:
        print(f"URLs        : {', '.join(args.urls)}")
    if args.screenshots:
        print(f"Screenshots : {', '.join(args.screenshots)}")
    if args.brand:
        print(f"Brand       : {args.brand}")
    if args.output:
        print(f"Output      : {args.output}")
    print("Model       : claude-opus-4-7  (adaptive thinking, effort=high)")
    print("=" * 60)

    run_agent(
        urls=args.urls,
        screenshots=args.screenshots,
        brand_info=args.brand,
        output_path=args.output,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
