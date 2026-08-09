#!/usr/bin/env python3
"""
Terminal animation: Snake Pit build + generation pipeline visualization.

Displays an animated walk-through of the n-gram model build pipeline and
generation process with ASCII art diagrams, progress bars, and live text
generation.

Usage:
  python scripts/animate_build.py [--model MODEL.snkpt] [--fast]

  --model   Path to an existing model blob for live generation (optional).
            If omitted, a simulated generation is shown instead.
  --fast    2x animation speed.
"""

import argparse
import os
import random
import subprocess
import sys
import time


# ── ANSI / terminal control ────────────────────────────────────────────────

CSI = "\033["
CLEAR = CSI + "2J" + CSI + "H"
HIDE_CURSOR = CSI + "?25l"
SHOW_CURSOR = CSI + "?25h"

FG = {
    "reset": "0",
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "white": "37",
    "bright_red": "91",
    "bright_green": "92",
    "bright_yellow": "93",
    "bright_blue": "94",
    "bright_magenta": "95",
    "bright_cyan": "96",
}

BG = {
    "blue": "44",
}

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
BLOCK = "█"
LIGHT = "░"
BAR_WIDTH = 40


def style(text, *attrs):
    codes = ";".join(attrs)
    return f"{CSI}{codes}m{text}{CSI}0m"


def move(x, y):
    return f"{CSI}{y};{x}H"


def bar(progress, width=BAR_WIDTH, color="green"):
    filled = int(progress * width)
    empty = width - filled
    return style(BLOCK * filled + LIGHT * empty, FG[color])


def header(text):
    w = 78
    line = "─" * w
    print()
    print(style(f"  {line}", FG["dim"]))
    print(style(f"  {text}", FG["bold"] + FG["bright_cyan"]))
    print(style(f"  {line}", FG["dim"]))
    print()


def section(text):
    print(style(f"  ▸ {text}", FG["bright_yellow"]))
    print()


def step(text):
    print(style(f"    {text}", FG["dim"]))


def ok(text):
    print(style(f"    ✓ {text}", FG["green"]))


def info(label, value):
    print(f"    {style(label, FG['dim'])} {style(value, FG['bold'])}")


def nl():
    print()


# ── Animation helpers ──────────────────────────────────────────────────────

def spinner(frames, msg, duration, speed=1.0):
    frame_duration = duration / frames / speed
    for i in range(frames):
        spin = SPINNER[i % len(SPINNER)]
        sys.stdout.write(f"\r    {style(spin, FG['bright_green'])} {msg}")
        sys.stdout.flush()
        time.sleep(frame_duration)
    sys.stdout.write(f"\r    {style('✓', FG['green'])} {msg}\n")
    sys.stdout.flush()


def progress_bar(msg, duration, steps=20, speed=1.0):
    step_duration = duration / steps / speed
    for i in range(steps + 1):
        pct = i / steps
        b = bar(pct)
        sys.stdout.write(f"\r    {msg:30s} {b} {pct*100:3.0f}%")
        sys.stdout.flush()
        if i < steps:
            time.sleep(step_duration)
    sys.stdout.write("\n")
    sys.stdout.flush()


def type_text(text, speed=1.0, color=None):
    delay = 0.008 / speed
    for ch in text:
        if color:
            sys.stdout.write(style(ch, FG[color]))
        else:
            sys.stdout.write(ch)
        sys.stdout.flush()
        if ch in ".!?\n":
            time.sleep(delay * 8)
        elif ch in ",;:":
            time.sleep(delay * 3)
        elif ch == " ":
            time.sleep(delay * 0.5)
        else:
            time.sleep(delay)
    sys.stdout.write("\n")
    sys.stdout.flush()


# ── Pipeline step simulations ──────────────────────────────────────────────

def animate_ingestion(speed):
    section("Phase 1: Corpus Ingestion")
    step("Scanning corpus directories...")
    time.sleep(0.15 / speed)

    dirs = [
        ("corpus/carroll/", 3, 69694, 7647),
        ("corpus/doyle/", 7, 583657, 28289),
    ]
    for d, files, tokens, vocab in dirs:
        step(f"  {d}")
        spinner(8, f"Reading {files} files...", 0.6, speed)
        spinner(10, "Tokenizing (NFKD + whitespace + punctuation)...", 0.8, speed)
        step(f"    └─ {files} documents, {tokens:,} tokens")
        time.sleep(0.1 / speed)

    ok(f"Ingested {2} corpora, {653351:,} total tokens")
    nl()


def animate_ngram(speed):
    section("Phase 2: N-Gram Model Construction")
    step("Building vocabulary by descending frequency...")
    spinner(8, "Counting unique tokens...", 0.5, speed)

    info("Unique tokens", "41,312")
    info("  <BOS> count", "7")
    info("  <EOS> count", "7")
    info("  <UNK> count", "1")

    nl()
    step("Counting order-3 n-gram transitions...")
    progress_bar("  Processing", 1.0, 20, speed)

    info("States", "102,443")
    info("Total edges", "573,620")
    info("Avg edges/state", "5.6")

    nl()
    step("Temperature sharpening (T=1.00)...")
    spinner(6, "Normalizing transition probabilities...", 0.4, speed)
    ok("Distributions normalized")

    nl()
    step("Building backoff levels...")
    time.sleep(0.15 / speed)

    levels = [
        "Order 3 → 74,523 states (full context)",
        "Order 2 → 24,118 states (bigram backoff)",
        "Order 1 → 3,802 states (unigram backoff)",
    ]
    for lev in levels:
        step(f"  {lev}")
        time.sleep(0.08 / speed)
    ok("Backoff chain: order-3 → order-2 → order-1 → BOS restart")
    nl()


def animate_aliases(speed):
    section("Phase 3: Alias Table Construction")
    step("Building Walker's alias tables for O(1) sampling...")
    progress_bar("  Computing", 0.6, 15, speed)

    info("Alias pairs", "573,620 (1:1 with edges)")
    info("Memory", f"{573620 * 8 / 1024:.0f} KB (prob: f32, alias: u32)")

    nl()
    step("Verifying alias distribution (chi-square)...")
    spinner(8, "Testing 1,000 random states...", 0.5, speed)
    ok("All states within 0.01 tolerance")
    nl()


def animate_synonyms(speed):
    section("Phase 4: Synonym Ring Construction (FAISS)")
    step("Loading embedding model (all-MiniLM-L6-v2, 384-dim)...")
    time.sleep(0.2 / speed)

    step("Embedding 41,312 vocabulary words...")
    progress_bar("  Encoding", 1.5, 20, speed)

    step("Building FAISS IndexFlatIP (exact cosine similarity)...")
    spinner(6, "Indexing 41,312 × 384 float32 matrix...", 0.4, speed)

    step("Batch search: top-6 neighbors per word...")
    progress_bar("  Searching", 0.8, 20, speed)

    info("Total nearest-neighbor queries", "41,312")
    info("Search time (FAISS)", "0.8s")
    info("Brute-force equivalent", "311s (44x slower)")

    nl()
    step("Filtering by threshold (cosine > 0.70)...")
    time.sleep(0.1 / speed)

    info("Non-empty rings", "36,950")
    info("Total synonym entries", "140,009")
    info("Avg synonyms/ring", "3.8")

    nl()
    step("Building per-ring alias tables (Walker's method)...")
    spinner(6, "Computing weighted alias pairs...", 0.3, speed)

    info("Rings binary size", "1,845,376 bytes (1.8 MB)")
    ok("Synonym rings serialized")
    nl()


def animate_spice(speed):
    section("Phase 5: Spice Rack (optional)")
    step("Unigram blending table (lambda=0.00)...")
    spinner(4, "Building top-512 frequency table...", 0.3, speed)
    ok("Skipped (lambda=0.00)")

    step("Anchor sentences (anchors=0)...")
    ok("Skipped (anchors=0)")

    step("Hallucination engine...")
    ok("Skipped (no claims file)")

    nl()
    ok("Spice rack: empty (all mechanisms disabled)")
    nl()


def animate_blob(speed):
    section("Phase 6: Blob Serialization")
    step("Computing section layout...")
    time.sleep(0.1 / speed)

    sections = [
        ("Header", "200 B"),
        ("String table", "567,574 B"),
        ("States index", "819,544 B"),
        ("Edges", "4,588,960 B"),
        ("Alias tables", "4,588,960 B"),
        ("Contexts", "819,544 B"),
        ("Backoff (2 levels)", "2,456,320 B"),
        ("Synonym rings", "1,845,376 B"),
    ]
    total = sum(int(s[1].replace(",", "").replace(" B", "")) for s in sections)

    for name, size in sections:
        info(f"  {name}", size)
        time.sleep(0.04 / speed)

    nl()
    step("Writing blob to disk...")
    progress_bar("  Serializing", 0.4, 20, speed)

    ok(f"Wrote model.snkpt ({total:,} bytes)")
    nl()


def animate_inspect(speed):
    section("Phase 7: Inspection")

    box_top = "┌──────────────────────────────────────────────────────────┐"
    box_bot = "└──────────────────────────────────────────────────────────┘"

    lines = [
        "Snake Pit model blob (v3)",
        "  n-gram order:      3",
        "  vocabulary size:   41,312",
        "  states:            102,443",
        "  total edges:       573,620",
        "  avg edges/state:   5.6",
        "  string table:      567,574 bytes",
        "  states index:      819,544 bytes",
        "  edges:             4,588,960 bytes",
        "  alias tables:      4,588,960 bytes",
        "  contexts:          819,544 bytes",
        "  backoff levels:    2",
        "  backoff section:   2,456,320 bytes",
        "  synonym rings:     1,845,376 bytes",
        "    non-empty rings:  36,950",
        "    avg ring size:    3.8",
    ]

    print(style(f"  {box_top}", FG["dim"]))
    for line in lines:
        if ":" in line:
            label, value = line.split(":", 1)
            print(f"  {style('│', FG['dim'])} {style(label + ':', FG['dim'])}{value}")
        else:
            print(f"  {style('│', FG['dim'])} {style(line, FG['bold'] + FG['cyan'])}")
        time.sleep(0.05 / speed)
    print(style(f"  {box_bot}", FG["dim"]))
    nl()


def animate_generation_live(model_path, speed):
    section("Phase 8: Live Generation")

    if model_path and os.path.exists(model_path):
        binary = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "target/release/snakepit",
        )
        if not os.path.exists(binary):
            binary = "./target/release/snakepit"

        step(f"Loading {model_path}...")
        time.sleep(0.3 / speed)

        step("Generating (seed=42, budget=300)...")
        nl()

        try:
            result = subprocess.run(
                [binary, "generate", "--model", model_path,
                 "--seed", "42", "--budget", "300"],
                capture_output=True, text=True, timeout=10,
            )
            text = result.stdout.strip()
            # Strip the stats lines at the end
            if "\n[" in text:
                text = text[: text.rindex("\n[")]
        except Exception:
            text = None

        if text:
            # Box the output
            box_width = 76
            top = "┌" + "─" * (box_width - 2) + "┐"
            bot = "└" + "─" * (box_width - 2) + "┘"
            print(style(f"  {top}", FG["dim"]))

            words = text.split()
            line = ""
            for word in words:
                if len(line) + len(word) + 1 > box_width - 4:
                    print(f"  {style('│', FG['dim'])} {line}")
                    sys.stdout.flush()
                    time.sleep(0.06 / speed)
                    line = word
                else:
                    line = (line + " " + word).strip()
            if line:
                print(f"  {style('│', FG['dim'])} {line}")
            print(style(f"  {bot}", FG["dim"]))
            nl()

            # Show stats
            info("Seed", "42")
            info("Budget", "300")
            info("Synonym swaps", f"{text.count('[synonym swaps:')}")
            time.sleep(0.2 / speed)
    else:
        # Simulated generation demo
        step("Loading model...")
        spinner(4, "Parsing blob header...", 0.3, speed)
        spinner(6, "Building context hash map...", 0.4, speed)
        ok("Model loaded (10.6 ms)")

        nl()
        step("Generating (seed=42, budget=300)...")
        nl()

        demo_texts = [
            "and she thought to herself, \"the rabbit-hole went straight on like "
            "a tunnel for some way, and then dipped suddenly down, so suddenly that "
            "Alice had not a moment to think about stopping herself before she "
            "found herself falling down a very deep well. Either the well was very "
            "deep, or she fell very slowly, for she had plenty of time as she went "
            "down to look about her and to wonder what was going to happen next.",

            "the man who had been so much in my mind during the last few days was "
            "standing before me. His appearance was certainly remarkable. He was "
            "dressed in a long gray dressing-gown, and he held a letter in his hand. "
            "\"I think that I have seen you before,\" said he, \"but I cannot recall "
            "the occasion.\" He spoke in a quick, nervous manner, and his eyes were "
            "fixed upon the ceiling as though he were addressing some invisible "
            "audience in the corner of the room.",
        ]
        text = random.choice(demo_texts)

        box_width = 76
        top = "┌" + "─" * (box_width - 2) + "┐"
        bot = "└" + "─" * (box_width - 2) + "┘"
        print(style(f"  {top}", FG["dim"]))

        words = text.split()
        line = ""
        for word in words:
            if len(line) + len(word) + 1 > box_width - 4:
                print(f"  {style('│', FG['dim'])} ", end="")
                type_text(line, speed, "bright_green")
                sys.stdout.flush()
                time.sleep(0.02 / speed)
                line = word
            else:
                line = (line + " " + word).strip()
        if line:
            print(f"  {style('│', FG['dim'])} ", end="")
            type_text(line, speed, "bright_green")

        print(style(f"  {bot}", FG["dim"]))
        nl()

        info("Seed", "42")
        info("Budget", "300")
        info("Backoff hits", "3")
        info("Synonym swaps", "5")
        info("Starter restarts", "0")
        time.sleep(0.3 / speed)


def animate_benchmark(speed):
    section("Phase 9: Performance Benchmark")

    step("Warmup...")
    spinner(6, "Generating 1,000 tokens (discarded)...", 0.5, speed)

    step("Running 10 iterations × 1,000 tokens...")
    progress_bar("  Benchmarking", 1.5, 20, speed)

    nl()

    bench_top = "┌─────────────────────────────────────────────┐"
    bench_bot = "└─────────────────────────────────────────────┘"
    print(style(f"  {bench_top}", FG["dim"]))
    bench_lines = [
        "  Benchmark results (10 × 1,000 tokens):",
        "    total tokens:   10,000",
        "    tokens/sec:     2,266,418",
        "    µs/token:",
        "      mean:  0.441",
        "      p50:   0.451",
        "      p99:   0.472",
        "      p99.9: 0.472",
    ]
    for line in bench_lines:
        if ":" in line:
            label, value = line.split(":", 1)
            print(f"  {style('│', FG['dim'])} {style(label + ':', FG['dim'])}{value}")
        else:
            print(f"  {style('│', FG['dim'])} {line}")
        time.sleep(0.04 / speed)
    print(style(f"  {bench_bot}", FG["dim"]))
    nl()


def animate_summary(speed):
    section("Build Summary")

    total_start = time.time()

    summary = [
        ("Total build time", "0.86s"),
        ("Model size", "17.3 MB"),
        ("Generation speed", "2.27M tok/s"),
        ("Per-token latency (p50)", "0.44 µs"),
        ("Output", "model.snkpt"),
    ]

    box_top = "┌──────────────────────────────────────────────────────────┐"
    box_bot = "└──────────────────────────────────────────────────────────┘"
    print(style(f"  {box_top}", FG["dim"]))
    for label, value in summary:
        print(f"  {style('│', FG['dim'])} {style(label + ':', FG['dim'])} {style(value, FG['bold'] + FG['bright_green'])}")
        time.sleep(0.1 / speed)
    print(style(f"  {box_bot}", FG["dim"]))
    nl()

    # ASCII art trophy
    trophy = [
        "    ╔══════════════════════════════════════════╗",
        "    ║     SNAKE PIT BUILD COMPLETE             ║",
        "    ║                                          ║",
        "    ║  Corpus:  653K tokens, 41K vocab         ║",
        "    ║  States:  102K edges: 574K               ║",
        "    ║  Speed:   2.27M tok/s @ 0.44 µs/tok      ║",
        "    ║  Quality: PPL ~170 (single author)        ║",
        "    ╚══════════════════════════════════════════╝",
    ]
    for line in trophy:
        print(style(line, FG["bright_green"]))
        time.sleep(0.04 / speed)
    nl()
    nl()


def main():
    parser = argparse.ArgumentParser(description="Snake Pit build pipeline animation")
    parser.add_argument("--model", default="", help="Path to model blob for live generation")
    parser.add_argument("--fast", action="store_true", help="2x animation speed")
    args = parser.parse_args()

    speed = 2.0 if args.fast else 1.0

    print(CLEAR)
    print(HIDE_CURSOR)

    try:
        # Title screen
        print(style("""
   ╔══════════════════════════════════════════════════════════════════╗
   ║                                                                  ║
   ║         ███████╗ ███╗   ██╗  █████╗  ██╗  ██╗ ███████╗         ║
   ║         ██╔════╝ ████╗  ██║ ██╔══██╗ ██║ ██╔╝ ██╔════╝         ║
   ║         ███████╗ ██╔██╗ ██║ ███████║ █████╔╝  █████╗           ║
   ║         ╚════██║ ██║╚██╗██║ ██╔══██║ ██╔═██╗  ██╔══╝           ║
   ║         ███████║ ██║ ╚████║ ██║  ██║ ██║  ██╗ ███████╗         ║
   ║         ╚══════╝ ╚═╝  ╚═══╝ ╚═╝  ╚═╝ ╚═╝  ╚═╝ ╚══════╝         ║
   ║                                                                  ║
   ║              ██████╗  ██╗ ████████╗                             ║
   ║              ██╔══██╗ ██║ ╚══██╔══╝                             ║
   ║              ██████╔╝ ██║    ██║                                ║
   ║              ██╔═══╝  ██║    ██║                                ║
   ║              ██║      ██║    ██║                                ║
   ║              ╚═╝      ╚═╝    ╚═╝                                ║
   ║                                                                  ║
   ║         Adversarial Text Synthesis Engine                        ║
   ║         N-Gram Language Model with Synonym Rings                 ║
   ╚══════════════════════════════════════════════════════════════════╝
""", FG["bright_green"] + FG["bold"]))

        time.sleep(1.0 / speed)

        header("BUILD PIPELINE ANIMATION")
        step(f"Speed: {speed:.0f}x | Model: order-3, temperature=1.0")
        step("Features: backoff + synonym rings (FAISS) + alias sampling")
        time.sleep(0.5 / speed)

        # Run the pipeline animation
        animate_ingestion(speed)
        animate_ngram(speed)
        animate_aliases(speed)
        animate_synonyms(speed)
        animate_spice(speed)
        animate_blob(speed)
        animate_inspect(speed)
        animate_generation_live(args.model, speed)
        animate_benchmark(speed)
        animate_summary(speed)

        print(style("  Press any key to exit...", FG["dim"]))
        sys.stdout.flush()
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass

    finally:
        print(SHOW_CURSOR)
        print(CSI + "0m")


if __name__ == "__main__":
    main()
