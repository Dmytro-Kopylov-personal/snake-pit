#!/usr/bin/env python3
"""
Generate SVG diagrams for the Snake Pit evaluation report.

Pure Python — zero dependencies. Every chart is built from raw SVG elements.
Output goes to docs/diagrams/.

Usage:
  python scripts/generate_diagrams.py           # generate all SVGs
  python scripts/generate_diagrams.py --list    # list available diagrams
"""

import math
import os
import sys
from typing import Callable

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "diagrams")

# ── Evaluation data (public domain corpora only) ────────────────────────────

CORPORA = [
    # (label, tokens, vocab, ppl, ttr, is_baseline)
    ("Lewis Carroll\n(children's lit)", 70_000, 7_647, 106.3, 0.638, True),
    ("Arthur Conan Doyle\n(detective fiction)", 584_000, 28_289, 136.7, 0.608, True),
    ("H.G. Wells\n(science fiction)", 289_000, 20_728, 203.0, 0.630, True),
    ("G.K. Chesterton\n(philosophy/mystery)", 315_000, 21_207, 205.8, 0.634, True),
    ("Gutenberg 4-author\n(mixed literary)", 761_000, 41_358, 188.5, 0.635, False),
    ("WikiText-103\n(encyclopedic)", 4_293_000, 111_665, 381.2, 0.672, False),
]

SYNONYM_ABLATION = [
    # (corpus_label, base_ppl, syn_ppl, base_ttr, syn_ttr)
    ("Gutenberg 4-author", 188.5, 275.8, 0.635, 0.678),
    ("WikiText-103", 381.2, 533.2, 0.672, 0.705),
]

SWAP_TUNING = [
    # (swap_prob, ppl, ttr)
    (0.00, 188.5, 0.635),
    (0.15, 275.8, 0.678),
    (0.30, 331.7, 0.724),
]

HUMAN_PPL = 54.6

# ── Color palette ──────────────────────────────────────────────────────────

C = {
    "bg": "#0d1117",
    "card": "#161b22",
    "border": "#30363d",
    "text": "#c9d1d9",
    "dim": "#8b949e",
    "green": "#3fb950",
    "blue": "#58a6ff",
    "orange": "#d2991d",
    "red": "#f85149",
    "purple": "#bc8cff",
    "cyan": "#39d2c0",
    "pink": "#db61a2",
    "yellow": "#e3b341",
    "accent": "#58a6ff",
}

PALETTE = [C["green"], C["blue"], C["cyan"], C["purple"], C["orange"], C["pink"]]


# ── SVG primitives ─────────────────────────────────────────────────────────

class SVG:
    def __init__(self, width: int, height: int, viewbox: str = ""):
        self.width = width
        self.height = height
        self.vb = viewbox or f"0 0 {width} {height}"
        self.elements: list[str] = []
        self.defs: list[str] = []

    def add(self, el: str):
        self.elements.append(el)

    def rect(self, x: float, y: float, w: float, h: float, **attrs):
        a = fmt_attrs(attrs)
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {a}/>')

    def text(self, x: float, y: float, content: str, **attrs):
        a = fmt_attrs(attrs)
        self.add(f'<text x="{x}" y="{y}" {a}>{escape(content)}</text>')

    def line(self, x1: float, y1: float, x2: float, y2: float, **attrs):
        a = fmt_attrs(attrs)
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" {a}/>')

    def circle(self, cx: float, cy: float, r: float, **attrs):
        a = fmt_attrs(attrs)
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" {a}/>')

    def path(self, d: str, **attrs):
        a = fmt_attrs(attrs)
        self.add(f'<path d="{d}" {a}/>')

    def group(self, els: list[str], **attrs):
        a = fmt_attrs(attrs)
        inner = "\n".join(els)
        self.add(f"<g {a}>{inner}</g>")

    def render(self) -> str:
        defs_str = f"<defs>{''.join(self.defs)}</defs>" if self.defs else ""
        style = """
        <style>
          text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }
          .title { font-size: 18px; font-weight: 700; }
          .subtitle { font-size: 13px; }
          .label { font-size: 12px; }
          .tick { font-size: 11px; }
          .small { font-size: 10px; }
          .legend { font-size: 12px; }
          .mono { font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace; font-size: 11px; }
        </style>"""
        els = "\n  ".join(self.elements)
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{self.vb}" width="{self.width}" height="{self.height}">\n  {style}\n  {defs_str}\n  {els}\n</svg>'


def fmt_attrs(attrs: dict) -> str:
    parts = []
    for k, v in attrs.items():
        k = k.replace("_", "-")
        if v is None:
            continue
        parts.append(f'{k}="{v}"')
    return " ".join(parts)


def escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ── Chart helpers ──────────────────────────────────────────────────────────

def h_bar(svg: SVG, x: float, y: float, width: float, height: float, color: str, radius: float = 4):
    """Rounded horizontal bar."""
    w = max(width, radius * 2)
    svg.path(
        f"M{x+radius},{y} h{w-radius*2} a{radius},{radius} 0 0,1 {radius},{radius} "
        f"v{height-radius*2} a{radius},{radius} 0 0,1 -{radius},{radius} "
        f"h-{w-radius*2} a{radius},{radius} 0 0,1 -{radius},-{radius} "
        f"v-{height-radius*2} a{radius},{radius} 0 0,1 {radius},-{radius} z",
        fill=color,
    )


def h_bar_value(svg: SVG, x: float, y: float, max_w: float, value: float, max_val: float,
                color: str, label: str = "", height: float = 28):
    """Horizontal bar with right-aligned label."""
    w = (value / max_val) * max_w if max_val > 0 else 0
    h_bar(svg, x, y, w, height, color)
    if label:
        svg.text(x + w + 8, y + height / 2 + 5, label, fill=C["text"], class_="label",
                 dominant_baseline="middle")


def v_grid(svg: SVG, x: float, y: float, w: float, h: float, ticks: list[float],
           labels: list[str], y_min: float, y_max: float):
    """Vertical axis with grid lines."""
    rng = y_max - y_min
    for i, (t, lbl) in enumerate(zip(ticks, labels)):
        yy = y + h - ((t - y_min) / rng) * h
        svg.line(x, yy, x + w, yy, stroke=C["border"], stroke_width="1")
        svg.text(x - 8, yy + 4, lbl, fill=C["dim"], class_="tick", text_anchor="end")


def h_grid(svg: SVG, x: float, y: float, w: float, h: float, ticks_x: list[float],
           labels: list[str], total_w: float):
    """Horizontal axis labels."""
    for tx, lbl in zip(ticks_x, labels):
        xx = x + (tx / total_w) * w if total_w > 0 else x
        svg.text(xx, y + h + 18, lbl, fill=C["dim"], class_="tick", text_anchor="middle")


# ── Diagram generators ─────────────────────────────────────────────────────

def diagram_quality_hierarchy() -> SVG:
    """Horizontal bar chart: PPL by corpus, best to worst."""
    # Taller, wider layout with generous spacing
    W, H = 860, 640
    svg = SVG(W, H)

    svg.rect(0, 0, W, H, fill=C["bg"])
    svg.rect(16, 16, W - 32, H - 32, rx="8", fill=C["card"], stroke=C["border"], stroke_width="1")

    svg.text(52, 56, "Snake Pit Quality Hierarchy", fill=C["text"], class_="title")
    svg.text(52, 82, "GPT-2 Perplexity by Corpus (order 3, no spices)  ·  lower = more human-like",
             fill=C["dim"], class_="subtitle")

    sorted_corpora = sorted(CORPORA, key=lambda c: c[3])

    label_w = 210       # width reserved for corpus name labels
    bar_x = 52          # left edge of label column
    bar_start = bar_x + label_w  # left edge of bars
    bar_area_w = 540    # max bar width (for max PPL)
    bar_h = 32          # bar height
    gap = 30            # vertical gap between bars
    bar_top = 130       # top of first bar
    max_ppl = max(c[3] for c in sorted_corpora) * 1.15  # 15% headroom

    for i, (label, tokens, vocab, ppl, ttr, baseline) in enumerate(sorted_corpora):
        y = bar_top + i * (bar_h + gap)
        color = PALETTE[i % len(PALETTE)]

        # Corpus name — two lines, vertically centered on the bar
        lines = label.split("\n")
        name_y = y + bar_h / 2
        svg.text(bar_x, name_y - 3, lines[0], fill=C["text"], class_="label", dominant_baseline="auto")
        if len(lines) > 1:
            svg.text(bar_x, name_y + 16, lines[1], fill=C["dim"], class_="small", dominant_baseline="auto")

        # Bar
        h_bar_value(svg, bar_start, y, bar_area_w, ppl, max_ppl, color, f"{ppl:.1f}", bar_h)

        # Vocab annotation below bar
        svg.text(bar_start, y + bar_h + 18, f"{vocab:,} vocab  ·  {tokens:,} tokens",
                 fill=C["dim"], class_="small")

    # Human baseline — vertical line at the PPL=54.6 position on the bar scale
    human_x = bar_start + (HUMAN_PPL / max_ppl) * bar_area_w
    bars_bottom = bar_top + len(sorted_corpora) * (bar_h + gap) - gap
    svg.line(human_x, bar_top - 14, human_x, bars_bottom + bar_h + 4,
             stroke=C["red"], stroke_width="1.5", stroke_dasharray="6,4")
    # Label above the line
    svg.text(human_x, bar_top - 22, f"Human text  PPL {HUMAN_PPL}",
             fill=C["red"], class_="small", text_anchor="middle")

    # Footer
    svg.text(52, H - 30, "Data: GPT-2-small via HuggingFace transformers  ·  10 samples × 500 tokens  ·  Apple M3",
             fill=C["dim"], class_="small")

    return svg


def diagram_ppl_vs_vocab() -> SVG:
    """Scatter plot: PPL vs vocabulary size."""
    W, H = 840, 540
    svg = SVG(W, H)

    svg.rect(0, 0, W, H, fill=C["bg"])
    svg.rect(16, 16, W - 32, H - 32, rx="8", fill=C["card"], stroke=C["border"], stroke_width="1")

    svg.text(48, 52, "Perplexity vs. Vocabulary Size", fill=C["text"], class_="title")
    svg.text(48, 74, "The dominant quality factor for n-gram models", fill=C["dim"], class_="subtitle")

    # Plot area — wider and taller
    px, py, pw, ph = 120, 100, 580, 340
    x_min, x_max = 0, 120_000
    y_min, y_max = 50, 420

    def to_x(v): return px + (v / x_max) * pw if x_max > 0 else px
    def to_y(v): return py + ph - ((v - y_min) / (y_max - y_min)) * ph

    # Grid
    for yv, ylabel in [(100, "100"), (200, "200"), (300, "300"), (400, "400")]:
        yy = to_y(yv)
        svg.line(px, yy, px + pw, yy, stroke=C["border"], stroke_width="1")
        svg.text(px - 10, yy + 4, ylabel, fill=C["dim"], class_="tick", text_anchor="end")

    for xv, xlabel in [(0, "0"), (20_000, "20K"), (40_000, "40K"), (60_000, "60K"), (80_000, "80K"), (100_000, "100K"), (120_000, "120K")]:
        xx = to_x(xv)
        svg.line(xx, py, xx, py + ph, stroke=C["border"], stroke_width="1")
        svg.text(xx, py + ph + 16, xlabel, fill=C["dim"], class_="tick", text_anchor="middle")

    # Axis labels
    svg.text(px + pw / 2, py + ph + 42, "Vocabulary Size", fill=C["dim"], class_="label", text_anchor="middle")
    svg.text(30, py + ph / 2, "GPT-2 PPL", fill=C["dim"], class_="label", text_anchor="middle",
             transform=f"rotate(-90, 30, {py + ph/2})")

    # Trend line (approximate)
    pts = [(c[2], c[3]) for c in CORPORA]
    pts.sort()
    if len(pts) >= 2:
        d_parts = [f"M{to_x(pts[0][0])},{to_y(pts[0][1])}"]
        for v, p in pts[1:]:
            d_parts.append(f"L{to_x(v)},{to_y(p)}")
        svg.path(" ".join(d_parts), fill="none", stroke=C["orange"], stroke_width="2",
                 stroke_dasharray="6,4", opacity="0.6")

    # Data points — with carefully staggered labels to avoid overlap
    # The 4 medium-vocab corpora (20K-28K, PPL 136-206) cluster tightly
    data_points = sorted(enumerate(CORPORA), key=lambda x: x[1][2])  # sort by vocab

    # Precompute positions and assign label quadrants
    positions = []
    for i, (label, tokens, vocab, ppl, ttr, baseline) in data_points:
        name = label.split("\n")[0]
        cx, cy = to_x(vocab), to_y(ppl)
        positions.append((i, name, tokens, vocab, ppl, cx, cy, PALETTE[i % len(PALETTE)]))

    # Manual label placement to avoid overlaps
    # For the cluster around 20K-28K vocab, stagger labels in different directions
    label_offsets = [
        # (ox, oy, oy2) — ox/oy for name, oy2 offset for detail line
        # Lewis Carroll: far left, place label above-right
        (12, -18, 14),
        # H.G. Wells: cluster area, place label above-right but higher
        (12, -28, 14),
        # G.K. Chesterton: cluster area, place label below-right
        (12, 4, 14),
        # Arthur Conan Doyle: cluster area, place label right and up
        (12, -12, 14),
        # Gutenberg 4-author: mid-range, label right
        (12, -8, 14),
        # WikiText-103: far right, label offset down
        (12, -14, 14),
    ]

    for j, (orig_i, name, tokens, vocab, ppl, cx, cy, color) in enumerate(positions):
        svg.circle(cx, cy, 7, fill=color, stroke=C["card"], stroke_width="2")

        ox, oy, oy2 = label_offsets[j]
        svg.text(cx + ox, cy + oy, name, fill=C["text"], class_="small")
        svg.text(cx + ox, cy + oy + oy2, f"PPL {ppl:.0f}  ·  {tokens:,} tok",
                 fill=C["dim"], class_="small")

    # Human baseline
    svg.line(px, to_y(HUMAN_PPL), px + pw, to_y(HUMAN_PPL),
             stroke=C["red"], stroke_width="1.5", stroke_dasharray="8,4")
    svg.text(px + pw + 8, to_y(HUMAN_PPL) + 4, f"Human {HUMAN_PPL:.1f}", fill=C["red"], class_="small",
             dominant_baseline="middle")

    svg.text(48, H - 24, "Each point = one corpus. Vocab size dominates over token count. 4 single-author corpora cluster at 20K–28K vocab.",
             fill=C["dim"], class_="small")

    return svg


def diagram_synonym_tradeoff() -> SVG:
    """Dual panel: PPL bars + TTR line vs swap_prob."""
    W, H = 720, 400
    svg = SVG(W, H)

    svg.rect(0, 0, W, H, fill=C["bg"])
    svg.rect(16, 16, W - 32, H - 32, rx="8", fill=C["card"], stroke=C["border"], stroke_width="1")

    svg.text(48, 52, "Synonym Ring Swap Probability Tuning", fill=C["text"], class_="title")
    svg.text(48, 74, "Gutenberg 4-author corpus · PPL ↑ = worse coherence · TTR ↑ = more vocabulary diversity",
             fill=C["dim"], class_="subtitle")

    # Left: PPL bars
    lx, ly, lw, lh = 60, 105, 240, 240
    max_ppl = max(s[1] for s in SWAP_TUNING) * 1.15

    svg.text(lx + lw / 2, ly - 5, "Perplexity (GPT-2)", fill=C["text"], class_="label", text_anchor="middle")

    for i, (sp, ppl, ttr) in enumerate(SWAP_TUNING):
        bar_w = 50
        bx = lx + i * 80 + 15
        bar_h = (ppl / max_ppl) * (lh - 30)
        by = ly + lh - bar_h - 20

        h_bar(svg, bx, by, bar_w, bar_h, PALETTE[i])
        svg.text(bx + bar_w / 2, by - 6, f"{ppl:.1f}", fill=C["text"], class_="label", text_anchor="middle")
        svg.text(bx + bar_w / 2, ly + lh - 2, f"swap={sp:.2f}", fill=C["dim"], class_="small", text_anchor="middle")

    # Right: TTR line
    rx, ry, rw, rh = 380, 105, 270, 240
    ttr_min, ttr_max = 0.60, 0.76

    # Grid
    for tv, tlbl in [(0.62, "0.62"), (0.66, "0.66"), (0.70, "0.70"), (0.74, "0.74")]:
        yy = ry + rh - ((tv - ttr_min) / (ttr_max - ttr_min)) * (rh - 30)
        svg.line(rx, yy, rx + rw, yy, stroke=C["border"], stroke_width="1")
        svg.text(rx - 8, yy + 4, tlbl, fill=C["dim"], class_="tick", text_anchor="end")

    svg.text(rx + rw / 2, ry - 5, "Type-Token Ratio", fill=C["text"], class_="label", text_anchor="middle")

    # TTR line
    ttr_pts = []
    for i, (sp, ppl, ttr) in enumerate(SWAP_TUNING):
        px_x = rx + i * (rw / (len(SWAP_TUNING) - 1)) if len(SWAP_TUNING) > 1 else rx + rw / 2
        px_y = ry + rh - ((ttr - ttr_min) / (ttr_max - ttr_min)) * (rh - 30)
        ttr_pts.append((px_x, px_y))
        svg.circle(px_x, px_y, 5, fill=PALETTE[i], stroke=C["card"], stroke_width="2")
        svg.text(px_x, px_y - 12, f"{ttr:.3f}", fill=C["text"], class_="small", text_anchor="middle")

    if len(ttr_pts) >= 2:
        d = " ".join(f"L{x},{y}" if i > 0 else f"M{x},{y}" for i, (x, y) in enumerate(ttr_pts))
        svg.path(d, fill="none", stroke=C["green"], stroke_width="2.5")

    svg.text(48, H - 24, "swap_prob=0.10–0.15 is the practical sweet spot · ΔPPL ≈ 90 per +0.15 swap",
             fill=C["dim"], class_="small")

    return svg


def diagram_corpus_comparison() -> SVG:
    """Grouped bar chart: tokens, vocab, PPL for each corpus."""
    W, H = 960, 540
    svg = SVG(W, H)

    svg.rect(0, 0, W, H, fill=C["bg"])
    svg.rect(16, 16, W - 32, H - 32, rx="8", fill=C["card"], stroke=C["border"], stroke_width="1")

    svg.text(48, 52, "Corpus Size vs. Model Quality", fill=C["text"], class_="title")
    svg.text(48, 74, "Normalized comparison: tokens, vocabulary, and resulting PPL per corpus",
             fill=C["dim"], class_="subtitle")

    # Normalize all values to 0-1 for comparison
    labels = [c[0].split("\n")[0] for c in CORPORA]
    max_tok = max(c[1] for c in CORPORA)
    max_voc = max(c[2] for c in CORPORA)
    max_ppl = max(c[3] for c in CORPORA)

    # Wider chart area
    cx = 80
    cy = 120
    cw = 780
    ch = 260
    n = len(CORPORA)
    group_w = cw / n
    bar_w = min(group_w * 0.22, 32)

    # Y-axis
    for yv, ylabel in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]:
        yy = cy + ch - yv * ch
        svg.line(cx, yy, cx + cw, yy, stroke=C["border"], stroke_width="1")
        svg.text(cx - 10, yy + 4, ylabel, fill=C["dim"], class_="tick", text_anchor="end")

    svg.text(cx - 32, cy + ch / 2, "% of max", fill=C["dim"], class_="small", text_anchor="middle",
             transform=f"rotate(-90, {cx-32}, {cy+ch/2})")

    metrics = [
        ("Tokens", C["blue"], lambda c: c[1] / max_tok),
        ("Vocab", C["purple"], lambda c: c[2] / max_voc),
        ("PPL", C["red"], lambda c: c[3] / max_ppl),
    ]

    # Short names for x-axis to avoid overlap
    short_names = {
        "Lewis Carroll": "L. Carroll",
        "Arthur Conan Doyle": "A.C. Doyle",
        "H.G. Wells": "H.G. Wells",
        "G.K. Chesterton": "G.K. Chesterton",
        "Gutenberg 4-author": "Gutenberg-4",
        "WikiText-103": "WikiText-103",
    }

    for i, (label, tokens, vocab, ppl, ttr, baseline) in enumerate(CORPORA):
        gx = cx + i * group_w + group_w / 2
        name = label.split("\n")[0]
        sname = short_names.get(name, name)

        for j, (mname, mcolor, mfn) in enumerate(metrics):
            val = mfn((label, tokens, vocab, ppl, ttr, baseline))
            bar_h = val * ch
            bx = gx + (j - 1) * (bar_w + 5)
            by = cy + ch - bar_h

            h_bar(svg, bx, by, bar_w, bar_h, mcolor, radius=2)

        # Label — short name on line 1, detail on line 2
        svg.text(gx, cy + ch + 22, sname, fill=C["text"], class_="small", text_anchor="middle")
        svg.text(gx, cy + ch + 38, f"{tokens:,} tok  ·  PPL {ppl:.0f}", fill=C["dim"], class_="small",
                 text_anchor="middle")

    # Legend
    lx = cx + cw - 180
    for j, (mname, mcolor, _) in enumerate(metrics):
        h_bar(svg, lx + j * 70, cy - 28, 14, 14, mcolor, radius=2)
        svg.text(lx + j * 70 + 20, cy - 18, mname, fill=C["dim"], class_="small")

    svg.text(48, H - 28, "Tokens and vocab normalized to max across corpora for visual comparison  —  all 6 corpora shown with short names to avoid overlap",
             fill=C["dim"], class_="small")

    return svg


def diagram_build_performance() -> SVG:
    """Build time and model size by corpus."""
    BUILD_DATA = [
        ("Lewis Carroll", 0.04, 1.4, 70_000, 7_647, PALETTE[0]),
        ("A.C. Doyle", 0.31, 9.0, 584_000, 28_289, PALETTE[1]),
        ("H.G. Wells", 0.15, 5.1, 289_000, 20_728, PALETTE[2]),
        ("G.K. Chesterton", 0.18, 5.6, 315_000, 21_207, PALETTE[3]),
        ("Gutenberg (4)", 0.38, 12.6, 761_000, 41_358, PALETTE[4]),
        ("WikiText-103", 2.52, 60.4, 4_293_000, 111_665, PALETTE[5]),
    ]

    W, H = 800, 480
    svg = SVG(W, H)

    svg.rect(0, 0, W, H, fill=C["bg"])
    svg.rect(16, 16, W - 32, H - 32, rx="8", fill=C["card"], stroke=C["border"], stroke_width="1")

    svg.text(48, 52, "Build Performance", fill=C["text"], class_="title")
    svg.text(48, 74, "Model build time vs. corpus size · Apple M3 · release build",
             fill=C["dim"], class_="subtitle")

    # Table-style layout
    headers = ["Corpus", "Tokens", "Vocab", "States", "Edges", "Blob", "Time"]
    col_x = [48, 200, 300, 380, 460, 540, 620]

    for i, hdr in enumerate(headers):
        svg.text(col_x[i], 110, hdr, fill=C["dim"], class_="small", font_weight="bold")

    svg.line(48, 116, col_x[-1] + 100, 116, stroke=C["border"], stroke_width="1")

    build_data_rows = [
        ("Lewis Carroll", "70K", "7.6K", "8.2K", "31K", "1.4 MB", "0.04s"),
        ("A.C. Doyle", "584K", "28.3K", "54K", "271K", "9.0 MB", "0.31s"),
        ("H.G. Wells", "289K", "20.7K", "29K", "135K", "5.1 MB", "0.15s"),
        ("G.K. Chesterton", "315K", "21.2K", "33K", "149K", "5.6 MB", "0.18s"),
        ("Gutenberg (4)", "761K", "41.4K", "70K", "366K", "12.6 MB", "0.38s"),
        ("WikiText-103", "4.3M", "111.7K", "379K", "1965K", "60.4 MB", "2.52s"),
    ]

    for row_i, row in enumerate(build_data_rows):
        y = 132 + row_i * 30
        bg_color = C["card"] if row_i % 2 == 0 else C["bg"]
        svg.rect(40, y - 4, W - 80, 28, rx="4", fill=bg_color)
        for col_i, val in enumerate(row):
            color = C["green"] if col_i == len(row) - 1 else C["text"]
            svg.text(col_x[col_i], y + 16, val, fill=color, class_="small" if col_i > 0 else "label",
                     dominant_baseline="middle")

    # Performance summary
    svg.text(48, 370, "Generation Performance (all models)", fill=C["text"], class_="label", font_weight="bold")
    perf_items = [
        ("Token rate (small corpus)", "8.4M tok/s"),
        ("Token rate (60 MB blob)", "2.3M tok/s"),
        ("Latency p50", "0.11 µs"),
        ("Latency p99.9", "0.33 µs"),
        ("Hot-path allocs", "near-zero"),
    ]
    for i, (label, val) in enumerate(perf_items):
        y = 394 + i * 16
        svg.text(48, y, label, fill=C["dim"], class_="small")
        svg.text(200, y, val, fill=C["text"], class_="small")

    return svg


def diagram_faiss_workflow() -> SVG:
    """Flow diagram: FAISS synonym ring construction pipeline."""
    W, H = 860, 600
    svg = SVG(W, H)

    svg.rect(0, 0, W, H, fill=C["bg"])
    svg.rect(16, 16, W - 32, H - 32, rx="8", fill=C["card"], stroke=C["border"], stroke_width="1")

    svg.text(48, 52, "FAISS-Accelerated Synonym Ring Construction", fill=C["text"], class_="title")
    svg.text(48, 74, "44× faster than brute-force  ·  O(V²·dim) → O(V·log V)",
             fill=C["dim"], class_="subtitle")

    # Top row: 4 boxes with equal spacing
    box_colors = [C["blue"], C["purple"], C["green"], C["orange"]]
    bw, bh = 155, 76
    bx_start = 48
    bx_gap = 32
    by_top = 110

    top_boxes = [
        ("Corpus", ".txt files"),
        ("Vocabulary", "unique tokens"),
        ("Embeddings", "all-MiniLM-L6-v2\n384-dim, L2-norm"),
        ("FAISS Search", "IndexFlatIP\nbatch cosine search"),
    ]

    for i, (title, subtitle) in enumerate(top_boxes):
        x = bx_start + i * (bw + bx_gap)
        y = by_top
        color = box_colors[i]
        svg.rect(x, y, bw, bh, rx="6", fill=color, opacity="0.15", stroke=color, stroke_width="1.5")
        svg.text(x + bw / 2, y + 24, title, fill=color, class_="label", text_anchor="middle",
                 font_weight="bold")
        lines = subtitle.split("\n")
        for li, line in enumerate(lines):
            svg.text(x + bw / 2, y + 46 + li * 14, line, fill=C["dim"], class_="small",
                     text_anchor="middle")

    # Arrows between top boxes
    for i in range(3):
        ax = bx_start + i * (bw + bx_gap) + bw
        ay = by_top + bh / 2
        bx_next = bx_start + (i + 1) * (bw + bx_gap)
        svg.line(ax + 4, ay, bx_next - 4, ay, stroke=C["dim"], stroke_width="2",
                 marker_end="url(#arrowhead)")

    # Arrow head def
    svg.defs.append(
        '<marker id="arrowhead" markerWidth="10" markerHeight="7" refX="9" refY="3.5" orient="auto">'
        '<polygon points="0 0, 10 3.5, 0 7" fill="#8b949e"/></marker>'
    )

    # Middle row: split from Embeddings+FAISS to Synonym Rings + Rings Binary
    mid_y = 236
    split_from_x = bx_start + 2 * (bw + bx_gap) + bw / 2  # center of Embeddings
    split_from_bottom = by_top + bh

    # Synonym Rings box (left)
    sx, sy, sw, sh = 130, mid_y, 262, 80
    svg.rect(sx, sy, sw, sh, rx="6", fill=C["cyan"], opacity="0.12", stroke=C["cyan"], stroke_width="1.5")
    svg.text(sx + sw / 2, sy + 24, "Synonym Rings", fill=C["cyan"], class_="label",
             text_anchor="middle", font_weight="bold")
    svg.text(sx + sw / 2, sy + 44, "Top-K neighbors above threshold", fill=C["dim"], class_="small",
             text_anchor="middle")
    svg.text(sx + sw / 2, sy + 62, "Walker's alias per ring", fill=C["dim"], class_="small",
             text_anchor="middle")

    # Rings Binary File box (right)
    rx_, ry_, rw, rh = 460, mid_y, 262, 80
    svg.rect(rx_, ry_, rw, rh, rx="6", fill=C["orange"], opacity="0.12", stroke=C["orange"], stroke_width="1.5")
    svg.text(rx_ + rw / 2, ry_ + 24, "Rings Binary File", fill=C["orange"], class_="label",
             text_anchor="middle", font_weight="bold")
    svg.text(rx_ + rw / 2, ry_ + 44, "[swap_prob][offsets][ids][alias]", fill=C["dim"], class_="small",
             text_anchor="middle")
    svg.text(rx_ + rw / 2, ry_ + 62, "~1.6 MB for 41K vocab", fill=C["dim"], class_="small",
             text_anchor="middle")

    # Split arrows from top row to middle row
    svg.line(split_from_x, split_from_bottom, sx + sw / 2, sy, stroke=C["dim"], stroke_width="2",
             marker_end="url(#arrowhead)")
    svg.line(split_from_x, split_from_bottom, rx_ + rw / 2, ry_, stroke=C["dim"], stroke_width="2",
             marker_end="url(#arrowhead)")

    # Arrow from Synonym Rings to Rings Binary
    svg.line(sx + sw, sy + sh / 2, rx_, ry_ + rh / 2, stroke=C["dim"], stroke_width="2",
             marker_end="url(#arrowhead)")

    # Bottom: Model blob
    blob_y = 386
    mx, my, mw, mh = 230, blob_y, 390, 74
    svg.rect(mx, my, mw, mh, rx="6", fill=C["green"], opacity="0.12", stroke=C["green"], stroke_width="2")
    svg.text(mx + mw / 2, my + 24, "snakepit build --synonym-rings rings.bin", fill=C["green"],
             class_="label", text_anchor="middle", font_weight="bold")
    svg.text(mx + mw / 2, my + 48, "Bytes copied directly into blob  ·  zero recomputation", fill=C["dim"],
             class_="small", text_anchor="middle")

    # Arrow from Rings Binary down to Model Blob
    svg.line(rx_ + rw / 2, ry_ + rh, mx + mw / 2, my, stroke=C["dim"], stroke_width="2",
             marker_end="url(#arrowhead)")

    # Performance note — well below the blob
    svg.text(W / 2, 502, "Brute-force (Rust): 311s  ·  FAISS (Python): 7s  ·  44× speedup  ·  Embedding: 6s  ·  Total: ~13s",
             fill=C["green"], class_="label", text_anchor="middle")
    svg.text(W / 2, 524, "For 41K vocabulary × 384-dim embeddings on Apple M3",
             fill=C["dim"], class_="small", text_anchor="middle")

    return svg


def diagram_generation_loop() -> SVG:
    """Generation hot loop diagram."""
    W, H = 940, 560
    svg = SVG(W, H)

    svg.rect(0, 0, W, H, fill=C["bg"])
    svg.rect(16, 16, W - 32, H - 32, rx="8", fill=C["card"], stroke=C["border"], stroke_width="1")

    svg.text(48, 52, "Generation Hot Loop", fill=C["text"], class_="title")
    svg.text(48, 74, "One token = 1 hash lookup + 1 alias sample + 1 byte write  ·  0.11 µs  ·  near-zero allocations",
             fill=C["dim"], class_="subtitle")

    # Loop boxes — wider, taller, more gap
    steps = [
        ("Load Blob", "mmap or\nbyte slice", C["blue"]),
        ("Session Init", "PRNG seed\n+ counter", C["purple"]),
        ("Hash Context", "packed context\n→ state ID", C["cyan"]),
        ("Alias Sample", "O(1) weighted\ntoken selection", C["green"]),
        ("Backoff?", "dead end?\ntruncate context", C["orange"]),
        ("Synonym?", "swap_prob\nhash check", C["pink"]),
        ("Emit UTF-8", "write bytes\nadvance context", C["blue"]),
    ]

    box_w, box_h = 98, 72
    start_x, start_y = 52, 110
    gap_x = 18

    for i, (title, desc, color) in enumerate(steps):
        x = start_x + i * (box_w + gap_x)
        y = start_y

        svg.rect(x, y, box_w, box_h, rx="6", fill=color, opacity="0.15", stroke=color, stroke_width="1.5")
        svg.text(x + box_w / 2, y + 22, title, fill=color, class_="small", text_anchor="middle",
                 font_weight="bold")
        for li, line in enumerate(desc.split("\n")):
            svg.text(x + box_w / 2, y + 42 + li * 14, line, fill=C["dim"], class_="small",
                     text_anchor="middle")

        # Arrow to next
        if i < len(steps) - 1:
            ax = x + box_w
            ay = y + box_h / 2
            svg.line(ax + 2, ay, ax + gap_x - 2, ay, stroke=C["dim"], stroke_width="1.5",
                     marker_end="url(#arrowhead)")

    # Loopback arrow
    last_box_x = start_x + (len(steps) - 1) * (box_w + gap_x)
    first_box_cx = start_x + box_w / 2
    last_box_cx = last_box_x + box_w / 2
    loop_y = start_y + box_h + 36

    svg.path(
        f"M{last_box_cx},{start_y + box_h} "
        f"L{last_box_cx},{loop_y} "
        f"L{first_box_cx},{loop_y} "
        f"L{first_box_cx},{start_y + box_h + 2}",
        fill="none", stroke=C["yellow"], stroke_width="1.5", stroke_dasharray="5,3",
        marker_end="url(#arrowhead)",
    )
    svg.text(start_x + (last_box_x - start_x) / 2 + box_w / 2, loop_y - 6,
             "loop until budget exhausted",
             fill=C["yellow"], class_="small", text_anchor="middle")

    # Performance stats — more spacing
    stats = [
        ("Throughput", "8,430,926 tok/s", "order 3, Carroll corpus"),
        ("Latency (p50)", "0.11 µs/token", "1 hash + 1 alias + 1 write"),
        ("Memory", "near-zero allocs/token", "preallocated buffer + cache ring"),
    ]

    stats_y = loop_y + 42
    for i, (label, val, note) in enumerate(stats):
        sy = stats_y + i * 28
        svg.text(start_x, sy, label, fill=C["dim"], class_="small")
        svg.text(start_x + 180, sy, val, fill=C["green"], class_="label", font_weight="bold")
        svg.text(start_x + 400, sy, note, fill=C["dim"], class_="small")

    # Code snippet
    code_y = stats_y + 105
    svg.text(48, code_y, "Hot path pseudocode:", fill=C["dim"], class_="small")
    code_lines = [
        "  loop:  draw = prng.next_u64()",
        "         state = states[ctx]",
        "         idx = draw & mask;  token = alias_sample(state, idx)",
        "         if backoff_needed: ctx = truncate(ctx); continue",
        "         if synonym_check(token): token = swap(token, ring)",
        "         write(token);  ctx = advance(ctx, token);  budget--",
    ]
    for li, line in enumerate(code_lines):
        svg.text(48, code_y + 18 + li * 15, line, fill=C["cyan"], class_="mono")

    return svg


# ── Registry ───────────────────────────────────────────────────────────────

DIAGRAMS: dict[str, tuple[Callable[[], SVG], str]] = {
    "quality_hierarchy": (diagram_quality_hierarchy, "PPL bar chart by corpus (best to worst)"),
    "ppl_vs_vocab": (diagram_ppl_vs_vocab, "Scatter plot: PPL vs vocabulary size"),
    "synonym_tradeoff": (diagram_synonym_tradeoff, "Swap probability tuning: PPL + TTR"),
    "corpus_comparison": (diagram_corpus_comparison, "Normalized comparison: tokens, vocab, PPL"),
    "build_performance": (diagram_build_performance, "Build time and model size table"),
    "faiss_workflow": (diagram_faiss_workflow, "FAISS synonym ring construction pipeline"),
    "generation_loop": (diagram_generation_loop, "Generation hot loop with performance stats"),
}


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    if "--list" in sys.argv:
        print("Available diagrams:")
        for name, (_, desc) in DIAGRAMS.items():
            print(f"  {name}: {desc}")
        return

    os.makedirs(OUT_DIR, exist_ok=True)

    selected = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not selected:
        selected = list(DIAGRAMS.keys())

    for name in selected:
        if name not in DIAGRAMS:
            print(f"Unknown diagram: {name}", file=sys.stderr)
            continue

        fn, _ = DIAGRAMS[name]
        print(f"Generating {name}...", end=" ", flush=True)
        svg = fn()
        path = os.path.join(OUT_DIR, f"{name}.svg")
        with open(path, "w") as f:
            f.write(svg.render())
        print(f"{os.path.getsize(path):,} bytes")

    print(f"\n{len(selected)} diagrams written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
