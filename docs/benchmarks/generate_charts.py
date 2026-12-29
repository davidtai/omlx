#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic SVG comparison charts for 0MLX benchmark docs.

All numbers in this script match verified Apple M5 Ultra (512 GB, macOS 27.2)
A/B and context-sweep measurements comparing:
  - Old: Stock oMLX + Apple MLX 0.33.0 + compiled native `_ext` kernels
  - New: 0MLX (quicksilver-ai/omlx) on Quicksilver (`libquicksilver.dylib`), zero native `_ext`

Run from repo root:
    python3 docs/benchmarks/generate_charts.py
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "charts"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
C_BG = "#ffffff"
C_BORDER = "#e2e8f0"
C_GRID = "#eef2f6"
C_TEXT = "#0f172a"
C_MUTED = "#475569"
C_OLD = "#94a3b8"
C_NEW = "#2563eb"
C_NEW_DEC = "#6366f1"
C_NEW_MEM = "#0d9488"
C_UNTUNED = "#d97706"
C_POS = "#047857"
C_NEG = "#b45309"
C_NEUTRAL = "#475569"


@dataclass(frozen=True)
class Model16K:
    name: str
    subtitle: str
    slug: str
    old_prefill: float
    new_prefill: float
    old_decode: float
    new_decode: float
    old_mem_gib: float | None
    new_mem_gib: float | None
    tuned: bool


MODELS_16K: list[Model16K] = [
    Model16K(
        name="Qwen4 35B A3B (tuned)",
        subtitle="oQ4e-mtp · 16K/1024",
        slug="qwen4-35b-a3b",
        old_prefill=9031.0,
        new_prefill=10346.0,
        old_decode=225.10,
        new_decode=240.75,
        old_mem_gib=76.00,  # 256K paired sweep (16K untuned: 37.44 -> 36.88)
        new_mem_gib=44.24,
        tuned=True,
    ),
    Model16K(
        name="Qwen4 35B A3B (untuned)",
        subtitle="oQ4e-mtp · 16K baseline",
        slug="qwen4-35b-a3b",
        old_prefill=9031.0,
        new_prefill=9447.2,
        old_decode=225.10,
        new_decode=202.66,
        old_mem_gib=37.44,
        new_mem_gib=36.88,
        tuned=False,
    ),
    Model16K(
        name="Qwen 3.8 Flash",
        subtitle="oQ4e-mtp · 16K/1024",
        slug="qwen38-flash",
        old_prefill=4617.0,
        new_prefill=5385.7,
        old_decode=128.31,
        new_decode=131.09,
        old_mem_gib=107.86,
        new_mem_gib=107.67,
        tuned=True,
    ),
    Model16K(
        name="NemoChonk Nano 95B",
        subtitle="oQ4e-mtp · 16K/1024",
        slug="nemochonk-nano-95b",
        old_prefill=4511.0,
        new_prefill=5101.0,
        old_decode=130.70,
        new_decode=135.40,
        old_mem_gib=59.60,
        new_mem_gib=58.40,
        tuned=True,
    ),
    Model16K(
        name="Inkling 2 Mini",
        subtitle="MLX-8bit · 16K sweep",
        slug="inkling-2-mini",
        old_prefill=5157.8,
        new_prefill=5828.2,
        old_decode=150.00,
        new_decode=148.65,
        old_mem_gib=23.84,
        new_mem_gib=21.14,
        tuned=False,
    ),
    Model16K(
        name="GLM-5.3 Flash (spec off)",
        subtitle="oQ2.5e · 16K/1024",
        slug="glm-53-flash",
        old_prefill=1938.8,
        new_prefill=2060.9,
        old_decode=54.27,
        new_decode=54.37,
        old_mem_gib=119.16,
        new_mem_gib=119.74,
        tuned=True,
    ),
    Model16K(
        name="Muse Glimmer 1.5 30B",
        subtitle="oQ4e · 16K (untuned)",
        slug="muse-glimmer-15-30b",
        old_prefill=2109.6,
        new_prefill=2121.2,
        old_decode=47.57,
        new_decode=47.39,
        old_mem_gib=23.60,
        new_mem_gib=23.00,
        tuned=False,
    ),
    Model16K(
        name="DeepSeek-V4.1-Flash*",
        subtitle="oQ2.5e-mtp · pre-PR #4",
        slug="deepseek-v41-flash",
        old_prefill=2291.0,
        new_prefill=2083.0,
        old_decode=81.40,
        new_decode=83.40,
        old_mem_gib=331.0,
        new_mem_gib=331.0,
        tuned=False,
    ),
]


LONG_CTX_MEM = [
    ("Qwen4 35B · 256K", 76.00, 44.24),
    ("Qwen4 35B · 512K", 180.49, 52.43),
    ("Qwen4 35B · 1M", 219.51, 68.73),
    ("Inkling 2 Mini · 64K", 26.82, 22.72),
    ("Inkling 2 Mini · 256K", 52.43, 29.62),
    ("Inkling 2 Mini · 512K", 69.94, 39.21),
    ("Inkling 2 Mini · 1M", 55.60, 53.36),
    ("Muse Glimmer 30B · 256K", 29.52, 24.21),
]


QWEN4_SERIES = [
    ("16K*", 9031.0, 9447.2, 225.10, 202.66, 37.44, 36.88),
    ("16K", 9031.0, 10346.0, 225.10, 240.75, None, None),
    ("256K", 10267.0, 10433.5, 146.43, 161.14, 76.00, 44.24),
    ("512K", 9098.8, 9235.2, 118.36, 129.80, 180.49, 52.43),
    ("1M", 7180.6, 7347.3, 84.81, 90.42, 219.51, 68.73),
]


INKLING_SERIES = [
    ("16K", 5157.8, 5828.2, 150.00, 148.65, 23.84, 21.14),
    ("64K", 4882.2, 5478.4, 145.00, 148.53, 26.82, 22.72),
    ("256K", 3335.5, 3489.1, 97.78, 98.50, 52.43, 29.62),
    ("512K", 2289.4, 2323.6, 106.11, 105.49, 69.94, 39.21),
    ("1M", 1402.5, 1407.2, 45.30, 44.98, 55.60, 53.36),
]


def fmt_pct(old: float, new: float) -> str:
    pct = (new - old) / old * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" '
        f'fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>',
        "  <style>",
        f"    .title {{ font: 700 17px {FONT}; fill: {C_TEXT}; }}",
        f"    .sub {{ font: 400 12px {FONT}; fill: {C_MUTED}; }}",
        f"    .label {{ font: 600 12px {FONT}; fill: {C_TEXT}; }}",
        f"    .label-sub {{ font: 400 10.5px {FONT}; fill: {C_MUTED}; }}",
        f"    .axis {{ font: 500 11px {FONT}; fill: {C_MUTED}; }}",
        f"    .val {{ font: 600 11px {FONT}; fill: {C_TEXT}; }}",
        f"    .delta-pos {{ font: 700 11px {FONT}; fill: {C_POS}; }}",
        f"    .delta-neg {{ font: 700 11px {FONT}; fill: {C_NEG}; }}",
        f"    .delta-neu {{ font: 600 11px {FONT}; fill: {C_NEUTRAL}; }}",
        f"    .legend {{ font: 500 11.5px {FONT}; fill: {C_TEXT}; }}",
        f"    .foot {{ font: 400 10.5px {FONT}; fill: {C_MUTED}; }}",
        "  </style>",
    ]


def build_overview_indexed() -> str:
    """Indexed overview chart: Old (Stock+native) = 100 for Prefill, Decode, and Peak Memory."""
    width = 940
    row_h = 56
    top = 108
    bottom = 58
    left = 205
    right = 235
    height = top + len(MODELS_16K) * row_h + bottom
    plot_w = width - left - right

    x_min, x_max = 50.0, 125.0

    def x_pos(val: float) -> float:
        clamped = max(x_min, min(x_max, val))
        return left + (clamped - x_min) / (x_max - x_min) * plot_w

    lines = svg_header(width, height, "Old vs New Indexed Comparison (Stock oMLX = 100)")
    lines.append('  <text x="28" y="34" class="title">Old vs New Indexed Comparison (Stock oMLX + Native _ext = 100)</text>')
    lines.append(
        '  <text x="28" y="54" class="sub">'
        'Apple M5 Ultra (512 GB, macOS 27.2) · Prefill &amp; Decode: &gt;100 is faster · '
        'Peak Memory: &lt;100 uses less RAM</text>'
    )

    ly = 78
    legend_items = [
        (28, C_NEW, "Prefill (>100 faster)"),
        (190, C_NEW_DEC, "Decode (>100 faster)"),
        (360, C_NEW_MEM, "Peak Memory (<100 less RAM)"),
        (585, C_UNTUNED, "Untuned / Pre-port"),
    ]
    for lx, col, txt in legend_items:
        lines.append(f'  <rect x="{lx}" y="{ly - 9}" width="12" height="10" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 17}" y="{ly}" class="legend">{escape(txt)}</text>')

    col_x = width - right + 22
    lines.append(f'  <text x="{col_x}" y="{top - 12}" class="axis">Indexed (Old = 100)</text>')

    for tick in (50, 60, 70, 80, 90, 100, 110, 120):
        tx = x_pos(tick)
        is_base = tick == 100
        stroke = "#334155" if is_base else C_GRID
        sw = "1.6" if is_base else "1"
        dash = ' stroke-dasharray="4,3"' if is_base else ""
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{top - 8}" x2="{tx:.1f}" '
            f'y2="{top + len(MODELS_16K) * row_h}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        lbl = "100 (Old)" if is_base else str(tick)
        lines.append(
            f'  <text x="{tx:.1f}" y="{top + len(MODELS_16K) * row_h + 18}" text-anchor="middle" class="axis">{lbl}</text>'
        )

    base_x = x_pos(100.0)
    for i, m in enumerate(MODELS_16K):
        y0 = top + i * row_h
        if i % 2 == 1:
            lines.append(f'  <rect x="20" y="{y0}" width="{width - 40}" height="{row_h}" rx="6" fill="#f8fafc"/>')
        lines.append(f'  <text x="28" y="{y0 + 23}" class="label">{escape(m.name)}</text>')
        lines.append(f'  <text x="28" y="{y0 + 39}" class="label-sub">{escape(m.subtitle)}</text>')

        pref_idx = m.new_prefill / m.old_prefill * 100.0
        dec_idx = m.new_decode / m.old_decode * 100.0
        mem_idx = (m.new_mem_gib / m.old_mem_gib * 100.0) if (m.old_mem_gib and m.new_mem_gib) else 100.0

        bars = [
            (pref_idx, y0 + 8, C_NEW if m.tuned else C_UNTUNED, fmt_pct(m.old_prefill, m.new_prefill), "Prefill"),
            (dec_idx, y0 + 23, C_NEW_DEC if m.tuned else "#f59e0b", fmt_pct(m.old_decode, m.new_decode), "Decode"),
            (mem_idx, y0 + 38, C_NEW_MEM, fmt_pct(m.old_mem_gib, m.new_mem_gib) if (m.old_mem_gib and m.new_mem_gib) else "0.0%", "Memory"),
        ]
        for idx_val, by, col, d_txt, tag in bars:
            bx = x_pos(idx_val)
            x_start = min(base_x, bx)
            bw = max(3.5, abs(bx - base_x))
            lines.append(f'  <rect x="{x_start:.1f}" y="{by}" width="{bw:.1f}" height="10" rx="2.5" fill="{col}"/>')
            if tag == "Memory":
                cls = "delta-pos" if idx_val < 99.5 else ("delta-neg" if idx_val > 100.5 else "delta-neu")
            else:
                cls = "delta-pos" if idx_val > 100.5 else ("delta-neg" if idx_val < 99.5 else "delta-neu")
            lines.append(
                f'  <text x="{col_x}" y="{by + 9}" class="axis">{tag}: '
                f'<tspan class="val">{idx_val:5.1f}</tspan> '
                f'<tspan class="{cls}">({d_txt})</tspan></text>'
            )

    lines.append(
        f'  <text x="28" y="{height - 14}" class="foot">'
        'Qwen4 (tuned) Memory uses 256K paired sweep (76.00 -> 44.24 GiB, -41.8%); '
        '*DeepSeek-V4.1-Flash shown pre-PR #4 packed_sparse_attention port.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_grouped_bar_16k(
    title: str,
    subtitle: str,
    unit: str,
    metric: str,
) -> str:
    """Horizontal grouped Old vs New bar chart for 16K prefill or decode."""
    width = 940
    row_h = 54
    top = 96
    bottom = 56
    left = 205
    right = 205
    height = top + len(MODELS_16K) * row_h + bottom
    plot_w = width - left - right

    vals = []
    for m in MODELS_16K:
        if metric == "prefill":
            vals.extend([m.old_prefill, m.new_prefill])
        else:
            vals.extend([m.old_decode, m.new_decode])
    max_val = max(vals)
    step = 2000.0 if metric == "prefill" else 50.0
    x_max = (int(max_val // step) + 1) * step

    def x_pos(v: float) -> float:
        return left + (v / x_max) * plot_w

    lines = svg_header(width, height, title)
    lines.append(f'  <text x="28" y="34" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="28" y="54" class="sub">{escape(subtitle)}</text>')

    ly = 76
    lines.append(f'  <rect x="28" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_OLD}"/>')
    lines.append(f'  <text x="45" y="{ly}" class="legend">Old: Stock oMLX + native _ext</text>')
    lines.append(f'  <rect x="260" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_NEW}"/>')
    lines.append(f'  <text x="277" y="{ly}" class="legend">New: 0MLX on Quicksilver (tuned)</text>')
    lines.append(f'  <rect x="515" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_UNTUNED}"/>')
    lines.append(f'  <text x="532" y="{ly}" class="legend">New: 0MLX (untuned / pre-port)</text>')

    n_ticks = int(x_max // step)
    for k in range(n_ticks + 1):
        tv = k * step
        tx = x_pos(tv)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" '
            f'y2="{top + len(MODELS_16K) * row_h}" stroke="{C_GRID}" stroke-width="1"/>'
        )
        lbl = f"{int(tv):,}"
        lines.append(
            f'  <text x="{tx:.1f}" y="{top + len(MODELS_16K) * row_h + 18}" text-anchor="middle" class="axis">{lbl}</text>'
        )

    for i, m in enumerate(MODELS_16K):
        y0 = top + i * row_h
        if i % 2 == 1:
            lines.append(f'  <rect x="20" y="{y0}" width="{width - 40}" height="{row_h}" rx="6" fill="#f8fafc"/>')
        lines.append(f'  <text x="28" y="{y0 + 22}" class="label">{escape(m.name)}</text>')
        lines.append(f'  <text x="28" y="{y0 + 38}" class="label-sub">{escape(m.subtitle)}</text>')

        old_v = m.old_prefill if metric == "prefill" else m.old_decode
        new_v = m.new_prefill if metric == "prefill" else m.new_decode
        fmt = (lambda v: f"{v:,.1f}") if metric == "prefill" else (lambda v: f"{v:,.2f}")

        ow = max(2.0, x_pos(old_v) - left)
        nw = max(2.0, x_pos(new_v) - left)
        new_col = C_NEW if m.tuned else C_UNTUNED

        lines.append(f'  <rect x="{left}" y="{y0 + 9}" width="{ow:.1f}" height="14" rx="3" fill="{C_OLD}"/>')
        lines.append(f'  <text x="{left + ow + 8:.1f}" y="{y0 + 20}" class="axis">{fmt(old_v)} {unit}</text>')

        lines.append(f'  <rect x="{left}" y="{y0 + 28}" width="{nw:.1f}" height="14" rx="3" fill="{new_col}"/>')
        d_txt = fmt_pct(old_v, new_v)
        cls = "delta-pos" if new_v >= old_v else "delta-neg"
        lines.append(
            f'  <text x="{left + nw + 8:.1f}" y="{y0 + 39}" class="val">{fmt(new_v)} {unit} '
            f'<tspan class="{cls}">({d_txt})</tspan></text>'
        )

    lines.append(
        f'  <text x="28" y="{height - 14}" class="foot">'
        'Apple M5 Ultra (512 GB, macOS 27.2), cold prefill, greedy. '
        'Untuned models show faster prefill and less memory with slightly slower decode.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_long_context_memory() -> str:
    """Horizontal grouped Old vs New peak memory (GiB) at 64K-1M context."""
    width = 940
    row_h = 50
    top = 96
    bottom = 54
    left = 205
    right = 195
    height = top + len(LONG_CTX_MEM) * row_h + bottom
    plot_w = width - left - right
    x_max = 240.0

    def x_pos(v: float) -> float:
        return left + (v / x_max) * plot_w

    lines = svg_header(width, height, "Long-Context Peak Memory (GiB): Old vs New")
    lines.append('  <text x="28" y="34" class="title">Long-Context Peak Memory Savings (64K to 1M Context, GiB)</text>')
    lines.append(
        '  <text x="28" y="54" class="sub">'
        'Lower is better · Apple M5 Ultra (512 GB, macOS 27.2) · Cold prefill, greedy, identical text verified at every point</text>'
    )

    ly = 76
    lines.append(f'  <rect x="28" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_OLD}"/>')
    lines.append(f'  <text x="45" y="{ly}" class="legend">Old: Stock oMLX + Apple MLX 0.33.0 + native _ext</text>')
    lines.append(f'  <rect x="370" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_NEW_MEM}"/>')
    lines.append(f'  <text x="387" y="{ly}" class="legend">New: 0MLX on Quicksilver (libquicksilver.dylib)</text>')

    for tick in range(0, 241, 40):
        tx = x_pos(tick)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" '
            f'y2="{top + len(LONG_CTX_MEM) * row_h}" stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{top + len(LONG_CTX_MEM) * row_h + 18}" text-anchor="middle" class="axis">{tick} GiB</text>'
        )

    for i, (lbl, old_m, new_m) in enumerate(LONG_CTX_MEM):
        y0 = top + i * row_h
        if i % 2 == 1:
            lines.append(f'  <rect x="20" y="{y0}" width="{width - 40}" height="{row_h}" rx="6" fill="#f8fafc"/>')
        lines.append(f'  <text x="28" y="{y0 + 29}" class="label">{escape(lbl)}</text>')

        ow = max(2.0, x_pos(old_m) - left)
        nw = max(2.0, x_pos(new_m) - left)
        saved = old_m - new_m
        pct = -saved / old_m * 100.0

        lines.append(f'  <rect x="{left}" y="{y0 + 8}" width="{ow:.1f}" height="13" rx="3" fill="{C_OLD}"/>')
        lines.append(f'  <text x="{left + ow + 7:.1f}" y="{y0 + 18}" class="axis">{old_m:.2f} GiB</text>')

        lines.append(f'  <rect x="{left}" y="{y0 + 26}" width="{nw:.1f}" height="13" rx="3" fill="{C_NEW_MEM}"/>')
        lines.append(
            f'  <text x="{left + nw + 7:.1f}" y="{y0 + 36}" class="val">{new_m:.2f} GiB '
            f'<tspan class="delta-pos">({pct:.1f}%, -{saved:.2f} GiB)</tspan></text>'
        )

    lines.append(
        f'  <text x="28" y="{height - 14}" class="foot">'
        'Peak savings reach -150.78 GiB (-68.7%) on Qwen4 35B at 1M and -128.06 GiB (-71.0%) at 512K.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_model_scaling_chart(
    title: str,
    subtitle: str,
    footnote: str,
    series: list[tuple[str, float, float, float, float, float | None, float | None]],
) -> str:
    """Three-panel horizontal card chart (Prefill, Decode, Peak Memory) across contexts."""
    width = 940
    height = 392
    lines = svg_header(width, height, title)
    lines.append(f'  <text x="28" y="34" class="title">{escape(title)}</text>')
    lines.append(f'  <text x="28" y="54" class="sub">{escape(subtitle)}</text>')

    ly = 76
    lines.append(f'  <rect x="28" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_OLD}"/>')
    lines.append(f'  <text x="45" y="{ly}" class="legend">Old (Stock + native _ext)</text>')
    lines.append(f'  <rect x="235" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_NEW}"/>')
    lines.append(f'  <text x="252" y="{ly}" class="legend">New (0MLX Prefill/Decode)</text>')
    lines.append(f'  <rect x="460" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_NEW_MEM}"/>')
    lines.append(f'  <text x="477" y="{ly}" class="legend">New (0MLX Peak Memory, lower better)</text>')

    panel_w = 282
    gap = 19
    panels = [
        ("Prefill (tok/s)", "prefill", C_NEW, 28),
        ("Decode (tok/s)", "decode", C_NEW, 28 + panel_w + gap),
        ("Peak Memory (GiB)", "mem", C_NEW_MEM, 28 + 2 * (panel_w + gap)),
    ]
    panel_top = 112
    panel_h = 200

    for ptitle, kind, new_col, px in panels:
        lines.append(
            f'  <rect x="{px}" y="{panel_top - 16}" width="{panel_w}" height="{panel_h + 48}" '
            f'rx="8" fill="#f8fafc" stroke="{C_BORDER}" stroke-width="1"/>'
        )
        lines.append(f'  <text x="{px + 12}" y="{panel_top + 2}" class="label">{escape(ptitle)}</text>')

        pts = []
        for row in series:
            lbl = row[0]
            if kind == "prefill":
                pts.append((lbl, row[1], row[2]))
            elif kind == "decode":
                pts.append((lbl, row[3], row[4]))
            else:
                if row[5] is not None and row[6] is not None:
                    pts.append((lbl, row[5], row[6]))

        max_v = max(max(a, b) for _, a, b in pts) * 1.22
        inner_x = px + 12
        inner_w = panel_w - 24
        bar_top = panel_top + 24
        bar_h_avail = panel_h - 32
        slot_w = inner_w / len(pts)

        lines.append(
            f'  <line x1="{inner_x}" y1="{bar_top + bar_h_avail}" '
            f'x2="{inner_x + inner_w}" y2="{bar_top + bar_h_avail}" stroke="#cbd5e1" stroke-width="1"/>'
        )

        for idx, (lbl, ov, nv) in enumerate(pts):
            cx = inner_x + idx * slot_w + slot_w / 2.0
            bw = min(18.0, slot_w * 0.34)
            oh = ov / max_v * bar_h_avail
            nh = nv / max_v * bar_h_avail

            ox = cx - bw - 2
            nx = cx + 2
            oy = bar_top + bar_h_avail - oh
            ny = bar_top + bar_h_avail - nh

            lines.append(f'  <rect x="{ox:.1f}" y="{oy:.1f}" width="{bw:.1f}" height="{oh:.1f}" rx="2" fill="{C_OLD}"/>')
            lines.append(f'  <rect x="{nx:.1f}" y="{ny:.1f}" width="{bw:.1f}" height="{nh:.1f}" rx="2" fill="{new_col}"/>')

            d_txt = fmt_pct(ov, nv)
            if kind == "mem":
                cls = "delta-pos" if nv < ov else "delta-neg"
            else:
                cls = "delta-pos" if nv >= ov else "delta-neg"
            top_y = min(oy, ny) - 6
            lines.append(f'  <text x="{cx:.1f}" y="{top_y:.1f}" text-anchor="middle" class="{cls}">{d_txt}</text>')
            lines.append(
                f'  <text x="{cx:.1f}" y="{bar_top + bar_h_avail + 16}" text-anchor="middle" class="axis">{escape(lbl)}</text>'
            )

    lines.append(f'  <text x="28" y="{height - 14}" class="foot">{escape(footnote)}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    charts = {
        "overview-indexed-delta.svg": build_overview_indexed(),
        "prefill-16k-old-vs-new.svg": build_grouped_bar_16k(
            "16K Prefill Throughput (tok/s): Old vs New",
            "Higher is better · Cold prefill, greedy (temperature=0), Apple M5 Ultra (512 GB, macOS 27.2)",
            "tok/s",
            "prefill",
        ),
        "decode-16k-old-vs-new.svg": build_grouped_bar_16k(
            "16K Decode Throughput (tok/s): Old vs New",
            "Higher is better · Decode window only, greedy (temperature=0), Apple M5 Ultra (512 GB, macOS 27.2)",
            "tok/s",
            "decode",
        ),
        "long-context-memory-savings.svg": build_long_context_memory(),
        "model-qwen4-35b-a3b.svg": build_model_scaling_chart(
            "Qwen4 35B A3B (oQ4e-mtp): Context Scaling 16K to 1M",
            "Old (Stock oMLX + native _ext) vs New (0MLX on Quicksilver) across 16K untuned/tuned, 256K, 512K, and 1M",
            "Apple M5 Ultra (512 GB, macOS 27.2), cold prefill, greedy. 16K* marks the untuned baseline before decode-order tuning.",
            QWEN4_SERIES,
        ),
        "model-inkling-2-mini.svg": build_model_scaling_chart(
            "Inkling 2 Mini (MLX-8bit): Context Scaling 16K to 1M",
            "Old (Stock oMLX + native _ext) vs New (0MLX on Quicksilver) across 16K, 64K, 256K, 512K, and 1M",
            "Apple M5 Ultra (512 GB, macOS 27.2), cold prefill, greedy. 16K decode shown pre-tuning (-0.9%); tuned 16K decode reaches +1.3%.",
            INKLING_SERIES,
        ),
    }
    for name, content in charts.items():
        path = OUT_DIR / name
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
