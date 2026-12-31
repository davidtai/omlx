#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic SVG comparison charts from docs/benchmarks/data.json.

Single source of truth: every chart reads `docs/benchmarks/data.json` directly.
Run with `--check` to verify the committed SVGs match `data.json`.

Usage:
    python3 docs/benchmarks/generate_charts.py
    python3 docs/benchmarks/generate_charts.py --check
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.json"
OUT_DIR = BASE_DIR / "charts"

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


def overview_rows(data: dict) -> list[dict]:
    """Build 16K overview rows (interleaved 16K/1024 A/B + Inkling 16K sweep explicitly labeled)."""
    rows = list(data["abba_16k_1024"])
    for sw in data["sweeps"]:
        if sw["slug"] == "inkling-2-mini" and sw["context"] == "16K":
            sub = (
                "MLX-8bit · 16K sweep (out: n/r)"
                if sw["out_tokens"] == "n/r"
                else f"MLX-8bit · 16K / {sw['out_tokens']} out"
            )
            rows.append(
                {
                    "name": "Inkling 2 Mini (16K sweep)",
                    "subtitle": sub,
                    "slug": sw["slug"],
                    "tuned": False,
                    "old": sw["old"],
                    "new": sw["new"],
                }
            )
    return rows


def build_overview_indexed(data: dict) -> str:
    """Indexed overview chart: Old (Stock+native) = 100 for 16K Prefill, Decode, and Peak Memory."""
    rows = overview_rows(data)
    width = 940
    row_h = 56
    top = 108
    bottom = 58
    left = 215
    right = 235
    height = top + len(rows) * row_h + bottom
    plot_w = width - left - right

    x_min, x_max = 80.0, 125.0

    def x_pos(val: float) -> float:
        clamped = max(x_min, min(x_max, val))
        return left + (clamped - x_min) / (x_max - x_min) * plot_w

    lines = svg_header(width, height, "Old vs New 16K Indexed Comparison (Stock oMLX = 100)")
    lines.append('  <text x="28" y="34" class="title">Old vs New 16K Indexed Comparison (Stock oMLX + Native _ext = 100)</text>')
    lines.append(
        '  <text x="28" y="54" class="sub">'
        f'{escape(data["hardware"])} · Prefill &amp; Decode: &gt;100 faster · '
        'Peak Memory (phys_footprint): &lt;100 less RAM</text>'
    )

    ly = 78
    legend_items = [
        (28, C_NEW, "Prefill (>100 faster)"),
        (190, C_NEW_DEC, "Decode (>100 faster)"),
        (360, C_NEW_MEM, "16K Peak Memory (<100 less RAM)"),
        (600, C_UNTUNED, "Untuned / Pre-port"),
    ]
    for lx, col, txt in legend_items:
        lines.append(f'  <rect x="{lx}" y="{ly - 9}" width="12" height="10" rx="2" fill="{col}"/>')
        lines.append(f'  <text x="{lx + 17}" y="{ly}" class="legend">{escape(txt)}</text>')

    col_x = width - right + 22
    lines.append(f'  <text x="{col_x}" y="{top - 12}" class="axis">16K Indexed (Old = 100)</text>')

    for tick in (80, 90, 100, 110, 120):
        tx = x_pos(tick)
        is_base = tick == 100
        stroke = "#334155" if is_base else C_GRID
        sw = "1.6" if is_base else "1"
        dash = ' stroke-dasharray="4,3"' if is_base else ""
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{top - 8}" x2="{tx:.1f}" '
            f'y2="{top + len(rows) * row_h}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        lbl = "100 (Old)" if is_base else str(tick)
        lines.append(
            f'  <text x="{tx:.1f}" y="{top + len(rows) * row_h + 18}" text-anchor="middle" class="axis">{lbl}</text>'
        )

    base_x = x_pos(100.0)
    for i, m in enumerate(rows):
        y0 = top + i * row_h
        if i % 2 == 1:
            lines.append(f'  <rect x="20" y="{y0}" width="{width - 40}" height="{row_h}" rx="6" fill="#f8fafc"/>')
        lines.append(f'  <text x="28" y="{y0 + 23}" class="label">{escape(m["name"])}</text>')
        lines.append(f'  <text x="28" y="{y0 + 39}" class="label-sub">{escape(m["subtitle"])}</text>')

        old, new = m["old"], m["new"]
        pref_idx = new["prefill"] / old["prefill"] * 100.0
        dec_idx = new["decode"] / old["decode"] * 100.0
        mem_idx = new["peak_gib"] / old["peak_gib"] * 100.0

        bars = [
            (pref_idx, y0 + 8, C_NEW if m["tuned"] else C_UNTUNED, fmt_pct(old["prefill"], new["prefill"]), "Prefill"),
            (dec_idx, y0 + 23, C_NEW_DEC if m["tuned"] else "#f59e0b", fmt_pct(old["decode"], new["decode"]), "Decode"),
            (mem_idx, y0 + 38, C_NEW_MEM, fmt_pct(old["peak_gib"], new["peak_gib"]), "Memory"),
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
        'Every bar uses same-context 16K Old vs New pairs only. '
        '*DeepSeek-V4.1-Flash shown pre-PR #4 packed_sparse_attention port.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_grouped_bar_16k(
    data: dict,
    title: str,
    subtitle: str,
    unit: str,
    metric: str,
) -> str:
    """Horizontal grouped Old vs New bar chart for 16K prefill or decode."""
    rows = overview_rows(data)
    width = 940
    row_h = 54
    top = 96
    bottom = 56
    left = 215
    right = 205
    height = top + len(rows) * row_h + bottom
    plot_w = width - left - right

    vals = [r["old"][metric] for r in rows] + [r["new"][metric] for r in rows]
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
            f'y2="{top + len(rows) * row_h}" stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{top + len(rows) * row_h + 18}" text-anchor="middle" class="axis">{int(tv):,}</text>'
        )

    for i, m in enumerate(rows):
        y0 = top + i * row_h
        if i % 2 == 1:
            lines.append(f'  <rect x="20" y="{y0}" width="{width - 40}" height="{row_h}" rx="6" fill="#f8fafc"/>')
        lines.append(f'  <text x="28" y="{y0 + 22}" class="label">{escape(m["name"])}</text>')
        lines.append(f'  <text x="28" y="{y0 + 38}" class="label-sub">{escape(m["subtitle"])}</text>')

        old_v = m["old"][metric]
        new_v = m["new"][metric]
        fmt = (lambda v: f"{v:,.1f}") if metric == "prefill" else (lambda v: f"{v:,.2f}")

        ow = max(2.0, x_pos(old_v) - left)
        nw = max(2.0, x_pos(new_v) - left)
        new_col = C_NEW if m["tuned"] else C_UNTUNED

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
        f'{escape(data["hardware"])}, cold prefill, greedy. '
        'Untuned models show faster prefill and less memory with slightly slower decode.</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_long_context_memory(data: dict) -> str:
    """Horizontal grouped Old vs New peak memory (phys_footprint GiB) at 64K-1M context."""
    rows = [sw for sw in data["sweeps"] if sw["context"] != "16K"]
    width = 940
    row_h = 50
    top = 96
    bottom = 54
    left = 215
    right = 195
    height = top + len(rows) * row_h + bottom
    plot_w = width - left - right
    max_m = max(max(sw["old"]["peak_gib"], sw["new"]["peak_gib"]) for sw in rows)
    step = 60 if max_m > 240.0 else 40
    x_max = float(((int(max_m) // step) + 1) * step)

    def x_pos(v: float) -> float:
        return left + (v / x_max) * plot_w

    lines = svg_header(width, height, "Long-Context Peak Memory (phys_footprint GiB): Old vs New")
    lines.append('  <text x="28" y="34" class="title">Long-Context Peak Memory Footprint (64K to 1M Context, GiB)</text>')
    lines.append(
        '  <text x="28" y="54" class="sub">'
        'Lower is better · Both arms measured via /usr/bin/time -l peak memory footprint (phys_footprint, bytes / 1024^3)</text>'
    )

    ly = 76
    lines.append(f'  <rect x="28" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_OLD}"/>')
    lines.append(f'  <text x="45" y="{ly}" class="legend">Old: Stock oMLX + Apple MLX 0.33.0 + native _ext</text>')
    lines.append(f'  <rect x="370" y="{ly - 9}" width="12" height="10" rx="2" fill="{C_NEW_MEM}"/>')
    lines.append(f'  <text x="387" y="{ly}" class="legend">New: 0MLX on Quicksilver (16 GiB bounded MemPool)</text>')

    for tick in range(0, int(x_max) + 1, step):
        tx = x_pos(tick)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{top - 6}" x2="{tx:.1f}" '
            f'y2="{top + len(rows) * row_h}" stroke="{C_GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{top + len(rows) * row_h + 18}" text-anchor="middle" class="axis">{tick} GiB</text>'
        )

    for i, sw in enumerate(rows):
        y0 = top + i * row_h
        if i % 2 == 1:
            lines.append(f'  <rect x="20" y="{y0}" width="{width - 40}" height="{row_h}" rx="6" fill="#f8fafc"/>')
        lbl = f'{sw["model"]} · {sw["context"]}'
        out_lbl = "out: n/r" if sw["out_tokens"] == "n/r" else f'out: {sw["out_tokens"]} tok'
        lines.append(f'  <text x="28" y="{y0 + 22}" class="label">{escape(lbl)}</text>')
        lines.append(f'  <text x="28" y="{y0 + 37}" class="label-sub">{escape(out_lbl)}</text>')

        old_m = sw["old"]["peak_gib"]
        new_m = sw["new"]["peak_gib"]
        ow = max(2.0, x_pos(old_m) - left)
        nw = max(2.0, x_pos(new_m) - left)
        delta_gib = new_m - old_m
        pct = delta_gib / old_m * 100.0
        sign = "+" if delta_gib > 0 else ""
        cls = "delta-pos" if delta_gib < 0 else ("delta-neg" if delta_gib > 0 else "delta-neu")

        lines.append(f'  <rect x="{left}" y="{y0 + 8}" width="{ow:.1f}" height="13" rx="3" fill="{C_OLD}"/>')
        lines.append(f'  <text x="{left + ow + 7:.1f}" y="{y0 + 18}" class="axis">{old_m:.2f} GiB</text>')

        lines.append(f'  <rect x="{left}" y="{y0 + 26}" width="{nw:.1f}" height="13" rx="3" fill="{C_NEW_MEM}"/>')
        lines.append(
            f'  <text x="{left + nw + 7:.1f}" y="{y0 + 36}" class="val">{new_m:.2f} GiB '
            f'<tspan class="{cls}">({sign}{pct:.1f}%, {sign}{delta_gib:.2f} GiB)</tspan></text>'
        )

    lines.append(
        f'  <text x="28" y="{height - 14}" class="foot">'
        'Stock MLX retains large Metal buffer caches on 512 GB Macs; Quicksilver MemPool caps pool slabs at 16 GiB (src/pool.zig).</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_model_scaling_chart(
    title: str,
    subtitle: str,
    footnote: str,
    series: list[tuple[str, float, float, float, float, float, float]],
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
            bw = min(20.0, slot_w * 0.34)
            oh = ov / max_v * bar_h_avail
            nh = nv / max_v * bar_h_avail

            ox = cx - bw - 2
            nx = cx + 2
            oy = bar_top + bar_h_avail - oh
            ny = bar_top + bar_h_avail - nh

            lines.append(f'  <rect x="{ox:.1f}" y="{oy:.1f}" width="{bw:.1f}" height="{oh:.1f}" rx="2" fill="{C_OLD}"/>')
            lines.append(f'  <rect x="{nx:.1f}" y="{ny:.1f}" width="{bw:.1f}" height="{nh:.1f}" rx="2" fill="{new_col}"/>')

            d_txt = fmt_pct(ov, nv)
            cls = ("delta-pos" if nv < ov else "delta-neg") if kind == "mem" else ("delta-pos" if nv >= ov else "delta-neg")
            top_y = min(oy, ny) - 6
            lines.append(f'  <text x="{cx:.1f}" y="{top_y:.1f}" text-anchor="middle" class="{cls}">{d_txt}</text>')
            lines.append(
                f'  <text x="{cx:.1f}" y="{bar_top + bar_h_avail + 16}" text-anchor="middle" class="axis">{escape(lbl)}</text>'
            )

    lines.append(f'  <text x="28" y="{height - 14}" class="foot">{escape(footnote)}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def render_all(data: dict) -> dict[str, str]:
    qwen4_series = []
    for r in data["abba_16k_1024"]:
        if r["slug"] == "qwen4-35b-a3b":
            lbl = "16K*" if not r["tuned"] else "16K"
            qwen4_series.append(
                (
                    lbl,
                    r["old"]["prefill"],
                    r["new"]["prefill"],
                    r["old"]["decode"],
                    r["new"]["decode"],
                    r["old"]["peak_gib"],
                    r["new"]["peak_gib"],
                )
            )
    for sw in data["sweeps"]:
        if sw["slug"] == "qwen4-35b-a3b":
            qwen4_series.append(
                (
                    sw["context"],
                    sw["old"]["prefill"],
                    sw["new"]["prefill"],
                    sw["old"]["decode"],
                    sw["new"]["decode"],
                    sw["old"]["peak_gib"],
                    sw["new"]["peak_gib"],
                )
            )

    inkling_series = [
        (
            sw["context"],
            sw["old"]["prefill"],
            sw["new"]["prefill"],
            sw["old"]["decode"],
            sw["new"]["decode"],
            sw["old"]["peak_gib"],
            sw["new"]["peak_gib"],
        )
        for sw in data["sweeps"]
        if sw["slug"] == "inkling-2-mini"
    ]

    return {
        "overview-indexed-delta.svg": build_overview_indexed(data),
        "prefill-16k-old-vs-new.svg": build_grouped_bar_16k(
            data,
            "16K Prefill Throughput (tok/s): Old vs New",
            f"Higher is better · Cold prefill, greedy (temperature=0), {data['hardware']}",
            "tok/s",
            "prefill",
        ),
        "decode-16k-old-vs-new.svg": build_grouped_bar_16k(
            data,
            "16K Decode Throughput (tok/s): Old vs New",
            f"Higher is better · Decode window only, greedy (temperature=0), {data['hardware']}",
            "tok/s",
            "decode",
        ),
        "long-context-memory-savings.svg": build_long_context_memory(data),
        "model-qwen4-35b-a3b.svg": build_model_scaling_chart(
            "Qwen4 35B A3B (oQ4e-mtp): Context Scaling 16K to 1M",
            "Old (stock MLX 0.33.0 + native _ext) vs New (0MLX as installed by qpk / Quicksilver) across 16K, 16K* untuned, 64K, 256K, 512K, and 1M",
            f"{data['hardware']}, cold prefill, greedy. 16K/64K use the shipped mlx-0.33.0+quicksilver.1 wheel; 16K* is the untuned baseline.",
            qwen4_series,
        ),
        "model-inkling-2-mini.svg": build_model_scaling_chart(
            "Inkling 2 Mini (MLX-8bit): Context Scaling 16K to 1M",
            "Old (Stock oMLX + native _ext) vs New (0MLX on Quicksilver) across 16K, 64K, 256K, 512K, and 1M sweeps",
            f"{data['hardware']}, cold prefill, greedy. 16K sweep is pre-decode-tuning (-0.9%); 64K/256K tuned (+2.4%/+0.7%); 512K/1M untuned tail (-0.6%/-0.7%).",
            inkling_series,
        ),
    }


def verify_markdown_matches_data(data: dict) -> list[str]:
    """Verify every Old/New prefill, decode, and peak_gib value in data.json appears in
    docs/benchmarks/README.md, root README.md (for 16K/1024 rows), and each model's
    dedicated docs/benchmarks/models/<slug>.md page."""
    repo_root = BASE_DIR.parents[1]
    bench_readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")
    root_readme = (repo_root / "README.md").read_text(encoding="utf-8")
    model_cache: dict[str, str] = {}
    missing: list[str] = []

    def model_text(slug: str) -> str:
        if slug not in model_cache:
            model_cache[slug] = (BASE_DIR / "models" / f"{slug}.md").read_text(encoding="utf-8")
        return model_cache[slug]

    def check_val(doc_name: str, text: str, label: str, val: float, decimals: int) -> None:
        s1 = f"{val:,.{decimals}f}"
        s2 = f"{val:.{decimals}f}"
        s3 = f"{int(val):,}" if val == int(val) else s1
        if s1 not in text and s2 not in text and s3 not in text:
            missing.append(f"{doc_name} ({label}): expected {s1}")

    for r in data["abba_16k_1024"]:
        m_txt = model_text(r["slug"])
        for side in ("old", "new"):
            p_dec = 1
            d_dec = 2 if r[side]["decode"] != round(r[side]["decode"], 1) else 1
            m_dec = 2 if r[side]["peak_gib"] != round(r[side]["peak_gib"], 1) else 1
            for doc_name, txt in (
                ("docs/benchmarks/README.md", bench_readme),
                ("README.md", root_readme),
                (f"docs/benchmarks/models/{r['slug']}.md", m_txt),
            ):
                check_val(doc_name, txt, f"{r['name']} {side} prefill", r[side]["prefill"], p_dec)
                check_val(doc_name, txt, f"{r['name']} {side} decode", r[side]["decode"], d_dec)
                check_val(doc_name, txt, f"{r['name']} {side} peak_gib", r[side]["peak_gib"], m_dec)

    for sw in data["sweeps"]:
        m_txt = model_text(sw["slug"])
        for side in ("old", "new"):
            for doc_name, txt in (
                ("docs/benchmarks/README.md", bench_readme),
                (f"docs/benchmarks/models/{sw['slug']}.md", m_txt),
            ):
                check_val(doc_name, txt, f"{sw['model']} {sw['context']} {side} prefill", sw[side]["prefill"], 1)
                check_val(doc_name, txt, f"{sw['model']} {sw['context']} {side} decode", sw[side]["decode"], 2)
                check_val(doc_name, txt, f"{sw['model']} {sw['context']} {side} peak_gib", sw[side]["peak_gib"], 2)
    return missing


def main() -> int:
    check_mode = "--check" in sys.argv[1:]
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    charts = render_all(data)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    drifted = []
    for name, content in charts.items():
        path = OUT_DIR / name
        if check_mode:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                drifted.append(name)
        else:
            path.write_text(content, encoding="utf-8")
            print(f"wrote {path} ({len(content):,} bytes)")
    if check_mode:
        md_missing = verify_markdown_matches_data(data)
        if drifted:
            sys.stderr.write(f"SVG drift detected vs data.json: {', '.join(drifted)}\n")
            return 1
        if md_missing:
            sys.stderr.write("Markdown drift detected vs data.json:\n  " + "\n  ".join(md_missing) + "\n")
            return 1
        print(f"OK: all {len(charts)} SVGs and docs/benchmarks/README.md match data.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
