# -*- coding: utf-8 -*-
"""S100 (agent F, F-22) - Shared style of the paper figures (figures/paper/). Library only: importing it has no side
effects besides configuring matplotlib.

  * Width: the manuscript is elsarticle preprint, A4, 2.2 cm margins -> \\linewidth = 16.6 cm = 6.54 in. Every figure
    is drawn at its printed width (FULL = 6.5 in), so the font sizes below are the printed sizes (8-9 pt).
  * Colours: Okabe-Ito palette (colour-blind safe). One colour + one marker per policy, the same in every figure.
  * Names: the names used in the manuscript text, never the internal identifiers of the scripts (no 'EpiR1',
    'Contract', 'Ccal', 'dense_G', ...). Supports: P1...P10 and T$_{B1}$...T$_{B3}$ with a math subscript.
  * Panel letters: (a), (b), ... in bold inside the axes' top-left corner (panel_letter).
  * Output: PDF (vector, TrueType fonts embedded) and PNG at 300 dpi in figures/paper/.
"""
from __future__ import annotations

import ast
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
EVID = SCRIPTS.parent
PAPER = EVID.parent
TABLES = EVID / "tables"
OUT = PAPER / "figures" / "paper"
FULL = 6.5          # in, printed width (\linewidth = 6.54 in)

# ---------------------------------------------------------------- Okabe-Ito
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
INK, INK2, GRID = "#1a1a1a", "#4d4d4d", "#e3e3e3"

# ---------------------------------------------------------------- policies (fixed colour + marker everywhere)
POLICY_ORDER = ["HoldLast", "AoI2", "AoI5", "AoI10", "AoI30", "EpiR1", "EpiR2", "EpiPD", "Bernoulli", "Persistence"]
# the eight policies of the manuscript (round 4): R = 2 is a model check and the persistence filter is reported
# with the Bernoulli existence filter (equivalent within 0.1 points, t_t5_bern_pers_summary.json)
POLICY_ORDER8 = ["HoldLast", "AoI2", "AoI5", "AoI10", "AoI30", "EpiR1", "EpiPD", "Bernoulli"]
POLICY_NAME = {
    "HoldLast": "Hold-last",
    "AoI2": "AoI-timeout (τ = 2 s)", "AoI5": "AoI-timeout (τ = 5 s)",
    "AoI10": "AoI-timeout (τ = 10 s)", "AoI30": "AoI-timeout (τ = 30 s)",
    "EpiR1": "Three-state rule", "EpiR2": "Three-state rule (R = 2)",
    "EpiPD": "Epistemic-PD",
    "Bernoulli": "Existence filter (Bernoulli)", "Persistence": "Persistence filter",
}
POLICY_SHORT = {  # for in-plot annotations where the full name does not fit; same words as the legend
    "HoldLast": "Hold-last", "AoI2": "AoI τ = 2 s", "AoI5": "AoI τ = 5 s", "AoI10": "AoI τ = 10 s",
    "AoI30": "AoI τ = 30 s", "EpiR1": "Three-state rule", "EpiR2": "Three-state R = 2", "EpiPD": "Epistemic-PD",
    "Bernoulli": "Bernoulli", "Persistence": "Persistence",
}
POLICY_STYLE = {   # colour, marker
    "HoldLast": (OI["black"], "s"),
    "AoI2": (OI["orange"], "v"), "AoI5": (OI["orange"], "<"), "AoI10": (OI["orange"], ">"), "AoI30": (OI["orange"], "^"),
    "EpiR1": (OI["blue"], "o"), "EpiR2": (OI["sky"], "D"),
    "EpiPD": (OI["purple"], "h"),
    "Bernoulli": (OI["green"], "P"), "Persistence": (OI["vermillion"], "p"),
}

# ---------------------------------------------------------------- channels and streams
CHANNEL_NAME = {
    "C0": "Lossless", "Lossless": "Lossless",
    "Ccal": "Calibrated GE (p = 0.058, T$_B$ = 2.39 s)",
    "Ctrace_shift": "Trace replay (shifted)", "Trace_shift": "Trace replay (shifted)",
    "C1": "Stress: p = 0.15, T$_B$ = 1.03 s",
    "Cstress": "Worst measured flight", "M_20_1": "Worst measured flight",
}
STREAM_STYLE = {   # colour, marker
    "ref720": (OI["grey"], "s"), "h264": (OI["sky"], "o"), "h265": (OI["blue"], "o"),
    "h264ir": (OI["yellow"], "o"), "h264fec": (OI["orange"], "o"), "twin_B": (OI["black"], "D"),
}
STREAM_NAME = {"ref720": "720p reference, lossless", "h264": "Video H.264", "h265": "Video H.265",
               "h264ir": "Video H.264 + intra refresh", "h264fec": "Video H.264 + FEC",
               "h264_mem1s": "Video H.264, 1 s memory", "h265_mem1s": "Video H.265, 1 s memory",
               "twin_B": "Twin (on-board tracks)"}
LINK_COL, DET_COL = OI["vermillion"], "#BDBDBD"

# ---------------------------------------------------------------- display states (names of Sec. 3.7)
STATE_NAME = {"LIVE": "LIVE", "RET": "OUT_OF_VIEW_RETAINED", "WARN": "IN_VIEW_UNCONFIRMED",
              "PEND": "In view, silence explained by misses (retained)"}
STATE_COL = {"LIVE": OI["green"], "RET": OI["sky"], "WARN": OI["vermillion"], "PEND": OI["purple"]}

# ---------------------------------------------------------------- supports
_SUP = re.compile(r"^T_?B(\d)$")


def support_label(pid: str) -> str:
    """'T_B1' -> 'T$_{B1}$'; 'P3' -> 'P3'."""
    m = _SUP.match(str(pid))
    return f"T$_{{B{m.group(1)}}}$" if m else str(pid)


def flight_label(fid: str) -> str:
    """Flight identifiers as printed in the manuscript (M\\_1\\_LiDAR+RGB etc.)."""
    return str(fid)


# ---------------------------------------------------------------- matplotlib
def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.8, "legend.title_fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.linewidth": 0.7,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.7,
        "ytick.major.width": 0.7, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "mathtext.default": "regular", "legend.frameon": False, "figure.dpi": 100,
    })
    return plt


def panel_letter(ax, letter, x=0.012, y=0.985, **kw):
    """Bold '(a)' inside the top-left corner of the axes, on a white box so it never collides with data."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold", color=INK,
            zorder=20, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), **kw)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("written", OUT / f"{name}.pdf", "and .png")


# ---------------------------------------------------------------- table helpers
def read_csv(name):
    with (TABLES / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


_CI = re.compile(r"^\s*(-?[\d.]+(?:e-?\d+)?)\s*\[\s*(-?[\d.]+(?:e-?\d+)?)\s*,\s*(-?[\d.]+(?:e-?\d+)?)\s*\]\s*$")


def parse_ci(s):
    """'4.60 [4.50, 4.71]' -> (4.60, 4.50, 4.71); a plain number -> (x, nan, nan)."""
    m = _CI.match(str(s))
    if m:
        return tuple(float(v) for v in m.groups())
    return fnum(s), float("nan"), float("nan")


def parse_interval(s):
    """'[-0.942, 0.942]' -> (-0.942, 0.942)."""
    try:
        v = ast.literal_eval(str(s))
        return float(v[0]), float(v[1])
    except Exception:
        return float("nan"), float("nan")


# words that must never appear in a figure (checked by s109 on the PDF text)
FORBIDDEN = ["Ccal", "Ctrace", "Cstress", "dense_G", "denseG", "EpiR", "EpiPD_a", "Contract", "contract", "T_B1", "T_B2",
             "T_B3", "agent", "s84", "s85", "s88", "TimeGE", "as published", "as shipped", "IN_FRUSTUM", "OUT_OF_FOV",
             "nearest", "TRK_", "bPiecewise", "headline", "50 MC", "twin_B", "h264", "h265", "pairW", "clipEW"]
