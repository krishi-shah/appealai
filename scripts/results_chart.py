"""Draw docs/images/results.png from reports/results.json (full suite). Run: uv run --with matplotlib python scripts/results_chart.py"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
full = json.loads((ROOT / "reports/results.json").read_text(encoding="utf-8"))["full"]
ROWS = [
    ("citation_validity", "Citation validity", "higher is better"),
    ("unsupported_claim_rate", "Unsupported claims", "lower is better"),
    ("first_draft_pass_rate", "Verified on first draft", "higher is better"),
    ("verifier_pass_rate", "Verified after one redraft", "higher is better"),
]
SYSTEMS = [
    ("base_rag", "Base Qwen2.5-1.5B", "#9c9c9c", 0.16),
    ("sft_rag", "Fine tuned (SFT)", "#257de0", -0.16),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
for i, (key, _, _) in enumerate(ROWS):
    for sys_key, _, color, dy in SYSTEMS:
        m = full[sys_key]["metrics"][key]
        y = i + dy
        lo, hi = m["ci"]
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([m["value"]], [y], s=90, color=color, edgecolor="white", linewidth=2, zorder=3)
        ax.text(hi + 0.015, y, f"{m['value']:.2f}", va="center", ha="left", color=TEXT, fontsize=10)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([f"{label}\n" for _, label, _ in ROWS], color=TEXT)
for i, (_, _, hint) in enumerate(ROWS):
    ax.text(
        -0.02,
        i + 0.22,
        hint,
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        color=MUTED,
        fontsize=9,
    )
ax.invert_yaxis()
ax.set_xlim(-0.02, 1.02)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.xaxis.grid(True, color=GRID, lw=1)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="both", length=0, colors=MUTED)
ax.tick_params(axis="y", colors=TEXT)
handles = [
    plt.Line2D([], [], marker="o", color=c, lw=2, markersize=8, markeredgecolor="white")
    for _, _, c, _ in SYSTEMS
]
ax.legend(
    handles,
    [n for _, n, _, _ in SYSTEMS],
    loc="lower center",
    bbox_to_anchor=(0.4, 1.0),
    ncol=2,
    frameon=False,
    labelcolor=TEXT,
)
n = full["sft_rag"]["metrics"]["n_cases"]
fig.text(
    0.01,
    0.01,
    f"{n} frozen test cases (2023 or later), 95% bootstrap intervals. Source: reports/results.json, written by evals/run_eval.py.",
    color=MUTED,
    fontsize=8.5,
)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(ROOT / "docs/images/results.png", facecolor="white")
