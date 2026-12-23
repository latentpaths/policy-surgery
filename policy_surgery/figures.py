"""Rebuild compact article figures from the retained episode measurements."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#292d25"
MUTED = "#706d60"
GREEN = "#284d3c"
RED = "#864b46"

BG = "#f2eddf"


def save(fig, out, name):
    for ext in ("png", "svg"):
        path = out / f"{name}.{ext}"
        fig.savefig(path, dpi=220, facecolor=BG)
        if ext == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
            )
    plt.close(fig)


def figures(output):
    from .io import ROOT

    rows = [
        r
        for r in json.loads(
            (ROOT / "results/control-objective-comparison-gate-v1/evaluation.json").read_text()
        )["runs"]
        if r["accepted"]
    ]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "svg.fonttype": "none",
        }
    )
    labels = [
        ("Crosswind", "Success / 0"),
        ("Crosswind", "Return / 1"),
        ("Crosswind", "Return / 2"),
        ("Reduced thrust", "Success / 1"),
    ]
    fig = plt.figure(figsize=(10, 3.45), facecolor=BG)
    for x, label in [
        (0.035, "Dynamics"),
        (0.265, "Objective / seed"),
        (0.51, "Landings"),
        (0.745, "Gain (pp)"),
    ]:
        fig.text(x, 0.87, label, fontsize=12, color=MUTED, style="italic")
    ax = fig.add_axes([0.67, 0.16, 0.29, 0.63], facecolor=BG)
    ax.set_xlim(-2, 12)
    ax.set_ylim(-0.55, 3.55)
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=(0, (2, 3)))
    ax.set_yticks([])
    ax.set_xticks([0, 5, 10], ["0", "+5", "+10 pp"])
    ax.tick_params(axis="x", labelsize=9, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, (r, (condition, objective)) in enumerate(zip(rows, labels, strict=True)):
        y = 3 - i
        fy = 0.16 + (y + 0.55) / 4.1 * 0.63
        a = sum(e["goal_success"] for e in r["original"]["per_episode"])
        b = sum(e["goal_success"] for e in r["deployed"]["per_episode"])

        gain = r["goal_difference"]["gain"] * 100
        lo, hi = [v * 100 for v in r["goal_difference"]["interval"]]
        color = GREEN if lo > 0 else MUTED
        for x, value in [(0.035, condition), (0.265, objective)]:
            fig.text(x, fy, value, va="center", fontsize=12)
        fig.text(0.51, fy, f"{a} → {b}", va="center", fontsize=12)
        ax.plot([lo, hi], [y, y], color=color, linewidth=1.7)
        ax.plot([lo, hi], [y, y], "|", color=color, markersize=7)
        ax.plot(gain, y, "o", color=color, markersize=5)
    save(fig, out, "completion-effects")

    r = rows[0]
    a = [e["goal_success"] for e in r["original"]["per_episode"]]
    b = [e["goal_success"] for e in r["deployed"]["per_episode"]]
    gained = sum(not u and v for u, v in zip(a, b, strict=True))
    lost = sum(u and not v for u, v in zip(a, b, strict=True))
    both = sum(u and v for u, v in zip(a, b, strict=True))
    neither = sum(not u and not v for u, v in zip(a, b, strict=True))
    assert gained + lost + both + neither == len(a)
    fig = plt.figure(figsize=(10, 1.85), facecolor=BG)
    # Keep one mark per paired episode. Group by outcome, not seed.
    ax = fig.add_axes([0.035, 0.10, 0.61, 0.80], facecolor=BG)
    colors = [GREEN] * gained + [RED] * lost + [MUTED] * both + ["#d3ccb9"] * neither
    ax.scatter(
        [i // 8 for i in range(len(colors))],
        [7 - i % 8 for i in range(len(colors))],
        c=colors,
        s=43,
        linewidths=0,
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    for i, (number, label, color) in enumerate(
        [
            (gained, "Edited only", GREEN),
            (lost, "Original only", RED),
            (both, "Both landed", MUTED),
            (neither, "Neither landed", "#d3ccb9"),
        ]
    ):
        y = 0.79 - i * 0.195
        fig.text(0.68, y, "●", color=color, va="center", fontsize=13)
        fig.text(0.71, y, label, va="center", fontsize=11)
        fig.text(0.96, y, str(number), ha="right", va="center", fontsize=12)
    save(fig, out, "paired-outcomes")
    return str(out)
