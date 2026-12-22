"""Build the results table (results/summary.md) and figure (media/results.png) from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path("results")
BLUE = "#257de0"
GRAY = "#9aa3ad"
DARK = "#191919"
MID = "#666666"

MODES = [
    ("primary", "Trust the encoder"),
    ("backup", "Always backup"),
    ("threshold", "Residual threshold"),
    ("lightgbm", "LightGBM"),
    ("random_forest", "Random forest"),
    ("logistic", "Logistic regression"),
    ("tabpfn", "TabPFN (Tabby Senses)"),
    ("oracle", "Oracle (instant swap)"),
]
DETECTORS = [("threshold", "Residual threshold"), ("random_forest", "Random forest"), ("lightgbm", "LightGBM"),
             ("tabpfn", "TabPFN")]
CHART_SKIP = {"logistic"}  # in the tables; too weak to read on the charts


def load(mode: str, scenario: str) -> dict | None:
    suffix = "" if scenario == "mixed" else f"-{scenario}"
    p = R / f"closed_loop_{mode}{suffix}.json"
    return json.loads(p.read_text()) if p.exists() else None


def table(scenario: str) -> str:
    lines = [
        "| Controller | Mean error (mm) | Within 1 mm | Within 10 mm | Off by >50 mm | Faults caught | Median catch (s) | Wrong swaps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, label in MODES:
        d = load(mode, scenario)
        if d is None:
            continue
        s = d["summary"]
        caught = f"{s['faults_caught']}/{s['faults']}" if mode not in ("primary", "backup") else "-"
        delay = s["median_delay_s"] if mode not in ("primary", "backup", "oracle") and s["median_delay_s"] is not None else "-"
        wrong = s["false_switches_total"] if mode not in ("backup",) else "all joints"
        name = f"**{label}**" if mode == "tabpfn" else label
        lines.append(
            f"| {name} | {s['mean_err_mm']:.2f} | {s['fine_pct']:.1f}% | {s['slot_pct']:.1f}% | "
            f"{s['crash_count']} | {caught} | {delay} | {wrong} |"
        )
    return "\n".join(lines)


def delays(mode: str, scenario: str) -> np.ndarray:
    d = load(mode, scenario)
    return np.array([e["delay_s"] for e in d["episodes_detail"] if e["delay_s"] is not None])


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MID, labelsize=10)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def strip(ax, scenario: str, title: str):
    rng = np.random.default_rng(0)
    for row, (mode, label) in enumerate(DETECTORS):
        if load(mode, scenario) is None:
            continue
        x = delays(mode, scenario)
        y = row + rng.uniform(-0.18, 0.18, len(x))
        col = BLUE if mode == "tabpfn" else GRAY
        ax.scatter(x, y, s=34, color=col, alpha=0.75, edgecolor="white", linewidth=0.8, zorder=3)
        med = float(np.median(x))
        ax.plot([med, med], [row - 0.32, row + 0.32], color=DARK, linewidth=2.2, zorder=4)
        ax.text(med, row + 0.38, f"median {med:.2f} s", ha="center", va="bottom", fontsize=9.5, color=DARK)
    ax.set_yticks(range(len(DETECTORS)), [lab for _, lab in DETECTORS])
    ax.set_ylim(-0.6, len(DETECTORS) - 0.1)
    ax.set_xlim(left=0)
    ax.set_xlabel("seconds from fault start until that joint runs on its backup", color=MID, fontsize=10)
    ax.set_title(title, loc="left", fontsize=12.5, color=DARK, fontweight="bold")
    style(ax)


def fine_bars(ax, scenario: str, title: str):
    labels, vals, crashes, cols = [], [], [], []
    for mode, label in MODES:
        d = load(mode, scenario)
        if d is None or mode in CHART_SKIP:
            continue
        labels.append(label)
        vals.append(d["summary"]["fine_pct"])
        crashes.append(d["summary"]["crash_count"])
        cols.append(BLUE if mode == "tabpfn" else GRAY)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=cols, height=0.55, zorder=3)
    for yi, v, c in zip(y, vals, crashes):
        note = f"{v:.0f}%" + (f"   {c} parcels off by >5 cm" if c else "")
        ax.text(v + 1.5, yi, note, va="center", fontsize=9.5, color=DARK)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("parcels placed within 1 mm of the mark", color=MID, fontsize=10)
    ax.set_title(title, loc="left", fontsize=12.5, color=DARK, fontweight="bold")
    style(ax)


def few_shot(path: Path = R / "sample_efficiency.json") -> str | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    series = {"tabpfn": ("TabPFN", "#257de0"), "lightgbm": ("LightGBM", "#f47230"),
              "threshold": ("Residual threshold", "#00b894"), "random_forest": ("Random forest", "#f2a600")}
    table_only = {"logistic": "Logistic regression"}
    rows = d["results"]
    sizes = sorted({r["context"] for r in rows})
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    cols = list(series) + [k for k in table_only if any(r["detector"] == k for r in rows)]
    names = {**{k: v[0] for k, v in series.items()}, **table_only}
    table_lines = ["| Logged rows | " + " | ".join(names[k] for k in cols) + " |",
                   "|---:|" + "---:|" * len(cols)]
    means = {}
    for key in table_only:
        if key in cols:
            means[key] = [float(np.mean([r["f1"] for r in rows if r["detector"] == key and r["context"] == n]))
                          for n in sizes]
    for key, (label, col) in series.items():
        m = [float(np.mean([r["f1"] for r in rows if r["detector"] == key and r["context"] == n])) for n in sizes]
        means[key] = m
        ax.plot(sizes, m, color=col, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2, zorder=3, label=label)
    for i, n in enumerate(sizes):
        table_lines.append(f"| {n} | " + " | ".join(f"{means[k][i]:.3f}" for k in cols) + " |")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 1.25)
    ax.set_ylim(0.8, 1.005)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.set_xlabel("labelled sensor rows the detector gets (log scale)", color=MID, fontsize=10)
    ax.set_ylabel("F1 on 3,000 rows from unseen arms", color=MID, fontsize=10)
    ax.set_title("How many logged rows does each detector need?", loc="left", fontsize=12.5,
                 color=DARK, fontweight="bold")
    style(ax)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    fig.tight_layout()
    fig.savefig("media/few_shot.png", dpi=150, facecolor="white")
    print("wrote media/few_shot.png")
    return "\n".join(table_lines)


def main() -> None:
    md = ["# Results", "", "Placement error is the mean distance of the two parcel ends from where they should be, "
          "measured at the end of each 0.6 s hold. 8 parcels per arm.", "",
          "## Mixed faults (40 arms: 31 faulty, 9 healthy; drift, offset, stuck, noise)", "", table("mixed"), "",
          "## Slow creep (30 arms: 22 with a 1-6 mrad/s drift, 8 healthy)", "", table("creep"), ""]
    fs = few_shot()
    if fs:
        md += ["## Few-shot (offline): F1 by number of logged rows, mean of 3 draws", "",
               "Test set: 3,000 rows (900 faulty) from 30 arms the detectors never saw (seed 300).", "", fs, ""]
    Path("results/summary.md").write_text("\n".join(md))
    print("\n".join(md))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    fine_bars(axes[0], "creep", "Slow creep, 30 arms: placement")
    strip(axes[1], "creep", "Slow creep: time to swap the encoder")
    strip(axes[2], "mixed", "Mixed faults, 40 arms: time to swap")
    fig.tight_layout(w_pad=3)
    Path("media").mkdir(exist_ok=True)
    fig.savefig("media/results.png", dpi=150, facecolor="white")
    print("wrote media/results.png")


if __name__ == "__main__":
    main()
