"""Accuracy vs synapses for pruned networks, with the constructive and logistic references.

Reads result.json; writes accuracy_vs_synapses.png next to it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SERIES = {32: "#2a78d6", 64: "#eb6834", 128: "#1baf7a"}
INK, MUTED, GRID, SURFACE = "#1a1a19", "#52514e", "#e6e5e0", "#fcfcfb"

payload = json.loads((HERE / "result.json").read_text(encoding="utf-8"))
points = payload["points"]
local, logistic = payload["verdicts"]["local_rule"], payload["verdicts"]["logistic"]
pixels = payload["logistic_binary_pixels"]["accuracy_mean"]

plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "font.size": 10})
figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE)
for axis, (low, high), title in zip(
    axes, ((40, 100), (86, 96.5)), ("完整範圍", "放大：86–96.5%")
):
    axis.set_facecolor(SURFACE)
    for width, color in SERIES.items():
        group = sorted((p for p in points if p["width"] == width), key=lambda p: p["synapses_mean"])
        axis.errorbar(
            [p["synapses_mean"] for p in group],
            [100 * p["accuracy_mean"] for p in group],
            yerr=[100 * p["accuracy_std"] for p in group],
            color=color, marker="o", markersize=5, linewidth=2, capsize=2,
            label=f"剪枝：隱藏層寬度 {width}",
        )
    axis.scatter(local["constructive_synapses"], 100 * local["constructive_accuracy_mean"], marker="*", s=190,
                 color=INK, zorder=5, label="建構式 288 特徵＋局部規則")
    axis.scatter(logistic["constructive_synapses"], 100 * logistic["constructive_accuracy_mean"], marker="D", s=62,
                 color=INK, zorder=5, label="建構式 288 特徵＋邏輯回歸")
    axis.scatter(640, 100 * pixels, marker="s", s=62, facecolor=SURFACE, edgecolor=INK, linewidth=1.5, zorder=5,
                 label="內標：二值化像素邏輯回歸")
    axis.set_xscale("log")
    axis.set_ylim(low, high)
    axis.set_xlabel("突觸數（引擎網路，對數軸）", color=MUTED)
    axis.set_ylabel("測試準確率（%）", color=MUTED)
    axis.set_title(title, color=INK, loc="left")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
axes[0].legend(frameon=False, loc="lower right", fontsize=9)
figure.suptitle("load_digits：準確率 vs 突觸數（5 seeds，誤差棒為標準差，所有 tick 數皆為 3）", color=INK, x=0.01, ha="left")
figure.tight_layout()
figure.savefig(HERE / "accuracy_vs_synapses.png", dpi=160, facecolor=SURFACE)
