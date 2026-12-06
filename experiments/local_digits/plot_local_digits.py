"""Test accuracy and fraction of learned parameters per condition.

Reads local_digits_result.json; writes local_digits_accuracy.png next to it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
LOCAL, REFERENCE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#a3a29b", "#1a1a19", "#52514e", "#e6e5e0", "#fcfcfb"
# (condition, label, is a local-rule condition); the learned fraction only means something for a, b and c.
ROWS = [
    ("a_raw", "(a) 邏輯回歸，原始像素", False),
    ("a_binary", "(a) 邏輯回歸，二值化像素", False),
    ("lr_features:random_1000", "隨機 1000 特徵 + 邏輯回歸", False),
    ("b:random_1000", "(b) 隨機 1000 特徵 + 局部規則", True),
    ("lr_features:constructive_288", "建構 288 特徵 + 邏輯回歸", False),
    ("b:constructive_288", "(b) 建構 288 特徵 + 局部規則", True),
    ("lr_features:random_288", "隨機 288 特徵 + 邏輯回歸", False),
    ("b:random_288", "(b) 隨機 288 特徵 + 局部規則", True),
    ("c", "(c) 只用三因子，全網路", True),
]


def main() -> None:
    payload = json.loads((HERE / "local_digits_result.json").read_text(encoding="utf-8"))
    by_name = {item["condition"]: item for item in payload["summary"]}
    assert set(by_name) == {name for name, *_ in ROWS}, set(by_name)
    plt.rcParams.update({"font.family": ["Microsoft JhengHei", "sans-serif"], "font.size": 11})
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"width_ratios": [3, 1.3]}, facecolor=SURFACE
    )
    y = list(range(len(ROWS)))[::-1]
    for row_y, (name, _label, local) in zip(y, ROWS):
        item = by_name[name]
        mean = item["accuracy_mean"] * 100
        left.barh(row_y, mean, height=0.56, color=LOCAL if local else REFERENCE, zorder=3)
        left.errorbar(mean, row_y, xerr=item["accuracy_std"] * 100, color=INK, capsize=3, lw=1, zorder=4)
        left.text(mean + 2.5, row_y, f"{mean:.1f}%", va="center", color=INK)
        if name.startswith("lr_features"):
            continue
        fraction = item["learned_fraction"] * 100
        right.barh(row_y, fraction, height=0.56, color=LOCAL if local else REFERENCE, zorder=3)
        right.text(fraction + 3, row_y, f"{fraction:.0f}%", va="center", color=INK)
    left.axvline(10, color=MUTED, lw=1, ls="--", zorder=2)
    left.text(10.8, len(ROWS) - 0.42, "機率水準 10%", color=MUTED, fontsize=10)
    left.set_yticks(y, [label for _n, label, _l in ROWS], color=INK)
    left.set_xlim(0, 112)
    right.set_xlim(0, 125)
    left.set_xlabel("測試準確率（5 seeds，平均 ± 標準差）", color=MUTED)
    right.set_xlabel("需學習的參數比例", color=MUTED)
    for ax in (left, right):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.legend(
        handles=[Patch(color=LOCAL, label="局部規則"), Patch(color=REFERENCE, label="參照（邏輯回歸）")],
        loc="upper center", ncol=2, frameon=False, labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE / "local_digits_accuracy.png", dpi=200, facecolor=SURFACE)


if __name__ == "__main__":
    main()
