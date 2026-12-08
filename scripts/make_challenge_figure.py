# 生成 rotate/tilt 挑战子集三模式对比柱状图（报告图 4-2）
"""从 outputs/challenge_eval.json 读取 rotate/tilt 上 off/affine/perspective 的整牌准确率，
生成并排柱状图。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_figures.common import (  # noqa: E402
    PALETTE,
    SERIES,
    clean_axes,
    configure_style,
    new_figure,
    save_figure,
)

MODE_LABELS = {"off": "无矫正", "affine": "仿射 STN", "perspective": "透视 STN"}
SUBSET_TITLES = {"rotate": "rotate 子集（10°~45°）", "tilt": "tilt 子集（10°~60°）"}


def main() -> int:
    parser = argparse.ArgumentParser(description="挑战子集三模式对比图")
    parser.add_argument("--data", type=Path, default=ROOT / "outputs/challenge_eval.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/report_figures/figure_4_2_challenge_compare.png")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    configure_style()
    payload = json.loads(args.data.read_text(encoding="utf-8"))

    fig = new_figure(
        "STN 在倾斜/旋转挑战子集上的收益",
        "三种矫正模式整牌准确率对比；仿射与透视相对无矫正基线的提升均 p<0.0001",
        (12, 5.6),
    )
    axes = fig.subplots(1, 2, gridspec_kw={"left": 0.08, "right": 0.96, "bottom": 0.15, "top": 0.78, "wspace": 0.22})

    for ax, subset in zip(axes, ("rotate", "tilt")):
        rows = payload[subset]["rows"]
        labels = [MODE_LABELS[r["mode"]] for r in rows]
        values = [r["accuracy"] for r in rows]
        bars = ax.bar(labels, values, width=0.58, color=SERIES[: len(values)])
        ax.set_title(SUBSET_TITLES[subset], fontsize=11)
        ax.set_ylabel("整牌准确率")
        ax.set_ylim(0, max(values) * 1.25)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        clean_axes(ax, "y")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1%}",
                    ha="center", va="bottom", fontsize=9, color=PALETTE["ink"])

    save_figure(fig, args.out, args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
