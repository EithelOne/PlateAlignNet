# 第5章 图5.1透视失败案例与稳定性统计、图5.2问题优先级矩阵
"""生成第五部分问题分析图；统计值和案例必须来自输入文件。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_figures.common import (  # noqa: E402
    PALETTE,
    clean_axes,
    configure_style,
    new_figure,
    normalize_rate,
    read_csv,
    read_json,
    require_columns,
    save_figure,
    skip_missing,
    to_float,
)


def image_for_panel(path: Path, size: tuple[int, int] = (720, 360)) -> Image.Image:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    return ImageOps.contain(rgb, size, method=Image.Resampling.LANCZOS)


def figure_5_1_perspective(path: Path, out_dir: Path, dpi: int) -> None:
    payload = read_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("stats"), dict):
        raise ValueError(f"{path} 需要 stats 对象")
    stats = payload["stats"]
    required = ["invalid_denom_rate", "out_of_range_rate", "fallback_rate"]
    missing = [key for key in required if key not in stats]
    if missing:
        raise ValueError(f"stats 缺少：{', '.join(missing)}")
    labels = ["分母无效", "采样越界", "触发回退"]
    values = [normalize_rate(stats[key], key) for key in required]
    cases = payload.get("cases", [])
    if not isinstance(cases, list):
        raise ValueError("cases 应为列表")

    rows = 2 if cases else 1
    fig = new_figure("透视 STN 失败案例与稳定性统计", f"数据来源：{path.name}", (12, 4.6 + 2.8 * (rows - 1)))
    if cases:
        axes = fig.subplots(2, 3, gridspec_kw={"left": 0.07, "right": 0.96, "bottom": 0.08, "top": 0.80, "hspace": 0.38, "wspace": 0.20})
        stat_ax = axes[0, 0]
        case_axes = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
        axes[1, 2].axis("off")
    else:
        stat_ax = fig.add_axes([0.15, 0.18, 0.72, 0.60])
        case_axes = []

    bars = stat_ax.bar(labels, values, color=[PALETTE["orange"], PALETTE["red"], PALETTE["purple"]], width=0.58)
    stat_ax.set_ylabel("样本/采样点比例")
    stat_ax.set_ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
    stat_ax.yaxis.set_major_formatter(lambda value, _: f"{value:.1%}")
    stat_ax.set_title("稳定性统计", fontsize=10)
    clean_axes(stat_ax, "y")
    for bar, value in zip(bars, values):
        stat_ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2%}", ha="center", va="bottom", fontsize=8)

    used_case_axes = 0
    for index, (ax, case) in enumerate(zip(case_axes, cases[:4]), start=1):
        if not isinstance(case, dict) or "image" not in case:
            raise ValueError(f"cases 第 {index} 项需要 image")
        image_path = Path(case["image"])
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        if not image_path.exists():
            raise FileNotFoundError(f"案例图片不存在：{image_path}")
        ax.imshow(image_for_panel(image_path))
        ax.set_title(str(case.get("title", f"失败案例 {index}")), fontsize=8.5)
        ax.axis("off")
        used_case_axes += 1
    for ax in case_axes[used_case_axes:]:
        ax.axis("off")
    save_figure(fig, out_dir / "figure_5_1_perspective_failures.png", dpi)


def figure_5_2_priority_matrix(path: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(path)
    require_columns(rows, ["issue", "impact", "urgency", "priority"], path)
    fig = new_figure("待解决问题优先级矩阵", f"数据来源：{path.name}；影响与紧迫度使用 1-5 级", (10, 7.2))
    ax = fig.add_axes([0.12, 0.13, 0.80, 0.70])
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0.5, 5.5)
    ax.set_xticks(range(1, 6))
    ax.set_yticks(range(1, 6))
    ax.set_xlabel("紧迫度")
    ax.set_ylabel("影响程度")
    ax.axvspan(3.5, 5.5, ymin=0.6, ymax=1.0, color=PALETTE["red_soft"], alpha=0.65)
    ax.axvspan(0.5, 3.5, ymin=0.6, ymax=1.0, color=PALETTE["yellow_soft"], alpha=0.50)
    ax.axvspan(3.5, 5.5, ymin=0.0, ymax=0.6, color=PALETTE["orange_soft"], alpha=0.50)
    ax.axvspan(0.5, 3.5, ymin=0.0, ymax=0.6, color=PALETTE["soft"], alpha=0.85)
    clean_axes(ax, "both")
    priority_colors = {"P0": PALETTE["red"], "P1": PALETTE["orange"], "P2": PALETTE["blue"]}
    offsets: dict[tuple[int, int], int] = {}
    for row in rows:
        impact = to_float(row["impact"], "impact")
        urgency = to_float(row["urgency"], "urgency")
        if not 1 <= impact <= 5 or not 1 <= urgency <= 5:
            raise ValueError("impact 和 urgency 必须在 1-5 之间")
        key = (round(urgency), round(impact))
        offset_index = offsets.get(key, 0)
        offsets[key] = offset_index + 1
        dx = (offset_index % 3 - 1) * 0.10 if offset_index else 0
        dy = (offset_index // 3) * 0.12
        priority = row["priority"].upper()
        color = priority_colors.get(priority, PALETTE["purple"])
        ax.scatter(urgency + dx, impact + dy, s=165, color=color, edgecolor=PALETTE["paper"], linewidth=1.2, zorder=3)
        ax.annotate(
            row["issue"],
            (urgency + dx, impact + dy),
            xytext=(7, 6),
            textcoords="offset points",
            fontsize=7.6,
            color=PALETTE["ink"],
        )
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor="none", markersize=8, label=label)
        for label, color in priority_colors.items()
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="lower right")
    save_figure(fig, out_dir / "figure_5_2_priority_matrix.png", dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成第五部分报告配图")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "report_figures")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--perspective", type=Path, default=ROOT / "outputs" / "report_inputs" / "perspective_failures.json")
    parser.add_argument("--priorities", type=Path, default=ROOT / "outputs" / "report_inputs" / "problem_priorities.csv")
    args = parser.parse_args()
    configure_style()
    if args.perspective.exists():
        figure_5_1_perspective(args.perspective, args.out_dir, args.dpi)
    else:
        skip_missing("图5.1 透视失败图", args.perspective)
    if args.priorities.exists():
        figure_5_2_priority_matrix(args.priorities, args.out_dir, args.dpi)
    else:
        skip_missing("图5.2 优先级矩阵", args.priorities)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
