"""生成论文配图：STN 恒等初始化和透视变换回退判定。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from scripts.report_figures.common import PALETTE, arrow, box, configure_style, save_figure


def make_affine_identity_figure(out_path: Path, dpi: int = 300) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

    ax = axes[0]
    ax.set_title("随机初始化", fontsize=16, fontweight="semibold", color=PALETTE["ink"], pad=18)
    ax.add_patch(Rectangle((2, 2.5), 6, 2, fill=False, edgecolor=PALETTE["muted"], linewidth=2, linestyle="--"))
    ax.text(5, 4.7, "输入车牌区域", ha="center", fontsize=14, color=PALETTE["muted"])
    ax.add_patch(Rectangle((3.2, 1.9), 5.2, 1.7, fill=False, edgecolor=PALETTE["orange"], linewidth=2.5))
    ax.text(5.8, 1.45, "平移 / 缩放 / 旋转", ha="center", fontsize=14, color=PALETTE["orange"])
    arrow(ax, (5, 3.5), (5.8, 2.8), color=PALETTE["orange"], linewidth=2)
    ax.text(5, 0.65, "字符边缘可能被裁切，CTC 梯度不稳定", ha="center", fontsize=13, color=PALETTE["ink"])

    ax = axes[1]
    ax.set_title("恒等初始化", fontsize=16, fontweight="semibold", color=PALETTE["ink"], pad=18)
    ax.add_patch(Rectangle((2, 2.5), 6, 2, fill=False, edgecolor=PALETTE["muted"], linewidth=2, linestyle="--"))
    ax.text(5, 4.7, "输入车牌区域", ha="center", fontsize=14, color=PALETTE["muted"])
    ax.add_patch(Rectangle((2.1, 2.45), 5.8, 1.9, fill=False, edgecolor=PALETTE["green"], linewidth=2.5))
    ax.text(5, 1.45, r"$\theta = I_2$（输出层零权重）", ha="center", fontsize=14, color=PALETTE["green"])
    arrow(ax, (5, 3.5), (5, 2.6), color=PALETTE["green"], linewidth=2)
    ax.text(5, 0.65, "安全起点；训练仍需梯度裁剪与几何正则", ha="center", fontsize=13, color=PALETTE["ink"])
    fig.tight_layout(pad=1.8)
    save_figure(fig, out_path, dpi)


def make_perspective_fallback_figure(out_path: Path, dpi: int = 300) -> None:
    fig = plt.figure(figsize=(11.5, 8.4))
    ax = fig.add_axes([0.05, 0.04, 0.90, 0.92])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    box(ax, (1.5, 8.3), 7, 1.0, "输入裁剪图", face=PALETTE["soft"], edge=PALETTE["grid"], title_size=15)
    box(ax, (1.5, 6.8), 7, 1.0, "回归透视变换参数", r"$h_{11},h_{12},h_{13},h_{21},h_{22},h_{23},h_{31},h_{32}$",
        face=PALETTE["blue_soft"], edge=PALETTE["blue"], title_size=14, detail_size=12)
    arrow(ax, (5, 8.3), (5, 7.8), linewidth=2)
    box(ax, (0.8, 4.6), 8.4, 1.55, "逆向采样网格",
        r"$x_s=\frac{h_{11}x_t+h_{12}y_t+h_{13}}{d},\quad y_s=\frac{h_{21}x_t+h_{22}y_t+h_{23}}{d}$" + "\n" + r"$d=h_{31}x_t+h_{32}y_t+1$",
        face=PALETTE["purple_soft"], edge=PALETTE["purple"], title_size=14, detail_size=14)
    arrow(ax, (5, 6.8), (5, 6.2), linewidth=2)
    box(ax, (1.1, 2.75), 7.8, 1.1, "合法性检查",
        r"$|d|$ 过小  ·  网格越界比例超阈值  ·  行列式异常",
        face=PALETTE["orange_soft"], edge=PALETTE["orange"], title_size=14, detail_size=12)
    arrow(ax, (5, 4.6), (5, 3.9), linewidth=2)
    box(ax, (0.5, 0.55), 4.1, 1.35, "合法：grid_sample 矫正", face=PALETTE["green_soft"], edge=PALETTE["green"], title_size=14)
    box(ax, (5.4, 0.55), 4.1, 1.35, "非法：回退 affine / identity\n记录 stn_fallback 与原因",
        face=PALETTE["red_soft"], edge=PALETTE["red"], title_size=13)
    arrow(ax, (4.3, 2.75), (2.7, 1.9), color=PALETTE["green"], linewidth=2)
    arrow(ax, (5.7, 2.75), (7.4, 1.9), color=PALETTE["red"], linewidth=2)
    fig.tight_layout()
    save_figure(fig, out_path, dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 STN 示意图")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/report_figures"))
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    configure_style()
    make_affine_identity_figure(args.out_dir / "fig_affine_identity_init.png", args.dpi)
    make_perspective_fallback_figure(args.out_dir / "fig_perspective_fallback.png", args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
