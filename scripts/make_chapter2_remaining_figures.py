# 第2章 图2.10 LPRNet时间步推导、图2.11 CTC对齐路径、图2.12 损失与训练策略
"""生成第 2.8-2.9 节剩余的三张简洁示意图。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_figures.common import (  # noqa: E402
    PALETTE,
    arrow,
    box,
    configure_style,
    new_figure,
    save_figure,
)
from src.models.lprnet_spec import trace_layers  # noqa: E402


def figure_2_10(out_dir: Path, dpi: int) -> None:
    trace = trace_layers()
    fig = new_figure(
        "LPRNet 宽度下采样与 T=23 推导",
        f"结构由代码规格表实时读取；当前总参数量 {trace.total_parameters:,}",
        (12, 5.2),
    )
    ax = fig.add_axes([0.06, 0.16, 0.88, 0.64])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    nodes = [
        (0.20, "输入图像", r"$3\times24\times94$", PALETTE["soft"], PALETTE["grid"]),
        (2.60, "卷积块", "宽度保持 94", PALETTE["blue_soft"], PALETTE["blue"]),
        (5.00, "池化 1", "94 → 47", PALETTE["purple_soft"], PALETTE["purple"]),
        (7.40, "池化 2", "47 → 23", PALETTE["purple_soft"], PALETTE["purple"]),
        (9.80, "高度均值", "C×6×23 → C×23", PALETTE["green_soft"], PALETTE["green"]),
    ]
    for x, title, detail, face, edge in nodes:
        box(ax, (x, 2.55), 1.85, 1.25, title, detail, face=face, edge=edge)
    for x in [2.05, 4.45, 6.85, 9.25]:
        arrow(ax, (x, 3.18), (x + 0.55, 3.18))

    box(
        ax,
        (4.10, 0.35),
        3.80,
        1.10,
        "CTC 时间步数",
        r"$T = W_{\mathrm{out}} = 23$",
        face=PALETTE["orange_soft"],
        edge=PALETTE["orange"],
        title_size=11,
        detail_size=10,
    )
    arrow(ax, (8.30, 2.55), (7.75, 1.45), color=PALETTE["orange"])
    save_figure(fig, out_dir / "figure_2_10_lprnet_time_steps.png", dpi)


def figure_2_11(out_dir: Path, dpi: int) -> None:
    fig = new_figure(
        "CTC 对齐路径与折叠规则",
        "先合并相邻重复类别，再删除 blank",
        (12, 5.6),
    )
    ax = fig.add_axes([0.06, 0.14, 0.88, 0.68])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    examples = [
        (4.45, ["京", "京", "blank", "A", "A", "1"], "京A1", "相邻重复先合并"),
        (2.15, ["A", "blank", "A", "blank", "1", "1"], "AA1", "blank 分隔重复字符"),
    ]
    for row_y, path, result, note in examples:
        ax.text(0.2, row_y + 0.35, "路径", fontsize=9, color=PALETTE["muted"], va="center")
        for index, token in enumerate(path):
            is_blank = token == "blank"
            face = PALETTE["soft"] if is_blank else PALETTE["blue_soft"]
            edge = PALETTE["grid"] if is_blank else PALETTE["blue"]
            box(
                ax,
                (1.15 + index * 1.05, row_y),
                0.72,
                0.72,
                token,
                face=face,
                edge=edge,
                title_size=7.2 if is_blank else 10,
            )
        arrow(ax, (7.65, row_y + 0.36), (8.45, row_y + 0.36), color=PALETTE["green"])
        box(
            ax,
            (8.60, row_y - 0.05),
            1.10,
            0.82,
            result,
            face=PALETTE["green_soft"],
            edge=PALETTE["green"],
            title_size=12,
        )
        ax.text(10.05, row_y + 0.35, note, fontsize=8.5, color=PALETTE["muted"], va="center")
    save_figure(fig, out_dir / "figure_2_11_ctc_alignment.png", dpi)


def figure_2_12(out_dir: Path, dpi: int) -> None:
    fig = new_figure(
        "联合损失与训练策略",
        "流程只保留训练中真正影响梯度的核心环节",
        (12, 6.1),
    )
    ax = fig.add_axes([0.06, 0.12, 0.88, 0.72])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    terms = [
        (0.25, r"$\mathcal{L}_{\mathrm{CTC}}$", "序列识别", PALETTE["blue_soft"], PALETTE["blue"]),
        (2.40, r"$\lambda_g\mathcal{L}_{\mathrm{geo}}$", "几何监督", PALETTE["green_soft"], PALETTE["green"]),
        (4.55, r"$\lambda_r\mathcal{L}_{\mathrm{reg}}$", "稳定性约束", PALETTE["orange_soft"], PALETTE["orange"]),
        (6.70, r"$\lambda_a\mathcal{L}_{\mathrm{aux}}$", "可选辅助任务", PALETTE["purple_soft"], PALETTE["purple"]),
    ]
    for x, title, detail, face, edge in terms:
        box(ax, (x, 5.0), 1.65, 1.05, title, detail, face=face, edge=edge)
        arrow(ax, (x + 0.82, 5.0), (6.0, 3.85), color=edge)
    box(
        ax,
        (5.10, 3.05),
        1.80,
        0.95,
        r"$\mathcal{L}_{\mathrm{total}}$",
        face=PALETTE["yellow_soft"],
        edge=PALETTE["yellow"],
        title_size=12,
    )
    arrow(ax, (6.00, 3.05), (6.00, 2.40), color=PALETTE["ink"])
    stages = [
        (0.45, "阶段 1", "无 STN 基线"),
        (3.05, "阶段 2", "恒等初始化 STN"),
        (5.65, "阶段 3", "联合训练"),
        (8.25, "阶段 4", "验证集选模型"),
    ]
    for x, title, detail in stages:
        box(ax, (x, 0.85), 2.05, 1.10, title, detail, face=PALETTE["soft"], edge=PALETTE["grid"])
    for x in [2.50, 5.10, 7.70]:
        arrow(ax, (x, 1.40), (x + 0.55, 1.40))
    ax.text(10.55, 1.40, "测试集只用于\n最终评估", ha="center", va="center", fontsize=8.5, color=PALETTE["red"])
    save_figure(fig, out_dir / "figure_2_12_loss_training_strategy.png", dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成第2章剩余配图")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "report_figures")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    configure_style()
    figure_2_10(args.out_dir, args.dpi)
    figure_2_11(args.out_dir, args.dpi)
    figure_2_12(args.out_dir, args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
