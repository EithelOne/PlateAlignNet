# 第2章 图2.9 定位网络结构与插入位置
"""生成进度报告第 2.7 节的论文风格结构图。"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


# 低饱和蓝绿 + 暖橙强调，适合白底论文与彩色打印。
COLORS = {
    "ink": "#17212B",
    "muted": "#60707F",
    "line": "#CBD5DC",
    "panel": "#F6F8FA",
    "conv": "#DCEEF2",
    "conv_edge": "#207B89",
    "pool": "#E9EEF2",
    "pool_edge": "#7B8A97",
    "head": "#FBE7D2",
    "head_edge": "#D87926",
    "stn": "#D9EEE8",
    "stn_edge": "#23806F",
    "recognizer": "#E5E3F3",
    "recognizer_edge": "#625C9B",
    "planned": "#FFF4D6",
    "planned_edge": "#C18A17",
    "white": "#FFFFFF",
}


def configure_chinese_font() -> str:
    """选择本机可用中文字体，保证不同环境下尽量不乱码。"""
    candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    available = {font.name for font in fm.fontManager.ttflist}
    selected = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [selected, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
        }
    )
    return selected


def rounded_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    detail: str = "",
    *,
    face: str,
    edge: str,
    title_size: float = 14.0,
    detail_size: float = 11.0,
    linewidth: float = 1.25,
    linestyle: str = "-",
    radius: float = 0.12,
    zorder: int = 2,
) -> None:
    """绘制带主标题和说明文字的圆角模块。"""
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if detail:
        ax.text(
            x + width / 2,
            y + height * 0.61,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="semibold",
            color=COLORS["ink"],
            zorder=zorder + 1,
        )
        ax.text(
            x + width / 2,
            y + height * 0.30,
            detail,
            ha="center",
            va="center",
            fontsize=detail_size,
            color=COLORS["muted"],
            linespacing=1.25,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            x + width / 2,
            y + height / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="semibold",
            color=COLORS["ink"],
            zorder=zorder + 1,
        )


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str | None = None,
    linewidth: float = 1.35,
    style: str = "-|>",
    linestyle: str = "-",
    connectionstyle: str = "arc3",
    zorder: int = 3,
) -> None:
    """绘制不会挤压模块尺寸的流程箭头。"""
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=11,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color or COLORS["muted"],
        connectionstyle=connectionstyle,
        shrinkA=2,
        shrinkB=2,
        zorder=zorder,
    )
    ax.add_patch(patch)


def panel_title(ax, label: str, title: str, subtitle: str) -> None:
    ax.text(
        0.0,
        0.975,
        label,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=14,
        fontweight="bold",
        color=COLORS["white"],
        bbox={
            "boxstyle": "round,pad=0.35,rounding_size=0.16",
            "facecolor": COLORS["ink"],
            "edgecolor": "none",
        },
    )
    ax.text(
        0.105,
        0.980,
        title,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=16,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.105,
        0.932,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color=COLORS["muted"],
    )


def draw_localization_network(ax) -> None:
    """左面板：严格对应 src/models/stn.py 的三层定位网络。"""
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 10)
    ax.axis("off")
    panel_title(
        ax,
        "A",
        "定位网络基线结构",
        "输入尺寸按 C×H×W 标注；卷积均为 3×3、stride=1、padding=1",
    )

    # 主干采用蛇形排布，避免横向压缩后文字过小。
    nodes = [
        (0.25, 7.45, 2.05, 1.08, "输入裁剪图", "3 × 48 × 188", "panel", "line"),
        (2.85, 7.45, 2.15, 1.08, "卷积块 1", "Conv + ReLU\n16 × 48 × 188", "conv", "conv_edge"),
        (5.55, 7.45, 2.05, 1.08, "最大池化", "2×2 / stride 2\n16 × 24 × 94", "pool", "pool_edge"),
        (8.15, 7.45, 2.15, 1.08, "卷积块 2", "Conv + ReLU\n32 × 24 × 94", "conv", "conv_edge"),
        (8.15, 5.55, 2.15, 1.08, "最大池化", "2×2 / stride 2\n32 × 12 × 47", "pool", "pool_edge"),
        (5.55, 5.55, 2.05, 1.08, "卷积块 3", "Conv + ReLU\n64 × 12 × 47", "conv", "conv_edge"),
        (2.85, 5.55, 2.15, 1.08, "最大池化", "2×2 / stride 2\n64 × 6 × 23", "pool", "pool_edge"),
        (0.25, 5.55, 2.05, 1.08, "自适应均值池化", "输出 64 × 2 × 4", "pool", "pool_edge"),
        (0.25, 3.55, 2.05, 1.08, "展平", "512 维特征", "panel", "line"),
        (2.85, 3.55, 2.15, 1.08, "全连接 + ReLU", "512 → 64", "head", "head_edge"),
        (5.55, 3.55, 2.05, 1.08, "参数回归层", "64 → 6 / 8", "head", "head_edge"),
        (8.15, 3.55, 2.15, 1.08, "几何参数 θ", "仿射 6 参数\n透视 8 参数", "stn", "stn_edge"),
    ]
    for x, y, w, h, title, detail, face_key, edge_key in nodes:
        rounded_box(
            ax,
            x,
            y,
            w,
            h,
            title,
            detail,
            face=COLORS[face_key],
            edge=COLORS[edge_key],
            title_size=9.1,
            detail_size=7.4,
        )

    # 三行之间以 U 形转折连接，阅读顺序清晰。
    for start, end in [
        ((2.30, 7.99), (2.85, 7.99)),
        ((5.00, 7.99), (5.55, 7.99)),
        ((7.60, 7.99), (8.15, 7.99)),
        ((9.23, 7.45), (9.23, 6.63)),
        ((8.15, 6.09), (7.60, 6.09)),
        ((5.55, 6.09), (5.00, 6.09)),
        ((2.85, 6.09), (2.30, 6.09)),
        ((1.28, 5.55), (1.28, 4.63)),
        ((2.30, 4.09), (2.85, 4.09)),
        ((5.00, 4.09), (5.55, 4.09)),
        ((7.60, 4.09), (8.15, 4.09)),
    ]:
        arrow(ax, start, end)

    # E2 是实验设计，不暗示已有准确率结果。
    rounded_box(
        ax,
        0.25,
        1.15,
        11.65,
        1.22,
        "E2 单变量结构对照（待实验）",
        "深度对照：2 / 3 / 4 层卷积，隐藏维固定 64   ·   宽度对照：隐藏维 64 / 128，卷积深度固定\n其余激活、池化、初始化与输出约束保持一致",
        face=COLORS["planned"],
        edge=COLORS["planned_edge"],
        title_size=9.4,
        detail_size=7.2,
        linestyle=(0, (4, 2)),
    )
    rounded_box(
        ax,
        10.60,
        3.55,
        1.35,
        1.08,
        "恒等初始化",
        "输出层 W=0\n偏置 b=I",
        face=COLORS["white"],
        edge=COLORS["stn_edge"],
        title_size=7.1,
        detail_size=6.4,
    )


def draw_insertion_positions(ax) -> None:
    """右面板：主实现与 E3 的候选插入位置。"""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    panel_title(
        ax,
        "B",
        "STN 插入位置与信息流",
        "实线为当前图像域基线；虚线为后续结构对照",
    )

    ax.text(
        0.25,
        8.98,
        "当前实现 · 图像域 STN",
        ha="left",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=COLORS["stn_edge"],
    )
    main_nodes = [
        (0.25, 7.45, 1.75, 1.05, "YOLO 检测", "车牌框", "panel", "line"),
        (2.45, 7.45, 1.75, 1.05, "外扩裁剪", "3×48×188", "panel", "line"),
        (4.65, 7.45, 1.75, 1.05, "图像域 STN", "定位 + 网格 + 采样", "stn", "stn_edge"),
        (6.85, 7.45, 1.75, 1.05, "LPRNet", "3×24×94", "recognizer", "recognizer_edge"),
        (8.95, 7.45, 0.80, 1.05, "CTC", "文本", "head", "head_edge"),
    ]
    for x, y, w, h, title, detail, face_key, edge_key in main_nodes:
        rounded_box(
            ax,
            x,
            y,
            w,
            h,
            title,
            detail,
            face=COLORS[face_key],
            edge=COLORS[edge_key],
            title_size=8.4,
            detail_size=6.8,
        )
    for start, end in [
        ((2.00, 7.98), (2.45, 7.98)),
        ((4.20, 7.98), (4.65, 7.98)),
        ((6.40, 7.98), (6.85, 7.98)),
        ((8.60, 7.98), (8.95, 7.98)),
    ]:
        arrow(ax, start, end, color=COLORS["stn_edge"])

    # 端到端梯度方向单独画在流程下方。
    arrow(
        ax,
        (8.95, 6.95),
        (4.65, 6.95),
        color=COLORS["head_edge"],
        linewidth=1.15,
        style="-|>",
    )
    ax.text(
        6.80,
        6.63,
        "识别损失反向传播到定位网络",
        ha="center",
        va="center",
        fontsize=7.2,
        color=COLORS["head_edge"],
    )

    rounded_box(
        ax,
        0.25,
        5.22,
        9.5,
        0.86,
        "优势：矫正结果可直接观察，接口清晰，一次采样到识别尺寸",
        face=COLORS["panel"],
        edge=COLORS["line"],
        title_size=8.1,
    )

    ax.text(
        0.25,
        4.55,
        "E3 候选 · 识别浅层特征域 STN（待实验）",
        ha="left",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=COLORS["planned_edge"],
    )
    alt_nodes = [
        (0.25, 3.05, 1.65, 1.0, "裁剪图", "输入", "panel", "line"),
        (2.30, 3.05, 1.90, 1.0, "LPRNet 浅层", "共享特征", "recognizer", "recognizer_edge"),
        (4.60, 3.05, 1.90, 1.0, "特征域 STN", "对特征图采样", "planned", "planned_edge"),
        (6.90, 3.05, 1.75, 1.0, "LPRNet 后层", "序列特征", "recognizer", "recognizer_edge"),
        (9.05, 3.05, 0.70, 1.0, "CTC", "文本", "head", "head_edge"),
    ]
    for x, y, w, h, title, detail, face_key, edge_key in alt_nodes:
        rounded_box(
            ax,
            x,
            y,
            w,
            h,
            title,
            detail,
            face=COLORS[face_key],
            edge=COLORS[edge_key],
            title_size=8.0,
            detail_size=6.7,
            linestyle=(0, (4, 2)),
        )
    for start, end in [
        ((1.90, 3.55), (2.30, 3.55)),
        ((4.20, 3.55), (4.60, 3.55)),
        ((6.50, 3.55), (6.90, 3.55)),
        ((8.65, 3.55), (9.05, 3.55)),
    ]:
        arrow(
            ax,
            start,
            end,
            color=COLORS["planned_edge"],
            linestyle=(0, (4, 2)),
        )

    rounded_box(
        ax,
        0.25,
        1.25,
        9.5,
        1.02,
        "比较边界",
        "图像域：可解释但有像素插值成本   ·   特征域：可共享计算但需严格匹配空间步长、通道数与序列长度",
        face=COLORS["white"],
        edge=COLORS["line"],
        title_size=8.7,
        detail_size=7.1,
    )

    ax.text(
        0.25,
        0.56,
        "注：检测特征共享需要 ROI 对齐与坐标映射，属于独立扩展，不与上述两种方案混称。",
        ha="left",
        va="center",
        fontsize=7.2,
        color=COLORS["muted"],
    )


def make_figure(output_path: Path, dpi: int = 300) -> None:
    selected_font = configure_chinese_font()
    fig = plt.figure(figsize=(16, 8.6), facecolor=COLORS["white"])
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.17, 1.0],
        left=0.035,
        right=0.985,
        top=0.965,
        bottom=0.075,
        wspace=0.075,
    )
    left_ax = fig.add_subplot(grid[0, 0])
    right_ax = fig.add_subplot(grid[0, 1])
    draw_localization_network(left_ax)
    draw_insertion_positions(right_ax)

    # 面板分隔线；图题由报告正文统一提供。
    fig.add_artist(
        plt.Line2D(
            [0.555, 0.555],
            [0.085, 0.955],
            transform=fig.transFigure,
            color=COLORS["line"],
            linewidth=0.8,
        )
    )
    del selected_font

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"已生成：{output_path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成第2章图2.9：定位网络结构与插入位置")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/figure_2_9_localization_network.png"),
        help="输出图片路径（默认：outputs/figure_2_9_localization_network.png）",
    )
    parser.add_argument("--dpi", type=int, default=300, help="输出分辨率（默认：300）")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    make_figure(arguments.out, arguments.dpi)
