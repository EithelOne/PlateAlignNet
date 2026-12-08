# 第2-5章 报告配图通用绘图工具（不单独生成图片）
"""统一字体、配色、文件读取和简洁图形组件。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PALETTE = {
    "ink": "#17212B",
    "muted": "#647483",
    "grid": "#D9E1E6",
    "paper": "#FFFFFF",
    "soft": "#F3F6F8",
    "blue": "#287C8E",
    "blue_soft": "#DDEFF2",
    "green": "#23806F",
    "green_soft": "#DCEFEA",
    "orange": "#D87926",
    "orange_soft": "#FBE8D5",
    "purple": "#625C9B",
    "purple_soft": "#E8E6F4",
    "yellow": "#BF8610",
    "yellow_soft": "#FFF2CC",
    "red": "#B84A4A",
    "red_soft": "#F7DDDD",
}

SERIES = [
    PALETTE["blue"],
    PALETTE["green"],
    PALETTE["orange"],
    PALETTE["purple"],
    PALETTE["red"],
    PALETTE["yellow"],
]


def configure_style() -> str:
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
            "axes.edgecolor": PALETTE["grid"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "text.color": PALETTE["ink"],
            "font.size": 13,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "figure.facecolor": PALETTE["paper"],
            "axes.facecolor": PALETTE["paper"],
            "savefig.facecolor": PALETTE["paper"],
            "svg.fonttype": "none",
        }
    )
    return selected


def new_figure(title: str, subtitle: str = "", figsize: tuple[float, float] = (12, 6)):
    # Figure captions are already present in the report; keep the canvas for
    # content only.  Retain the arguments so existing generators stay simple.
    del title, subtitle
    return plt.figure(figsize=figsize, facecolor=PALETTE["paper"])


def save_figure(fig, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[生成] {path.resolve()}")


def clean_axes(ax, grid_axis: str | None = None) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(PALETTE["grid"])
    ax.tick_params(length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=PALETTE["grid"], linewidth=0.7, alpha=0.75)
        ax.set_axisbelow(True)


def box(
    ax,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    detail: str = "",
    *,
    face: str = PALETTE["soft"],
    edge: str = PALETTE["grid"],
    linestyle: str = "-",
    title_size: float = 10,
    detail_size: float = 8,
) -> None:
    # Text should remain legible at document scale; larger boxes naturally
    # provide more breathing room, while short labels use the same baseline.
    title_size = max(title_size, 13)
    detail_size = max(detail_size, 10)
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.25,
        edgecolor=edge,
        facecolor=face,
        linestyle=linestyle,
    )
    ax.add_patch(patch)
    if detail:
        ax.text(
            x + width / 2,
            y + height * 0.62,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="semibold",
        )
        ax.text(
            x + width / 2,
            y + height * 0.28,
            detail,
            ha="center",
            va="center",
            fontsize=detail_size,
            color=PALETTE["muted"],
            linespacing=1.25,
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
        )


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = PALETTE["muted"],
    linestyle: str = "-",
    connectionstyle: str = "arc3",
    linewidth: float = 1.4,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            connectionstyle=connectionstyle,
            shrinkA=2,
            shrinkB=2,
        )
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require_columns(rows: list[dict[str, str]], columns: Iterable[str], source: Path) -> None:
    if not rows:
        raise ValueError(f"{source} 没有数据行")
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        raise ValueError(f"{source} 缺少列：{', '.join(missing)}")


def to_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"字段 {name} 应为数字，收到 {value!r}") from exc


def normalize_rate(value: Any, name: str) -> float:
    number = to_float(value, name)
    return number / 100.0 if number > 1.0 else number


def skip_missing(label: str, path: Path) -> None:
    print(f"[跳过] {label}：未找到输入 {path}")


def label_bars(ax, bars, *, percent: bool = False, digits: int = 1) -> None:
    for bar in bars:
        value = float(bar.get_height())
        text = f"{value:.{digits}%}" if percent else f"{value:.{digits}f}"
        ax.annotate(
            text,
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=PALETTE["ink"],
        )

