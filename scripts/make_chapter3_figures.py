# 第3章 图3.1指标计时边界、图3.2-3.9实验结果与归档图
"""生成第三部分配图；缺少实验输入时跳过对应结果图，不生成假数据。"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_figures.common import (  # noqa: E402
    PALETTE,
    SERIES,
    arrow,
    box,
    clean_axes,
    configure_style,
    label_bars,
    new_figure,
    normalize_rate,
    read_csv,
    read_json,
    require_columns,
    save_figure,
    skip_missing,
    to_float,
)


MODE_LABELS = {"off": "无矫正", "affine": "仿射 STN", "perspective": "透视 STN"}


def figure_3_1_metric_boundary(out_dir: Path, dpi: int) -> None:
    fig = new_figure(
        "评测指标与计时边界",
        "准确率口径与延迟口径分开记录，避免将预处理或可视化耗时混入模型推理",
        (12, 6.2),
    )
    ax = fig.add_axes([0.06, 0.12, 0.88, 0.73])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    steps = [
        (0.20, "读图/解码", "计时外"),
        (2.25, "预处理", "单独记录"),
        (4.30, "检测 + NMS", "检测延迟"),
        (6.35, "裁剪 + STN", "矫正延迟"),
        (8.40, "LPRNet + CTC", "识别延迟"),
        (10.45, "绘图/保存", "计时外"),
    ]
    for index, (x, title, detail) in enumerate(steps):
        active = 2 <= index <= 4
        box(
            ax,
            (x, 4.25),
            1.55,
            1.15,
            title,
            detail,
            face=PALETTE["green_soft"] if active else PALETTE["soft"],
            edge=PALETTE["green"] if active else PALETTE["grid"],
            title_size=8.6,
            detail_size=7.2,
        )
        if index < len(steps) - 1:
            arrow(ax, (x + 1.55, 4.83), (x + 2.05, 4.83))

    ax.annotate(
        "端到端模型计时",
        xy=(4.30, 3.75),
        xytext=(9.95, 3.75),
        ha="center",
        va="center",
        fontsize=9,
        color=PALETTE["green"],
        arrowprops={"arrowstyle": "|-|", "color": PALETTE["green"], "linewidth": 1.4},
    )
    metrics = [
        (0.55, "整牌准确率", "预测文本与真值完全一致"),
        (3.35, "CER", "总编辑距离 / 总真值字符数"),
        (6.15, "端到端准确率", "检测匹配且整牌文本正确"),
        (8.95, "稳定性", "越界率 / 回退率 / 非法变换数"),
    ]
    for x, title, detail in metrics:
        box(ax, (x, 1.00), 2.45, 1.20, title, detail, face=PALETTE["blue_soft"], edge=PALETTE["blue"], title_size=9, detail_size=7)
    save_figure(fig, out_dir / "figure_3_1_metrics_timing_boundary.png", dpi)


def load_e1_rows(path: Path) -> list[dict[str, object]]:
    payload = read_json(path)
    rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} 中应包含非空 rows 列表")
    required = {"mode", "accuracy", "cer", "num_failures"}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not required.issubset(row):
            raise ValueError(f"{path} 第 {index + 1} 行缺少 {sorted(required)}")
    return rows


def figure_3_2_e1_accuracy(path: Path, out_dir: Path, dpi: int) -> None:
    rows = load_e1_rows(path)
    labels = [MODE_LABELS.get(str(row["mode"]), str(row["mode"])) for row in rows]
    values = [normalize_rate(row["accuracy"], "accuracy") for row in rows]
    fig = new_figure("E1 三种矫正模式整牌准确率", f"数据来源：{path.name}", (9.5, 5.8))
    ax = fig.add_axes([0.13, 0.16, 0.82, 0.68])
    bars = ax.bar(labels, values, width=0.58, color=SERIES[: len(values)])
    ax.set_ylabel("整牌准确率")
    ax.set_ylim(0, max(1.0, max(values) * 1.16))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    clean_axes(ax, "y")
    label_bars(ax, bars, percent=True)
    save_figure(fig, out_dir / "figure_3_2_e1_accuracy.png", dpi)


def figure_3_3_e1_errors(path: Path, out_dir: Path, dpi: int) -> None:
    rows = load_e1_rows(path)
    labels = [MODE_LABELS.get(str(row["mode"]), str(row["mode"])) for row in rows]
    cer = [normalize_rate(row["cer"], "cer") for row in rows]
    failures = [to_float(row["num_failures"], "num_failures") for row in rows]
    fig = new_figure("E1 字符错误率与失败数", "CER 与整牌失败数使用分面展示，避免双轴误读", (12, 5.8))
    axes = fig.subplots(1, 2, gridspec_kw={"left": 0.08, "right": 0.96, "bottom": 0.16, "top": 0.78, "wspace": 0.26})
    bars_a = axes[0].bar(labels, cer, color=SERIES[: len(cer)], width=0.58)
    axes[0].set_title("字符错误率（CER）", fontsize=11)
    axes[0].set_ylim(0, max(cer) * 1.25 if max(cer) > 0 else 1)
    axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:.1%}")
    clean_axes(axes[0], "y")
    label_bars(axes[0], bars_a, percent=True, digits=2)
    bars_b = axes[1].bar(labels, failures, color=SERIES[: len(failures)], width=0.58)
    axes[1].set_title("整牌失败样本数", fontsize=11)
    axes[1].set_ylabel("样本数")
    axes[1].set_ylim(0, max(failures) * 1.22 if max(failures) > 0 else 1)
    clean_axes(axes[1], "y")
    label_bars(axes[1], bars_b, digits=0)
    save_figure(fig, out_dir / "figure_3_3_e1_cer_failures.png", dpi)


def figure_3_4_e2_table(path: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(path)
    required = ["name", "conv_depth", "hidden_dim", "parameters", "accuracy"]
    require_columns(rows, required, path)
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                row["name"],
                row["conv_depth"],
                row["hidden_dim"],
                f"{int(to_float(row['parameters'], 'parameters')):,}",
                f"{normalize_rate(row['accuracy'], 'accuracy'):.2%}",
            ]
        )
    fig = new_figure("E2 定位网络结构、参数量与准确率", f"数据来源：{path.name}", (10.5, 1.8 + 0.55 * len(rows)))
    ax = fig.add_axes([0.06, 0.08, 0.88, 0.70])
    ax.axis("off")
    table = ax.table(
        cellText=table_rows,
        colLabels=["配置", "卷积层数", "隐藏维", "参数量", "整牌准确率"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.26, 0.16, 0.16, 0.20, 0.20],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.65)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor(PALETTE["grid"])
        cell.set_linewidth(0.7)
        cell.set_facecolor(PALETTE["blue_soft"] if row == 0 else PALETTE["paper"])
        if row == 0:
            cell.set_text_props(fontweight="bold")
    save_figure(fig, out_dir / "figure_3_4_e2_structure_table.png", dpi)


def figure_3_5_e4_curve(path: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(path)
    require_columns(rows, ["step", "strategy", "val_accuracy"], path)
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        grouped[row["strategy"]].append(
            (to_float(row["step"], "step"), normalize_rate(row["val_accuracy"], "val_accuracy"))
        )
    fig = new_figure("E4 验证准确率随更新步数变化", f"数据来源：{path.name}", (10.5, 6.0))
    ax = fig.add_axes([0.11, 0.15, 0.84, 0.68])
    for index, (strategy, points) in enumerate(sorted(grouped.items())):
        points.sort()
        ax.plot(
            [point[0] for point in points],
            [point[1] for point in points],
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color=SERIES[index % len(SERIES)],
        )
        ordered = sorted(points)
        if ordered:
            ax.annotate(strategy, (ordered[-1][0], ordered[-1][1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=12,
                        color=SERIES[index % len(SERIES)], fontweight="semibold")
    ax.set_xlabel("更新步数")
    ax.set_ylabel("验证集整牌准确率")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.set_ylim(0, 1.02)
    clean_axes(ax, "both")
    save_figure(fig, out_dir / "figure_3_5_e4_validation_curve.png", dpi)


def figure_3_6_seed_summary(path: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(path)
    require_columns(rows, ["seed", "method", "accuracy"], path)
    methods: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        methods[row["method"]][row["seed"]] = normalize_rate(row["accuracy"], "accuracy")
    labels = sorted(methods, key=lambda label: (label != "off", label))
    means = [float(np.mean(list(methods[label].values()))) for label in labels]
    stds = [float(np.std(list(methods[label].values()), ddof=1)) if len(methods[label]) > 1 else 0.0 for label in labels]

    fig = new_figure("多种子均值、标准差与配对差值", f"数据来源：{path.name}", (12, 5.9))
    axes = fig.subplots(1, 2, gridspec_kw={"left": 0.08, "right": 0.96, "bottom": 0.17, "top": 0.77, "wspace": 0.28})
    positions = np.arange(len(labels))
    axes[0].bar(positions, means, yerr=stds, capsize=5, color=SERIES[: len(labels)], width=0.58)
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylabel("整牌准确率（均值 ± 标准差）")
    axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    axes[0].set_ylim(0, min(1.05, max(means) + max(stds, default=0) + 0.12))
    clean_axes(axes[0], "y")

    if len(labels) >= 2:
        baseline, comparison = labels[0], labels[1]
        shared = sorted(set(methods[baseline]) & set(methods[comparison]))
        differences = [methods[comparison][seed] - methods[baseline][seed] for seed in shared]
        colors = [PALETTE["green"] if value >= 0 else PALETTE["red"] for value in differences]
        axes[1].bar(shared, differences, color=colors, width=0.58)
        axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
        axes[1].set_title(f"配对差值：{comparison} - {baseline}", fontsize=10)
        axes[1].set_xlabel("随机种子")
        axes[1].set_ylabel("准确率差值")
        axes[1].yaxis.set_major_formatter(lambda value, _: f"{value:+.1%}")
        clean_axes(axes[1], "y")
    else:
        axes[1].text(0.5, 0.5, "至少需要两种方法才能计算配对差值", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].axis("off")
    save_figure(fig, out_dir / "figure_3_6_seed_summary.png", dpi)


def figure_3_7_error_pareto(path: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(path)
    require_columns(rows, ["category", "count"], path)
    values = sorted(
        [(row["category"], int(to_float(row["count"], "count"))) for row in rows],
        key=lambda item: item[1],
        reverse=True,
    )
    labels = [item[0] for item in values]
    counts = np.array([item[1] for item in values], dtype=float)
    cumulative = np.cumsum(counts) / max(counts.sum(), 1)
    fig = new_figure("全链路错误分类帕累托图", f"数据来源：{path.name}", (11, 6.2))
    ax = fig.add_axes([0.11, 0.18, 0.76, 0.64])
    bars = ax.bar(np.arange(len(labels)), counts, color=PALETTE["blue"], width=0.65)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    ax.set_ylabel("错误样本数")
    clean_axes(ax, "y")
    label_bars(ax, bars, digits=0)
    second = ax.twinx()
    second.plot(np.arange(len(labels)), cumulative, color=PALETTE["orange"], marker="o", linewidth=1.8)
    second.axhline(0.8, color=PALETTE["muted"], linewidth=0.9, linestyle="--")
    second.set_ylabel("累计占比")
    second.set_ylim(0, 1.05)
    second.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    second.spines[["top"]].set_visible(False)
    save_figure(fig, out_dir / "figure_3_7_error_pareto.png", dpi)


def load_image(path: Path, size: tuple[int, int] = (640, 360)) -> Image.Image:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    return ImageOps.contain(rgb, size, method=Image.Resampling.LANCZOS)


def figure_3_8_case_quads(path: Path, out_dir: Path, dpi: int) -> None:
    payload = read_json(path)
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} 需要非空 cases 列表")
    for case_index, case in enumerate(cases, start=1):
        required = ["title", "original", "detected", "rectified", "result"]
        missing = [key for key in required if key not in case]
        if missing:
            raise ValueError(f"第 {case_index} 个案例缺少：{', '.join(missing)}")
        paths = []
        for key in required[1:]:
            image_path = Path(case[key])
            paths.append(image_path if image_path.is_absolute() else path.parent / image_path)
        if any(not item.exists() for item in paths):
            absent = [str(item) for item in paths if not item.exists()]
            raise FileNotFoundError("案例图片不存在：" + ", ".join(absent))
        fig = new_figure(f"典型案例：{case['title']}", "原图 → 检测裁剪 → STN 矫正 → 识别结果", (13, 4.6))
        axes = fig.subplots(1, 4, gridspec_kw={"left": 0.035, "right": 0.985, "bottom": 0.08, "top": 0.75, "wspace": 0.08})
        labels = ["原图", "检测/裁剪", "STN 矫正", "识别结果"]
        for ax, label, image_path in zip(axes, labels, paths):
            ax.imshow(load_image(image_path))
            ax.set_title(label, fontsize=9)
            ax.axis("off")
        save_figure(fig, out_dir / f"figure_3_8_case_{case_index:02d}.png", dpi)


def collect_tree(root: Path, max_depth: int = 3, max_items: int = 28) -> list[tuple[int, str, bool]]:
    result: list[tuple[int, str, bool]] = [(0, root.name, True)]
    ignored = {".git", "__pycache__", ".DS_Store", "checkpoints"}

    def visit(directory: Path, depth: int) -> None:
        if depth > max_depth or len(result) >= max_items:
            return
        children = sorted(
            (item for item in directory.iterdir() if item.name not in ignored and not item.name.startswith(".")),
            key=lambda item: (not item.is_dir(), item.name.lower()),
        )
        for item in children:
            if len(result) >= max_items:
                return
            result.append((depth, item.name, item.is_dir()))
            if item.is_dir():
                visit(item, depth + 1)

    visit(root, 1)
    return result


def figure_3_9_archive_tree(root: Path, out_dir: Path, dpi: int) -> None:
    items = collect_tree(root)
    height = max(6.0, 1.5 + 0.34 * len(items))
    fig = new_figure("实验归档目录树", f"目录来源：{root}", (10.5, height))
    ax = fig.add_axes([0.08, 0.05, 0.86, 0.82])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(items) + 1)
    ax.axis("off")
    for index, (depth, name, is_dir) in enumerate(items):
        y = len(items) - index
        x = 0.5 + depth * 0.55
        ax.text(x, y, "+" if is_dir else "-", fontsize=9, color=PALETTE["blue"] if is_dir else PALETTE["muted"], va="center")
        ax.text(x + 0.28, y, name, fontsize=8.7, fontweight="semibold" if is_dir else "normal", va="center")
        if depth > 0:
            ax.plot([x - 0.30, x - 0.08], [y, y], color=PALETTE["grid"], linewidth=0.8)
    if len(items) >= 28:
        ax.text(0.5, 0.35, "… 已达到显示上限；使用 --archive-root 指向单个实验目录可查看完整结构", fontsize=7.5, color=PALETTE["muted"])
    save_figure(fig, out_dir / "figure_3_9_experiment_archive_tree.png", dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成第三部分报告配图")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "report_figures")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--e1", type=Path, default=ROOT / "outputs" / "ablation_e1.json")
    parser.add_argument("--e2", type=Path, default=ROOT / "outputs" / "report_inputs" / "e2_results.csv")
    parser.add_argument("--e4", type=Path, default=ROOT / "outputs" / "report_inputs" / "e4_history.csv")
    parser.add_argument("--seeds", type=Path, default=ROOT / "outputs" / "report_inputs" / "seed_results.csv")
    parser.add_argument("--errors", type=Path, default=ROOT / "outputs" / "report_inputs" / "error_categories.csv")
    parser.add_argument("--cases", type=Path, default=ROOT / "outputs" / "report_inputs" / "case_quads.json")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "outputs" / "experiments")
    args = parser.parse_args()
    configure_style()
    figure_3_1_metric_boundary(args.out_dir, args.dpi)

    tasks = [
        ("图3.2/3.3 E1", args.e1, lambda: (figure_3_2_e1_accuracy(args.e1, args.out_dir, args.dpi), figure_3_3_e1_errors(args.e1, args.out_dir, args.dpi))),
        ("图3.4 E2", args.e2, lambda: figure_3_4_e2_table(args.e2, args.out_dir, args.dpi)),
        ("图3.5 E4", args.e4, lambda: figure_3_5_e4_curve(args.e4, args.out_dir, args.dpi)),
        ("图3.6 多种子", args.seeds, lambda: figure_3_6_seed_summary(args.seeds, args.out_dir, args.dpi)),
        ("图3.7 错误帕累托", args.errors, lambda: figure_3_7_error_pareto(args.errors, args.out_dir, args.dpi)),
        ("图3.8 典型案例", args.cases, lambda: figure_3_8_case_quads(args.cases, args.out_dir, args.dpi)),
        ("图3.9 归档目录", args.archive_root, lambda: figure_3_9_archive_tree(args.archive_root, args.out_dir, args.dpi)),
    ]
    for label, source, task in tasks:
        if source.exists():
            task()
        else:
            skip_missing(label, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
