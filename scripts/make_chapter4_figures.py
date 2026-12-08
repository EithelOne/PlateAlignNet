# 第4章 图4.1里程碑甘特图、图4.2过拟合曲线、图4.3 STN几何自检表
"""生成第四部分进度图；所有进度和训练数值均从外部记录读取。"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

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


def parse_date(value: str, field: str) -> dt.datetime:
    try:
        return dt.datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field} 必须使用 YYYY-MM-DD，收到 {value!r}") from exc


def figure_4_1_gantt(path: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(path)
    require_columns(rows, ["task", "start", "end", "completion"], path)
    records = []
    for row in rows:
        start = parse_date(row["start"], "start")
        end = parse_date(row["end"], "end")
        if end < start:
            raise ValueError(f"任务 {row['task']} 的 end 早于 start")
        completion = normalize_rate(row["completion"], "completion")
        if not 0 <= completion <= 1:
            raise ValueError(f"任务 {row['task']} 的 completion 应在 0-1 或 0-100 之间")
        records.append((row["task"], start, end, completion))
    records.reverse()

    fig = new_figure("项目里程碑与完成度", f"数据来源：{path.name}", (11, max(5.5, 2.4 + len(records) * 0.55)))
    ax = fig.add_axes([0.20, 0.13, 0.75, 0.70])
    for index, (task, start, end, completion) in enumerate(records):
        left = mdates.date2num(start)
        duration = max((end - start).days + 1, 1)
        ax.barh(index, duration, left=left, height=0.46, color=PALETTE["soft"])
        ax.barh(index, duration * completion, left=left, height=0.46, color=PALETTE["green"])
        ax.text(left + duration + 0.6, index, f"{completion:.0%}", va="center", fontsize=8, color=PALETTE["muted"])
    ax.set_yticks(range(len(records)), [record[0] for record in records])
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_xlabel("日期")
    clean_axes(ax, "x")
    save_figure(fig, out_dir / "figure_4_1_milestone_gantt.png", dpi)


def find_history(payload: object, path: Path) -> list[dict[str, object]]:
    if isinstance(payload, dict) and isinstance(payload.get("history"), list):
        history = payload["history"]
    elif isinstance(payload, list):
        history = payload
    else:
        raise ValueError(f"{path} 应为 history 列表或包含 history 的 JSON 对象")
    if not history:
        raise ValueError(f"{path} 的 history 为空")
    return history


def figure_4_2_overfit(path: Path, out_dir: Path, dpi: int) -> None:
    history = find_history(read_json(path), path)
    steps = []
    losses = []
    accuracies = []
    for index, row in enumerate(history, start=1):
        if not isinstance(row, dict) or "loss" not in row or "accuracy" not in row:
            raise ValueError(f"history 第 {index} 行必须包含 loss 和 accuracy")
        steps.append(to_float(row.get("epoch", row.get("step", index)), "epoch/step"))
        losses.append(to_float(row["loss"], "loss"))
        accuracies.append(normalize_rate(row["accuracy"], "accuracy"))

    fig = new_figure("小样本过拟合检查", f"数据来源：{path.name}；达到 100% 仅表示训练链路可拟合，不代表泛化性能", (11, 6.0))
    ax = fig.add_axes([0.10, 0.15, 0.78, 0.68])
    loss_line = ax.plot(steps, losses, color=PALETTE["blue"], linewidth=2, marker="o", markersize=5)
    if steps:
        ax.annotate("训练损失", (steps[-1], losses[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=12, color=PALETTE["blue"])
    ax.set_xlabel("训练轮次 / 更新步")
    ax.set_ylabel("训练损失", color=PALETTE["blue"])
    clean_axes(ax, "both")
    second = ax.twinx()
    accuracy_line = second.plot(steps, accuracies, color=PALETTE["orange"], linewidth=2, marker="s", markersize=5)
    if steps:
        second.annotate("整牌准确率", (steps[-1], accuracies[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=12, color=PALETTE["orange"])
    second.set_ylabel("训练集整牌准确率", color=PALETTE["orange"])
    second.set_ylim(0, 1.05)
    second.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    second.spines[["top"]].set_visible(False)
    save_figure(fig, out_dir / "figure_4_2_overfit_curves.png", dpi)


def figure_4_3_geometry_check(path: Path, out_dir: Path, dpi: int) -> None:
    payload = read_json(path)
    results = payload.get("results") if isinstance(payload, dict) else payload
    if not isinstance(results, list) or not results:
        raise ValueError(f"{path} 应为非空案例列表，或包含 results 列表")
    required = [
        "case",
        "applied_angle",
        "expected_angle",
        "learned_angle",
        "angle_error",
        "mse_before",
        "mse_after",
        "passed",
    ]
    cells = []
    for index, row in enumerate(results, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"第 {index} 个案例不是对象")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"第 {index} 个案例缺少：{', '.join(missing)}")
        cells.append(
            [
                str(row["case"]),
                f"{to_float(row['applied_angle'], 'applied_angle'):.2f}",
                f"{to_float(row['expected_angle'], 'expected_angle'):.2f}",
                f"{to_float(row['learned_angle'], 'learned_angle'):.2f}",
                f"{to_float(row['angle_error'], 'angle_error'):.2f}",
                f"{to_float(row['mse_before'], 'mse_before'):.4f}",
                f"{to_float(row['mse_after'], 'mse_after'):.4f}",
                "通过" if bool(row["passed"]) else "未通过",
            ]
        )

    fig = new_figure("STN 几何自检四案例", f"数据来源：{path.name}；角度单位为度", (12.5, 2.3 + 0.55 * len(cells)))
    ax = fig.add_axes([0.035, 0.08, 0.93, 0.68])
    ax.axis("off")
    table = ax.table(
        cellText=cells,
        colLabels=["案例", "施加角度", "理论角度", "实际角度", "角度误差", "MSE 前", "MSE 后", "结论"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.20, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.10],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.65)
    for (row_index, column), cell in table.get_celld().items():
        cell.set_edgecolor(PALETTE["grid"])
        cell.set_linewidth(0.7)
        cell.set_facecolor(PALETTE["green_soft"] if row_index == 0 else PALETTE["paper"])
        if row_index == 0:
            cell.set_text_props(fontweight="bold")
        elif column == 7 and cell.get_text().get_text() == "未通过":
            cell.set_text_props(color=PALETTE["red"], fontweight="bold")
    save_figure(fig, out_dir / "figure_4_3_stn_geometry_check.png", dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成第四部分报告配图")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "report_figures")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--milestones", type=Path, default=ROOT / "outputs" / "report_inputs" / "milestones.csv")
    parser.add_argument("--overfit", type=Path, default=ROOT / "outputs" / "report_inputs" / "overfit_history.json")
    parser.add_argument("--geometry", type=Path, default=ROOT / "outputs" / "report_inputs" / "stn_geometry_check.json")
    args = parser.parse_args()
    configure_style()
    if args.milestones.exists():
        figure_4_1_gantt(args.milestones, args.out_dir, args.dpi)
    else:
        skip_missing("图4.1 里程碑甘特图", args.milestones)
    if args.overfit.exists():
        figure_4_2_overfit(args.overfit, args.out_dir, args.dpi)
    else:
        skip_missing("图4.2 过拟合曲线", args.overfit)
    if args.geometry.exists():
        figure_4_3_geometry_check(args.geometry, args.out_dir, args.dpi)
    else:
        skip_missing("图4.3 STN 几何自检表", args.geometry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

