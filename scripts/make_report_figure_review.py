"""Build a review-only set of report figures without touching document assets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_chapter2_remaining_figures import figure_2_10, figure_2_11
from scripts.make_chapter3_figures import figure_3_2_e1_accuracy, figure_3_3_e1_errors
from scripts.make_chapter4_figures import figure_4_3_geometry_check
from scripts.make_figure_2_9_localization_network import make_figure
from scripts.make_stn_schematics import make_affine_identity_figure, make_perspective_fallback_figure
from scripts.report_figures.common import configure_style


def run(script: str, *args: str) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script), *args]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成报告配图检查版（不覆盖正式图）")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/report_figures_review")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    make_figure(args.out_dir / "figure_2_9_localization_network.png", args.dpi)
    run("make_preprocess_figure.py", "--out", str(args.out_dir / "fig_preprocess.png"))
    make_affine_identity_figure(args.out_dir / "fig_affine_identity_init.png", args.dpi)
    make_perspective_fallback_figure(args.out_dir / "fig_perspective_fallback.png", args.dpi)
    figure_2_10(args.out_dir, args.dpi)
    figure_2_11(args.out_dir, args.dpi)

    e1 = ROOT / "outputs/ablation_e1.json"
    figure_3_2_e1_accuracy(e1, args.out_dir, args.dpi)
    figure_3_3_e1_errors(e1, args.out_dir, args.dpi)

    run("make_challenge_figure.py", "--out", str(args.out_dir / "figure_4_2_challenge_compare.png"), "--dpi", str(args.dpi))
    geometry = ROOT / "outputs/report_inputs/stn_geometry_check.json"
    figure_4_3_geometry_check(geometry, args.out_dir, args.dpi)

    print(f"\n检查版图片已输出至：{args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
