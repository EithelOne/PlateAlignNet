# 第2-5章 剩余报告配图一键生成入口
"""依次运行各章节脚本；待实验数据缺失时对应章节会明确跳过。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="一键生成第2-5章剩余报告配图")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "report_figures")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    scripts = [
        "make_chapter2_remaining_figures.py",
        "make_chapter3_figures.py",
        "make_chapter4_figures.py",
        "make_chapter5_figures.py",
    ]
    for script in scripts:
        command = [
            sys.executable,
            str(ROOT / "scripts" / script),
            "--out-dir",
            str(args.out_dir),
            "--dpi",
            str(args.dpi),
        ]
        print(f"\n[运行] {' '.join(command)}")
        subprocess.run(command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
