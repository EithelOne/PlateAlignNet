# 从完整 CCPD base 抽样生成识别清单（用于识别数据扩充实验）
"""与 ccpd_parser 生成逻辑一致，但从完整 base 抽样 N 张，写 samples.jsonl + summary.json。
用法：python scripts/make_recognition_manifest.py --n 10000 --out data/ccpd_manifest_base_large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ccpd_parser import (  # noqa: E402
    ParseError,
    build_manifest,
    parse_sample,
    check_sample,
)

IMG_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main() -> int:
    parser = argparse.ArgumentParser(description="从完整 base 抽样生成识别清单")
    parser.add_argument("--src", type=Path, default=ROOT / "data/CCPD2019/ccpd_base")
    parser.add_argument("--out", type=Path, default=ROOT / "data/ccpd_manifest_base_large")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    files = [p for p in sorted(args.src.glob("*")) if p.suffix.lower() in IMG_SUFFIXES]
    random.seed(args.seed)
    random.shuffle(files)
    chosen = files[: args.n]

    samples = []
    issues = []
    for path in chosen:
        try:
            sample = parse_sample(path)
            problems = check_sample(sample)
            if problems:
                issues.append((path, "；".join(problems)))
                continue
            samples.append(sample)
        except ParseError as exc:
            issues.append((path, str(exc)))

    from src.data.ccpd_parser import ParseIssue
    issue_objs = [ParseIssue(Path(p), r) for p, r in issues]
    summary = build_manifest(samples, issue_objs, args.out, root_label=args.src.as_posix())
    print(f"完成：抽取 {len(chosen)}，有效样本 {len(samples)}，异常 {len(issues)}")
    print(f"划分：{summary['by_split']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
