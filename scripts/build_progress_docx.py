#!/usr/bin/env python3
"""Build the progress report DOCX from its Markdown source."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from build_report_docx import CoverSpec, ROOT, build_document

MD_PATH = ROOT / "docs" / "提交报告" / "人工智能导论_进展报告.md"
DOCX_PATH = ROOT / "docs" / "提交报告" / "人工智能导论_进展报告.docx"


def _front_matter(md_text: str) -> dict[str, str]:
    """Read cover fields that precede the first level-two heading."""

    values: dict[str, str] = {}
    for line in md_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            break
        match = re.match(r"^([^：]+)：\s*(.+)$", stripped)
        if match:
            values[match.group(1).strip()] = match.group(2).strip()
    return values


def progress_cover(md_text: str) -> CoverSpec:
    values = _front_matter(md_text)
    required = ("项目题目", "所在学院", "项目组长", "小组成员", "开题时间")
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"进展报告 Markdown 缺少封面字段：{', '.join(missing)}")

    # The parenthetical explains the template date in Markdown but is not part
    # of the value displayed on the formal cover.
    opening_date = re.sub(r"（[^）]*）\s*$", "", values["开题时间"]).strip()
    return CoverSpec(
        top_line="《人工智能导论》课程项目",
        report_line="进  展  报  告",
        fields=(
            ("项  目  题  目", values["项目题目"]),
            ("所  在  学  院", values["所在学院"]),
            ("项  目  组  长", values["项目组长"]),
            ("小  组  成  员", values["小组成员"]),
            ("开  题  时  间", opening_date),
        ),
    )


def build(output_path: Path = DOCX_PATH) -> Path:
    md_text = MD_PATH.read_text(encoding="utf-8")
    return build_document(MD_PATH, output_path, progress_cover(md_text))


def main() -> int:
    parser = argparse.ArgumentParser(description="从 Markdown 生成课程项目进展报告 DOCX")
    parser.add_argument("--output", type=Path, default=DOCX_PATH)
    args = parser.parse_args()
    output = build(args.output)
    print(f"已写入：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
