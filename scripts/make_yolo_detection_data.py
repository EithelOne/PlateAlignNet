# CCPD → YOLO 检测格式转换：解析文件名 bbox → labels txt + 目录结构
"""从 CCPD base 抽样生成 YOLOv8 检测训练数据（单类 plate）。
图片用符号链接指向原图（不复制），labels 写成归一化 YOLO 格式。
输出 data/yolo_detect/{images,labels}/{train,val} + data.yaml
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ccpd_parser import ParseError, parse_ccpd_filename  # noqa: E402

IMG_W, IMG_H = 720, 1160  # CCPD base 统一尺寸


def write_label(bbox, out_path: Path, img_w: int = IMG_W, img_h: int = IMG_H) -> None:
    x_center = (bbox.x1 + bbox.x2) / 2 / img_w
    y_center = (bbox.y1 + bbox.y2) / 2 / img_h
    width = (bbox.x2 - bbox.x1) / img_w
    height = (bbox.y2 - bbox.y1) / img_h
    out_path.write_text(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="CCPD → YOLO 检测数据")
    parser.add_argument("--src", type=Path, default=ROOT / "data/CCPD2019/ccpd_base")
    parser.add_argument("--out", type=Path, default=ROOT / "data/yolo_detect")
    parser.add_argument("--train-n", type=int, default=20000)
    parser.add_argument("--val-n", type=int, default=2000)
    args = parser.parse_args()

    files = sorted(args.src.glob("*.jpg"))
    random.seed(42)
    random.shuffle(files)
    splits = {"train": files[: args.train_n], "val": files[args.train_n : args.train_n + args.val_n]}

    # 清空旧数据，避免上一次抽样残留
    for sub in ("images", "labels"):
        shutil.rmtree(args.out / sub, ignore_errors=True)

    failed = 0
    for split, flist in splits.items():
        img_dir = args.out / "images" / split
        lbl_dir = args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for f in flist:
            link = img_dir / f.name
            if not link.exists():
                try:
                    link.symlink_to(f.resolve())
                except OSError:
                    shutil.copy2(f, link)
            try:
                fields = parse_ccpd_filename(f.name)
                write_label(fields["bbox"], lbl_dir / (f.stem + ".txt"))
            except ParseError:
                failed += 1

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: plate\n",
        encoding="utf-8",
    )
    print(f"完成：train={len(splits['train'])} val={len(splits['val'])} 解析失败={failed}")
    print(f"输出：{args.out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
