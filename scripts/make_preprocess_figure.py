import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.report_figures.common import PALETTE, configure_style


def load_first(manifest):
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                return json.loads(line)
    raise RuntimeError("manifest 为空")


def resolve_path(image_root, p):
    candidates = []
    if os.path.isabs(p):
        candidates.append(p)
    else:
        candidates.append(os.path.join(image_root, p))
        if p.startswith("data/"):
            candidates.append(os.path.join(image_root, p[len("data/"):]))
        candidates.append(os.path.join(image_root, os.path.basename(p)))
    for c in candidates:
        if os.path.exists(c):
            return c
    raise RuntimeError(
        "找不到图像，尝试过：\n" + "\n".join(candidates) +
        "\n请检查 --image-root 或 manifest 中的 image_path"
    )


def crop_with_margin(img, bbox, margin=0.05):
    w, h = img.size  # PIL: (width, height)
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin, bh * margin
    nx1 = int(max(0, np.floor(x1 - mx)))
    ny1 = int(max(0, np.floor(y1 - my)))
    nx2 = int(min(w, np.ceil(x2 + mx)))
    ny2 = int(min(h, np.ceil(y2 + my)))
    crop = img.crop((nx1, ny1, nx2, ny2))
    return crop, (nx1, ny1, nx2, ny2)


def main():
    ap = argparse.ArgumentParser()
    root = ROOT
    ap.add_argument("--manifest", default=os.path.join(root, "data/ccpd_manifest_base/samples.jsonl"))
    ap.add_argument("--image-root", default=root)
    ap.add_argument("--out", default=os.path.join(root, "outputs/report_figures/fig_preprocess.png"))
    ap.add_argument("--margin", type=float, default=0.05)
    args = ap.parse_args()

    configure_style()
    rec = load_first(args.manifest)
    img_path = resolve_path(args.image_root, rec["image_path"])

    img = Image.open(img_path).convert("RGB")

    bbox = rec["bbox"]
    if isinstance(bbox, dict):
        bbox = (bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"])
    x1, y1, x2, y2 = bbox

    crop, crop_box = crop_with_margin(img, bbox, args.margin)

    # PIL resize 参数是 (width, height) -> (94, 24)
    resized = crop.resize((94, 24), Image.BILINEAR)

    # 模拟 prepare_plate_image 的 [-1,1] 归一化，再映射回 [0,1] 仅用于显示
    arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    norm_vis = np.clip((arr + 1.0) / 2.0, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))

    ax = axes[0]
    ax.imshow(np.asarray(img))
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                           fill=False, edgecolor=PALETTE["green"], linewidth=2.5))
    ax.add_patch(Rectangle((crop_box[0], crop_box[1]),
                           crop_box[2] - crop_box[0], crop_box[3] - crop_box[1],
                           fill=False, edgecolor=PALETTE["orange"], linewidth=2, linestyle="--"))
    ax.set_title(
        "原图与定位框",
        fontsize=15,
    )
    ax.axis("off")

    ax = axes[1]
    ax.imshow(np.asarray(crop))
    ax.set_title("边界扩展裁剪", fontsize=15, color=PALETTE["ink"], pad=12)
    ax.axis("off")

    ax = axes[2]
    ax.imshow(np.asarray(resized))
    ax.set_title(r"缩放至 $94\times24$", fontsize=15, color=PALETTE["ink"], pad=12)
    ax.axis("off")

    ax = axes[3]
    ax.imshow(norm_vis)
    ax.set_title(r"归一化至 $[-1,1]$", fontsize=15, color=PALETTE["ink"], pad=12)
    ax.axis("off")

    fig.tight_layout(pad=1.8)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"已写出：{args.out}")
    print(f"原图尺寸：{img.size[0]}x{img.size[1]}  bbox={bbox}  crop_box={crop_box}")


if __name__ == "__main__":
    main()
