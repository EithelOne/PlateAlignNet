import argparse
import json
import os
from collections import Counter, defaultdict


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pick(rec, *keys, default=None):
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
    return default


def get_text(rec):
    return str(pick(rec, "text", "label", "plate", "plate_text", default=""))


def get_bbox(rec):
    b = pick(rec, "bbox", "box", "bbox_xyxy", default=None)
    if isinstance(b, dict):
        return (b.get("x1"), b.get("y1"), b.get("x2"), b.get("y2"))
    if isinstance(b, (list, tuple)) and len(b) == 4:
        return tuple(b)
    return None


def get_split(rec):
    return str(pick(rec, "split", "partition", "set", "data_split", default="unknown"))


def get_subset(rec):
    return str(pick(rec, "subset", "challenge", "category", "sub_set", default="base"))


def get_size(rec):
    w = pick(rec, "width", "img_w", "image_width", default=None)
    h = pick(rec, "height", "img_h", "image_height", default=None)
    if w is None or h is None:
        size = pick(rec, "image_size", "size", default=None)
        if isinstance(size, (list, tuple)) and len(size) == 2:
            w, h = size
    return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="outputs/data_stats.md")
    args = ap.parse_args()

    rows = load_jsonl(args.manifest)
    if not rows:
        print("manifest 为空")
        return

    print("字段示例:", list(rows[0].keys()))
    print("总样本数:", len(rows))

    # 按 split 分组统计
    stat = defaultdict(lambda: {
        "total": 0, "len7": 0, "len8": 0, "len_other": 0,
        "bbox_bad": 0, "coord_oob": 0, "corner_bad": 0,
    })
    seen_basename = Counter()
    seen_text_bbox = Counter()
    subset_counter = defaultdict(Counter)
    areas = []
    sizes = Counter()

    for rec in rows:
        sp = get_split(rec)
        s = stat[sp]
        s["total"] += 1

        text = get_text(rec)
        n = len(text)
        if n == 7:
            s["len7"] += 1
        elif n == 8:
            s["len8"] += 1
        else:
            s["len_other"] += 1

        bbox = get_bbox(rec)
        w, h = get_size(rec)
        if bbox is None:
            s["bbox_bad"] += 1
        else:
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                s["bbox_bad"] += 1
            else:
                if w is not None and h is not None:
                    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                        s["coord_oob"] += 1
                    areas.append(((x2 - x1) * (y2 - y1)) / (w * h))
                if w is not None and h is not None:
                    sizes[(w, h)] += 1

        corners = pick(rec, "corners", "points", "quad", default=None)
        if corners is not None and len(corners) != 4:
            s["corner_bad"] += 1

        img_path = str(pick(rec, "image_path", "path", "img_path", "image", default=""))
        base = os.path.basename(img_path)
        seen_basename[base] += 1
        seen_text_bbox[(text, bbox)] += 1

        subset_counter[sp][get_subset(rec)] += 1

    # 重复统计
    dup_basename = sum(c - 1 for c in seen_basename.values() if c > 1)
    dup_text_bbox = sum(c - 1 for c in seen_text_bbox.values() if c > 1)

    # 输出 Markdown
    lines = []
    lines.append("### 数据划分与子集登记表\n")
    lines.append("| 划分 | 总样本数 | 7位 | 8位 | 其他长度 | bbox异常 | 坐标越界 | 角点异常 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for sp in sorted(stat):
        s = stat[sp]
        lines.append(
            f"| {sp} | {s['total']} | {s['len7']} | {s['len8']} | {s['len_other']} "
            f"| {s['bbox_bad']} | {s['coord_oob']} | {s['corner_bad']} |"
        )
    total = {k: sum(s[k] for s in stat.values()) for k in next(iter(stat.values()))}
    lines.append(
        f"| **合计** | {total['total']} | {total['len7']} | {total['len8']} | {total['len_other']} "
        f"| {total['bbox_bad']} | {total['coord_oob']} | {total['corner_bad']} |"
    )

    lines.append("\n### 子集分布\n")
    lines.append("| 划分 | 子集 | 样本数 |")
    lines.append("|---|---|---:|")
    for sp in sorted(subset_counter):
        for sub, c in subset_counter[sp].most_common():
            lines.append(f"| {sp} | {sub} | {c} |")

    lines.append("\n### 重复检查与尺寸\n")
    lines.append(f"- 按文件名 basename 重复数：{dup_basename}")
    lines.append(f"- 按 (文本, bbox) 重复数：{dup_text_bbox}")
    if areas:
        areas_sorted = sorted(areas)
        n = len(areas_sorted)
        lines.append(
            f"- 车牌面积占比：min={areas_sorted[0]:.4f}, "
            f"median={areas_sorted[n // 2]:.4f}, max={areas_sorted[-1]:.4f}"
        )
    if sizes:
        lines.append(f"- 图像尺寸种类数：{len(sizes)}；最常见 3 种：{sizes.most_common(3)}")

    out_text = "\n".join(lines)
    print("\n" + out_text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(out_text + "\n")
    print(f"\n已写出：{args.out}")


if __name__ == "__main__":
    main()