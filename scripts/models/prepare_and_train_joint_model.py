#!/usr/bin/env python3
"""CarPal 车辆 + 车牌联合检测模型（JOINT_2 / JOINT_5）数据准备、微调训练与 .ms 一键导出脚本。

支持两种数据源准备方式：
1. 从 CCPD 图像目录解析文件名中的车牌矩形框作为 license_plate(1)，并利用预训练 yolov8n 自动生成 vehicle(0) 伪标注；
2. 直接接入已标注好的 YOLO 格式联合数据集（指定 --data-yaml），直接微调并导出为 NPU 友好的 6 头 NHWC .ms 模型。
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable


_COCO_VEHICLE_IDS = {2, 3, 5, 7}


def parse_ccpd_plate_bbox(filename: str, img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    """解析 CCPD 文件名中编码的车牌边界框，并转换为 YOLO 归一化 (cx, cy, w, h)。

    CCPD 典型文件名格式：
      <area>-<tilt>-<x1,y1_x2,y2>-<4顶点>-<车牌字符索引>-<亮度>-<模糊度>.jpg
    """
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) < 4 or img_w <= 0 or img_h <= 0:
        return None
    bbox_field = parts[2]
    corners = bbox_field.split("_")
    if len(corners) != 2:
        return None
    try:
        x1_str, y1_str = corners[0].split("&") if "&" in corners[0] else corners[0].split(",")
        x2_str, y2_str = corners[1].split("&") if "&" in corners[1] else corners[1].split(",")
        x1 = max(0.0, min(float(img_w), float(x1_str)))
        y1 = max(0.0, min(float(img_h), float(y1_str)))
        x2 = max(0.0, min(float(img_w), float(x2_str)))
        y2 = max(0.0, min(float(img_h), float(y2_str)))
    except ValueError:
        return None

    left, right = min(x1, x2), max(x1, x2)
    top, bottom = min(y1, y2), max(y1, y2)
    bw = right - left
    bh = bottom - top
    if bw < 6.0 or bh < 4.0:
        return None

    cx = (left + right) * 0.5 / img_w
    cy = (top + bottom) * 0.5 / img_h
    nw = bw / img_w
    nh = bh / img_h
    return (cx, cy, nw, nh)


def _iter_images(image_dir: Path) -> Iterable[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for path in sorted(image_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def prepare_ccpd_joint_dataset(
    ccpd_dir: Path,
    dataset_out: Path,
    base_weights: str,
    val_ratio: float = 0.15,
    max_images: int = 0,
    seed: int = 42,
) -> Path:
    """将 CCPD 图像转化为 2 类 YOLO 联合数据集（0=vehicle, 1=license_plate）。"""
    import cv2
    from ultralytics import YOLO

    images = list(_iter_images(ccpd_dir))
    if not images:
        raise RuntimeError(f"CCPD 目录未找到任何图像文件: {ccpd_dir}")

    rng = random.Random(seed)
    rng.shuffle(images)
    if max_images > 0:
        images = images[:max_images]

    for split in ("train", "val"):
        (dataset_out / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_out / "labels" / split).mkdir(parents=True, exist_ok=True)

    pseudo_detector = YOLO(base_weights)
    val_count = max(1, int(len(images) * val_ratio)) if len(images) > 1 else 0
    kept = 0

    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        plate_box = parse_ccpd_plate_bbox(img_path.name, w, h)
        if plate_box is None:
            continue

        split = "val" if idx < val_count else "train"
        dst_img = dataset_out / "images" / split / f"{idx:06d}{img_path.suffix.lower()}"
        dst_lbl = dataset_out / "labels" / split / f"{idx:06d}.txt"
        shutil.copy2(img_path, dst_img)

        lines: list[str] = []
        pred = pseudo_detector.predict(source=img, verbose=False, conf=0.35)
        if pred and pred[0].boxes is not None:
            boxes = pred[0].boxes
            cls_ids = boxes.cls.tolist()
            xywhn = boxes.xywhn.tolist()
            for cls_f, box_norm in zip(cls_ids, xywhn):
                if int(cls_f) in _COCO_VEHICLE_IDS:
                    cx, cy, bw, bh = box_norm
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        px, py, pw, ph = plate_box
        lines.append(f"1 {px:.6f} {py:.6f} {pw:.6f} {ph:.6f}")
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        kept += 1

    if kept == 0:
        raise RuntimeError("未能从 CCPD 目录解析出任何有效车牌样本，请检查文件名格式。")

    data_yaml = dataset_out / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {dataset_out.resolve()}",
                "train: images/train",
                "val: images/val",
                "nc: 2",
                "names:",
                "  0: vehicle",
                "  1: license_plate",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[数据准备] 已生成 JOINT_2 数据集: 有效样本={kept}，配置={data_yaml}")
    return data_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CarPal 车辆 + 车牌联合检测模型准备、微调训练与 MindSpore Lite 导出脚本。"
    )
    parser.add_argument("--ccpd-dir", default="", help="CCPD 图片目录（将自动解析车牌框并伪标注车辆）")
    parser.add_argument("--data-yaml", default="", help="已有 YOLO 联合数据集 data.yaml 路径（优先于 --ccpd-dir）")
    parser.add_argument("--dataset-out", default="/tmp/carpal_joint_dataset", help="CCPD 转换输出目录")
    parser.add_argument("--max-images", type=int, default=0, help="限制最多处理图像数量（0 表示全部）")
    parser.add_argument("--base-model", default="yolov8n.pt", help="微调基础权重（默认：yolov8n.pt）")
    parser.add_argument("--epochs", type=int, default=50, help="微调训练轮数（默认：50）")
    parser.add_argument("--imgsz", type=int, default=480, help="训练与导出输入边长（默认：480）")
    parser.add_argument("--batch", type=int, default=16, help="训练批大小（默认：16）")
    parser.add_argument("--device", default="", help="训练设备，如 cpu 或 0（默认自动选择）")
    parser.add_argument("--project-dir", default="/tmp/carpal_joint_runs", help="训练输出工作目录")
    parser.add_argument("--output-name", default="vehicle_plate", help="导出 .ms 模型名称前缀（默认：vehicle_plate）")
    parser.add_argument("--model-schema", choices=["auto", "joint2", "joint5", "plate1"], default="joint2", help="导出模型 Schema（默认：joint2）")
    parser.add_argument("--skip-export", action="store_true", help="仅训练不调用 export_yolov8_ms.sh 导出 .ms")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    if not args.data_yaml and not args.ccpd_dir:
        print("[错误] 请至少指定 --data-yaml 或 --ccpd-dir 之一。", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    if args.data_yaml:
        data_yaml = Path(args.data_yaml).expanduser().resolve()
        if not data_yaml.is_file():
            print(f"[错误] 找不到 data.yaml: {data_yaml}", file=sys.stderr)
            return 1
    else:
        ccpd_dir = Path(args.ccpd_dir).expanduser().resolve()
        data_yaml = prepare_ccpd_joint_dataset(
            ccpd_dir=ccpd_dir,
            dataset_out=Path(args.dataset_out).expanduser().resolve(),
            base_weights=args.base_model,
            max_images=args.max_images,
        )

    print(f"[联合训练] 开始基于 {args.base_model} 微调 | data={data_yaml} | imgsz={args.imgsz} | epochs={args.epochs}")
    model = YOLO(args.base_model)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(Path(args.project_dir).expanduser().resolve()),
        "name": args.output_name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"
    if not best_pt.is_file():
        print(f"[错误] 训练完成但未找到权重文件: {results.save_dir}", file=sys.stderr)
        return 1

    print(f"[联合训练] 权重训练完成: {best_pt}")
    if args.skip_export:
        return 0

    export_sh = script_dir / "export_yolov8_ms.sh"
    cmd = [
        "bash",
        str(export_sh),
        "--model",
        str(best_pt),
        "--output-name",
        args.output_name,
        "--imgsz",
        str(args.imgsz),
        "--precision",
        "fp32",
        "--input-format",
        "NHWC",
        "--raw-head",
        "--model-schema",
        args.model_schema,
    ]
    print(f"[联合导出] 执行转换: {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=os.environ.copy())
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
