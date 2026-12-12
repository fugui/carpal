#!/usr/bin/env python3
"""校验 MindSpore Lite (.ms) 模型体积、数值精度对齐及 CPU 推理耗时，并生成端侧元信息文件。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


_MAX_MODEL_SIZE_BYTES = 30 * 1024 * 1024  # AGENTS.md 红线：禁止 >30 MB 未量化大模型打入 HAP
_COCO_VEHICLE_CLASS_IDS = {
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
}
_SCHEMA_CLASS_NAMES = {
    "COCO_80": {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
    "JOINT_2": {0: "vehicle", 1: "license_plate"},
    "JOINT_5": {0: "car", 1: "motorcycle", 2: "bus", 3: "truck", 4: "license_plate"},
    "PLATE_1": {0: "license_plate"},
}


def _infer_model_schema(onnx_outputs: list[dict[str, Any]], explicit_schema: str) -> str:
    """根据显式参数或 ONNX 输出形状推断 CarPal ModelClassSchema。"""
    schema_map = {
        "coco80": "COCO_80",
        "joint2": "JOINT_2",
        "joint5": "JOINT_5",
        "plate1": "PLATE_1",
    }
    if explicit_schema != "auto" and explicit_schema in schema_map:
        return schema_map[explicit_schema]

    num_classes = 80
    if len(onnx_outputs) >= 6:
        for out in onnx_outputs:
            shape = [int(d) for d in out.get("shape", [])]
            if len(shape) == 4 and shape[0] == 1 and shape[1] != 64:
                num_classes = shape[1]
                break
    elif len(onnx_outputs) >= 1:
        shape = [int(d) for d in onnx_outputs[0].get("shape", [])]
        non_unit = [int(d) for d in shape if int(d) != 1]
        if len(non_unit) == 2:
            num_classes = min(non_unit[0], non_unit[1]) - 4

    if num_classes == 1:
        return "PLATE_1"
    if num_classes == 2:
        return "JOINT_2"
    if num_classes == 5:
        return "JOINT_5"
    return "COCO_80"


def _sha256_file(path: Path) -> str:
    """计算文件 SHA-256 校验和。"""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_float(pattern: str, text: str) -> float | None:
    """从 benchmark 标准输出中提取浮点指标。"""
    match = re.search(pattern, text)
    if not match:
        return None
    return float(match.group(1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 ONNXRuntime 参考输出与 MindSpore Lite benchmark 对齐验证 .ms 模型。"
    )
    parser.add_argument("--onnx", required=True, help="ONNX 模型文件路径")
    parser.add_argument("--ms", required=True, help="待验证的 .ms 模型文件路径")
    parser.add_argument("--benchmark-bin", required=True, help="MindSpore Lite benchmark 可执行文件路径")
    parser.add_argument("--runtime-lib-dir", required=True, help="MindSpore Lite runtime/lib 目录")
    parser.add_argument("--glog-lib-dir", default="", help="MindSpore Lite runtime/third_party/glog 目录")
    parser.add_argument("--meta-in", required=True, help="export_onnx.py 生成的中间元信息 JSON 路径")
    parser.add_argument("--meta-out", required=True, help="最终输出到模型目录的元信息 JSON 路径")
    parser.add_argument("--work-dir", required=True, help="校验临时文件目录")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16", help="转换精度（默认：fp16）")
    parser.add_argument("--input-format", choices=["NCHW", "NHWC"], default="NCHW", help="输入张量排布（默认：NCHW）")
    parser.add_argument(
        "--model-schema",
        choices=["auto", "coco80", "joint2", "joint5", "plate1"],
        default="auto",
        help="模型类别 Schema（默认：auto 自动由输出通道推断）",
    )
    parser.add_argument("--mslite-version", required=True, help="使用的 MindSpore Lite 版本号")
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=None,
        help="最小余弦相似度门禁（默认：fp16 为 0.999，fp32 为 0.9999）",
    )
    parser.add_argument("--skip-verify", action="store_true", help="跳过 benchmark 精度/耗时验证，仅生成元信息")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    onnx_path = Path(args.onnx).expanduser().resolve()
    ms_path = Path(args.ms).expanduser().resolve()
    benchmark_bin = Path(args.benchmark_bin).expanduser().resolve()
    runtime_lib_dir = Path(args.runtime_lib_dir).expanduser().resolve()
    glog_lib_dir = (
        Path(args.glog_lib_dir).expanduser().resolve()
        if args.glog_lib_dir
        else (runtime_lib_dir.parent / "third_party" / "glog").resolve()
    )
    meta_in_path = Path(args.meta_in).expanduser().resolve()
    meta_out_path = Path(args.meta_out).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()

    if not ms_path.is_file():
        print(f"[错误] 未找到 .ms 模型文件: {ms_path}", file=sys.stderr)
        return 1

    file_size_bytes = ms_path.stat().st_size
    if file_size_bytes == 0:
        print(f"[错误] .ms 模型文件为空: {ms_path}", file=sys.stderr)
        return 1
    if file_size_bytes >= _MAX_MODEL_SIZE_BYTES:
        print(
            f"[错误] .ms 模型体积 {file_size_bytes / 1024 / 1024:.2f} MB 超过 30 MB 工程红线！",
            file=sys.stderr,
        )
        return 1

    sha256_hex = _sha256_file(ms_path)
    meta_in: dict[str, Any] = json.loads(meta_in_path.read_text(encoding="utf-8"))
    onnx_inputs = meta_in.get("onnxInputs", [])
    onnx_outputs = meta_in.get("onnxOutputs", [])
    if not onnx_inputs or not onnx_outputs:
        print("[错误] ONNX 元信息缺少输入或输出描述", file=sys.stderr)
        return 1

    nchw_shape = [int(d) for d in onnx_inputs[0]["shape"]]
    out_shape = [int(d) for d in onnx_outputs[0]["shape"]]
    if len(nchw_shape) == 4 and args.input_format == "NHWC":
        ms_input_shape = [nchw_shape[0], nchw_shape[2], nchw_shape[3], nchw_shape[1]]
    else:
        ms_input_shape = nchw_shape

    min_cosine = args.min_cosine if args.min_cosine is not None else (0.999 if args.precision == "fp16" else 0.9999)

    verification: dict[str, Any]
    if args.skip_verify:
        verification = {
            "status": "skipped",
            "cosineDistanceThreshold": min_cosine,
            "cosineDistance": None,
            "meanBiasPercent": None,
            "avgCpuLatencyMs": None,
        }
        print(f"[模型校验] 已按参数跳过 benchmark 数值校验: {ms_path.name}")
    else:
        if not onnx_path.is_file():
            print(f"[错误] 未找到 ONNX 文件: {onnx_path}", file=sys.stderr)
            return 1
        if not benchmark_bin.is_file():
            print(f"[错误] 未找到 MindSpore Lite benchmark 工具: {benchmark_bin}", file=sys.stderr)
            return 1

        work_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        test_input = rng.random(nchw_shape, dtype=np.float32)

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_in_name = sess.get_inputs()[0].name
        ort_out_names = [item.name for item in sess.get_outputs()]
        ort_outputs = [np.asarray(arr, dtype=np.float32) for arr in sess.run(None, {ort_in_name: test_input})]

        in_bin_path = work_dir / f"{ms_path.stem}.in.bin"
        calib_txt_path = work_dir / f"{ms_path.stem}.calib.txt"

        if len(nchw_shape) == 4 and args.input_format == "NHWC":
            np.transpose(test_input, (0, 2, 3, 1)).copy().tofile(in_bin_path)
        else:
            test_input.tofile(in_bin_path)

        with calib_txt_path.open("w", encoding="utf-8") as f:
            for ort_out_name, ref_output in zip(ort_out_names, ort_outputs):
                # converter_lite 保留 ONNX 原生输出排布（NCHW），直接按 ONNX 输出形状写入基准真值
                dims_str = " ".join(str(d) for d in ref_output.shape)
                f.write(f"{ort_out_name} {ref_output.ndim} {dims_str}\n")
                f.write(" ".join(f"{val:.7g}" for val in ref_output.ravel()))
                f.write("\n")

        env = os.environ.copy()
        lib_dirs = [str(runtime_lib_dir)]
        if glog_lib_dir.is_dir():
            lib_dirs.append(str(glog_lib_dir))
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev_ld] if prev_ld else []))

        print(f"[模型校验] 正在运行精度对齐校验 (layout={args.input_format}, cosine>={min_cosine})...")
        acc_cmd = [
            str(benchmark_bin),
            f"--modelFile={ms_path}",
            "--modelType=MindIR_Lite",
            f"--inDataFile={in_bin_path}",
            f"--benchmarkDataFile={calib_txt_path}",
            "--device=CPU",
            "--loopCount=1",
            "--warmUpLoopCount=1",
            "--accuracyThreshold=100",
            f"--cosineDistanceThreshold={min_cosine}",
        ]
        acc_res = subprocess.run(acc_cmd, env=env, capture_output=True, text=True)
        if acc_res.returncode != 0:
            print(acc_res.stdout, file=sys.stderr)
            print(acc_res.stderr, file=sys.stderr)
            print(f"[错误] MindSpore Lite 精度对齐失败（退出码 {acc_res.returncode}）", file=sys.stderr)
            return 1

        cosine_distance = _parse_float(r"Cosine distance of all nodes/tensors:\s*([0-9eE.+\-]+)", acc_res.stdout)
        mean_bias = _parse_float(r"Mean bias of all nodes/tensors:\s*([0-9eE.+\-]+)%", acc_res.stdout)
        if cosine_distance is None or cosine_distance < min_cosine:
            print(acc_res.stdout, file=sys.stderr)
            print(
                f"[错误] 余弦相似度未达标: cosine={cosine_distance} < {min_cosine}",
                file=sys.stderr,
            )
            return 1

        print("[模型校验] 正在测量 CPU 单帧推理基准耗时...")
        perf_cmd = [
            str(benchmark_bin),
            f"--modelFile={ms_path}",
            "--modelType=MindIR_Lite",
            "--device=CPU",
            "--loopCount=3",
            "--warmUpLoopCount=1",
        ]
        perf_res = subprocess.run(perf_cmd, env=env, capture_output=True, text=True)
        if perf_res.returncode != 0:
            print(perf_res.stdout, file=sys.stderr)
            print(perf_res.stderr, file=sys.stderr)
            print(f"[错误] MindSpore Lite 性能测试失败（退出码 {perf_res.returncode}）", file=sys.stderr)
            return 1

        avg_latency_ms = _parse_float(r"AvgRunTime\s*=\s*([0-9eE.+\-]+)\s*ms", perf_res.stdout)
        verification = {
            "status": "passed",
            "cosineDistanceThreshold": min_cosine,
            "cosineDistance": cosine_distance,
            "meanBiasPercent": mean_bias,
            "meanBiasNote": "YOLOv8 输出含大量接近 0 的背景类别 sigmoid 概率，逐元素相对误差偏高属正常现象，以余弦相似度作为对齐主指标。",
            "avgCpuLatencyMs": avg_latency_ms,
        }
        print(
            f"[模型校验] 精度校验通过: Cosine={cosine_distance:.8f} (阈值>={min_cosine}), "
            f"MeanBias={mean_bias}%, CPU AvgRunTime={avg_latency_ms} ms"
        )

    ms_output_shapes: list[list[int]] = [
        [int(d) for d in item["shape"]] for item in onnx_outputs
    ]
    model_schema = _infer_model_schema(onnx_outputs, args.model_schema)

    final_meta: dict[str, Any] = {
        "modelName": ms_path.stem,
        "sourceModel": meta_in.get("sourceModel"),
        "msliteVersion": args.mslite_version,
        "precision": args.precision,
        "opset": meta_in.get("opset"),
        "headMode": meta_in.get("headMode", "decoded_single_head"),
        "rawHeadStrides": meta_in.get("rawHeadStrides", []),
        "modelSchema": model_schema,
        "classNames": _SCHEMA_CLASS_NAMES.get(model_schema, {}),
        "fileName": ms_path.name,
        "fileSizeBytes": file_size_bytes,
        "fileSizeMB": round(file_size_bytes / 1024 / 1024, 3),
        "sha256": sha256_hex,
        "onnxInputs": onnx_inputs,
        "onnxOutputs": onnx_outputs,
        "msInputLayout": args.input_format,
        "msInputShape": ms_input_shape,
        "msOutputShape": ms_output_shapes[0] if len(ms_output_shapes) == 1 else ms_output_shapes,
        "cocoVehicleClassIds": _COCO_VEHICLE_CLASS_IDS,
        "patchesApplied": meta_in.get("patchesApplied", {}),
        "verification": verification,
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.write_text(json.dumps(final_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[模型校验] 元信息已写入: {meta_out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
