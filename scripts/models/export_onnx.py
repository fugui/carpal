#!/usr/bin/env python3
"""将 YOLO 模型（默认 yolov8n）导出为静态尺寸、无内置 NMS 的 ONNX 模型，并进行 MindSpore Lite 兼容修补与校验。"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from ultralytics import YOLO


# ONNX TensorProto 数据类型映射表，便于输出可读元信息
_ONNX_DTYPE_MAP: dict[int, str] = {
    TensorProto.FLOAT: "float32",
    TensorProto.UINT8: "uint8",
    TensorProto.INT8: "int8",
    TensorProto.UINT16: "uint16",
    TensorProto.INT16: "int16",
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int64",
    TensorProto.BOOL: "bool",
    TensorProto.FLOAT16: "float16",
    TensorProto.DOUBLE: "float64",
}

_EQUIV_DIFF_THRESHOLD = 1e-3


def _parse_tensor_info(value_info: onnx.ValueInfoProto) -> dict[str, Any]:
    """提取 ONNX 输入/输出张量的名称、数据类型与静态维度。"""
    tensor_type = value_info.type.tensor_type
    elem_type = _ONNX_DTYPE_MAP.get(tensor_type.elem_type, f"unknown({tensor_type.elem_type})")
    dims: list[int | str] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(str(dim.dim_param))
        else:
            dims.append("?")
    return {
        "name": value_info.name,
        "dtype": elem_type,
        "shape": dims,
    }


def _get_main_opset(model: onnx.ModelProto) -> int:
    """获取 ONNX 默认（ai.onnx）域的 opset 版本号。"""
    for imp in model.opset_import:
        if imp.domain in ("", "ai.onnx"):
            return int(imp.version)
    return 12


def _get_attr_ints(node: onnx.NodeProto, name: str) -> list[int] | None:
    """读取 ONNX 节点整数列表属性。"""
    for attr in node.attribute:
        if attr.name == name:
            return [int(v) for v in attr.ints]
    return None


def _get_attr_int(node: onnx.NodeProto, name: str, default: int) -> int:
    """读取 ONNX 节点标量整数属性。"""
    for attr in node.attribute:
        if attr.name == name:
            return int(attr.i)
    return default


def patch_onnx_for_mslite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, int]]:
    """对 ONNX 图做 100% 数学等价修补，以兼容 MindSpore Lite 2.2.x converter_lite：
    1. 移除 MaxPool / AveragePool 上值为全 1 的默认 dilations 属性；
    2. 将 DFL 头中 1x1 无 bias 常量权重 Conv 原地替换为 Mul + ReduceSum（避免 InferShape 格式传播报错）。
    """
    patched = copy.deepcopy(model)
    graph = patched.graph
    main_opset = _get_main_opset(patched)

    stripped_pool_dilations = 0
    replaced_dfl_conv = 0

    init_map = {init.name: init for init in graph.initializer}
    existing_names = (
        {init.name for init in graph.initializer}
        | {inp.name for inp in graph.input}
        | {out.name for out in graph.output}
    )
    for node in graph.node:
        existing_names.update(node.input)
        existing_names.update(node.output)

    new_nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        # 修复 1：剥离 MaxPool / AveragePool 的默认 dilations=[1, 1]
        if node.op_type in ("MaxPool", "AveragePool"):
            for attr in list(node.attribute):
                if attr.name == "dilations" and len(attr.ints) > 0 and all(int(v) == 1 for v in attr.ints):
                    node.attribute.remove(attr)
                    stripped_pool_dilations += 1
            new_nodes.append(node)
            continue

        # 修复 2：识别并等价替换 YOLOv8 DFL 1x1 无 bias Conv
        if (
            node.op_type == "Conv"
            and len(node.input) == 2
            and "dfl" in node.name.lower()
            and node.input[1] in init_map
            and _get_attr_int(node, "group", 1) == 1
            and _get_attr_ints(node, "kernel_shape") in (None, [1, 1])
            and _get_attr_ints(node, "strides") in (None, [1, 1])
            and _get_attr_ints(node, "pads") in (None, [0, 0, 0, 0])
        ):
            weight_arr = numpy_helper.to_array(init_map[node.input[1]])
            if weight_arr.ndim == 4 and weight_arr.shape[0] == 1 and weight_arr.shape[2] == 1 and weight_arr.shape[3] == 1:
                x_name = node.input[0]
                w_name = node.input[1]
                y_name = node.output[0]

                mul_out = f"{y_name}_dfl_mul"
                while mul_out in existing_names:
                    mul_out += "_1"
                existing_names.add(mul_out)

                mul_node = helper.make_node(
                    "Mul",
                    inputs=[x_name, w_name],
                    outputs=[mul_out],
                    name=f"{node.name}_mul",
                )

                if main_opset <= 12:
                    reduce_node = helper.make_node(
                        "ReduceSum",
                        inputs=[mul_out],
                        outputs=[y_name],
                        name=f"{node.name}_reducesum",
                        axes=[1],
                        keepdims=1,
                    )
                else:
                    axes_name = f"{node.name}_reducesum_axes"
                    while axes_name in existing_names:
                        axes_name += "_1"
                    existing_names.add(axes_name)
                    axes_tensor = numpy_helper.from_array(np.array([1], dtype=np.int64), name=axes_name)
                    graph.initializer.append(axes_tensor)
                    reduce_node = helper.make_node(
                        "ReduceSum",
                        inputs=[mul_out, axes_name],
                        outputs=[y_name],
                        name=f"{node.name}_reducesum",
                        keepdims=1,
                    )

                new_nodes.extend([mul_node, reduce_node])
                replaced_dfl_conv += 1
                continue

        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)

    stats = {
        "strippedPoolDilationsCount": stripped_pool_dilations,
        "replacedDflConvCount": replaced_dfl_conv,
    }
    return patched, stats


def verify_onnx_equivalence(
    orig_bytes: bytes,
    patched_bytes: bytes,
    inputs: list[dict[str, Any]],
) -> float:
    """使用 onnxruntime 对比修补前后 ONNX 模型在随机输入上的最大绝对误差。"""
    rng = np.random.default_rng(42)
    feed: dict[str, np.ndarray] = {}
    for inp in inputs:
        shape = [int(d) for d in inp["shape"]]
        feed[inp["name"]] = rng.random(shape, dtype=np.float32)

    sess_orig = ort.InferenceSession(orig_bytes, providers=["CPUExecutionProvider"])
    sess_patched = ort.InferenceSession(patched_bytes, providers=["CPUExecutionProvider"])

    outs_orig = sess_orig.run(None, feed)
    outs_patched = sess_patched.run(None, feed)

    max_abs_diff = 0.0
    for a, b in zip(outs_orig, outs_patched):
        diff = float(np.max(np.abs(a - b)))
        if diff > max_abs_diff:
            max_abs_diff = diff
    return max_abs_diff


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="导出静态输入、无内置 NMS 的 YOLO ONNX 模型，执行 MindSpore Lite 兼容修补并生成图结构元信息。"
    )
    parser.add_argument(
        "--model",
        default="yolov8n",
        help="源模型名称、.pt 路径或已有 .onnx 路径（默认：yolov8n）",
    )
    parser.add_argument(
        "--output-onnx",
        required=True,
        help="导出的 ONNX 目标文件路径",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="固定静态输入边长（默认：640）",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset 版本（默认：12，兼顾 MindSpore Lite 算子兼容性）",
    )
    parser.add_argument(
        "--work-dir",
        required=True,
        help="临时下载与导出工作目录（避免污染代码仓库）",
    )
    parser.add_argument(
        "--meta-out",
        required=True,
        help="输出的 ONNX 阶段元信息 JSON 路径",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    work_dir = Path(args.work_dir).expanduser().resolve()
    output_onnx = Path(args.output_onnx).expanduser().resolve()
    meta_out = Path(args.meta_out).expanduser().resolve()

    work_dir.mkdir(parents=True, exist_ok=True)
    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)

    candidate_path = Path(args.model).expanduser()
    if candidate_path.suffix.lower() == ".onnx":
        if not candidate_path.is_file():
            print(f"[错误] 指定的 ONNX 文件不存在: {candidate_path}", file=sys.stderr)
            return 1
        raw_onnx_path = candidate_path.resolve()
        source_model_label = raw_onnx_path.name
        print(f"[ONNX导出] 直接使用已有 ONNX 进行校验与修补: {raw_onnx_path}")
    else:
        if candidate_path.exists():
            model_ref = str(candidate_path.resolve())
            source_model_label = candidate_path.name
        else:
            model_name = args.model if args.model.endswith(".pt") else f"{args.model}.pt"
            cached_pt = work_dir / model_name
            model_ref = str(cached_pt) if cached_pt.exists() else model_name
            source_model_label = model_name

        print(f"[ONNX导出] 源模型: {model_ref} | imgsz={args.imgsz} | opset={args.opset}")
        print(f"[ONNX导出] 工作目录: {work_dir}")

        # 切换工作目录至缓存区，确保权重下载与临时产物不落入仓库根目录
        prev_cwd = Path.cwd()
        os.chdir(work_dir)
        try:
            model = YOLO(model_ref)
            exported_path_str = model.export(
                format="onnx",
                imgsz=args.imgsz,
                opset=args.opset,
                simplify=True,
                dynamic=False,
                nms=False,
            )
            exported_path = Path(exported_path_str)
            if not exported_path.is_absolute():
                exported_path = (work_dir / exported_path).resolve()
            else:
                exported_path = exported_path.resolve()
        finally:
            os.chdir(prev_cwd)

        if not exported_path.is_file():
            print(f"[错误] 未找到导出的 ONNX 文件: {exported_path}", file=sys.stderr)
            return 1

        raw_onnx_path = work_dir / f"{output_onnx.stem}.raw.onnx"
        if exported_path != raw_onnx_path:
            shutil.copy2(exported_path, raw_onnx_path)

    # 加载原始 ONNX 并检验基础输入输出与算子
    orig_model = onnx.load(str(raw_onnx_path))
    onnx.checker.check_model(orig_model)

    orig_inputs = [_parse_tensor_info(item) for item in orig_model.graph.input]
    for inp in orig_inputs:
        if any(not isinstance(dim, int) or dim <= 0 for dim in inp["shape"]):
            print(f"[错误] ONNX 输入存在非静态维度: {inp}", file=sys.stderr)
            return 1

    # 应用 MindSpore Lite 2.2.x 兼容修补并做等效性校验
    patched_model, patch_stats = patch_onnx_for_mslite(orig_model)
    onnx.checker.check_model(patched_model)

    orig_bytes = orig_model.SerializeToString()
    patched_bytes = patched_model.SerializeToString()
    max_abs_diff = verify_onnx_equivalence(orig_bytes, patched_bytes, orig_inputs)

    if max_abs_diff >= _EQUIV_DIFF_THRESHOLD:
        print(
            f"[错误] ONNX 修补后数值等效性校验失败：max_abs_diff={max_abs_diff:.6e} >= {_EQUIV_DIFF_THRESHOLD}",
            file=sys.stderr,
        )
        return 1

    onnx.save(patched_model, str(output_onnx))

    graph = patched_model.graph
    inputs = [_parse_tensor_info(item) for item in graph.input]
    outputs = [_parse_tensor_info(item) for item in graph.output]
    op_types = sorted({node.op_type for node in graph.node})
    opsets = [
        {"domain": imp.domain or "ai.onnx", "version": int(imp.version)}
        for imp in patched_model.opset_import
    ]

    if "NonMaxSuppression" in op_types:
        print(
            "[错误] 导出的 ONNX 图包含 NonMaxSuppression 算子，不符合 MindSpore Lite 外置后处理规范。",
            file=sys.stderr,
        )
        return 1

    meta: dict[str, Any] = {
        "sourceModel": source_model_label,
        "imgsz": args.imgsz,
        "opset": _get_main_opset(patched_model),
        "onnxPath": str(output_onnx),
        "onnxFileSizeBytes": output_onnx.stat().st_size,
        "onnxInputs": inputs,
        "onnxOutputs": outputs,
        "opsetImports": opsets,
        "nodeCount": len(graph.node),
        "opTypes": op_types,
        "patchesApplied": {
            **patch_stats,
            "equivalenceMaxAbsDiff": max_abs_diff,
        },
    }
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[ONNX导出] 修补完成: 去 MaxPool dilations={patch_stats['strippedPoolDilationsCount']} 处, "
        f"替换 DFL 1x1 Conv={patch_stats['replacedDflConvCount']} 处, "
        f"修补前后最大误差={max_abs_diff:.3e}"
    )
    print(f"[ONNX导出] 校验通过: {output_onnx} ({meta['onnxFileSizeBytes'] / 1024 / 1024:.2f} MB)")
    print(f"[ONNX导出] 输入张量: {inputs}")
    print(f"[ONNX导出] 输出张量: {outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
