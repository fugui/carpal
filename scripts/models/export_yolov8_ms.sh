#!/usr/bin/env bash
# CarPal（HarmonyOS NEXT）YOLOv8n -> ONNX -> MindSpore Lite (.ms) 一键导出、转换与精度校验脚本。
# 自动在仓库外缓存目录（$HOME/.cache/carpal-model-tools）安装 uv、Python 3.11 虚拟环境与 MindSpore Lite 工具包。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODEL="yolov8n"
OUTPUT_NAME=""
IMGSZ="640"
OPSET="12"
PRECISION="fp16"
INPUT_FORMAT="NCHW"
MSLITE_VERSION="2.2.14"
OUTPUT_DIR="$REPO_ROOT/entry/src/main/resources/rawfile/models"
TOOLS_DIR="${CARPAL_MODEL_TOOLS_DIR:-$HOME/.cache/carpal-model-tools}"
WORK_DIR=""
SKIP_VERIFY="false"
RAW_HEAD="false"
OPTIMIZE="general"
MODEL_SCHEMA="auto"

usage() {
  cat <<'EOF'
用法：
  ./scripts/models/export_yolov8_ms.sh [选项]

选项：
  --model <name|path>        源模型名称、.pt 路径或已有 .onnx 路径（默认：yolov8n）
  --output-name <name>       输出文件前缀名（默认从 --model 自动推导，如 yolov8n）
  --imgsz <int>              固定静态输入边长（默认：640）
  --opset <int>              ONNX opset 版本（默认：12）
  --precision <fp16|fp32>    转换精度，推荐 fp16（默认：fp16）
  --input-format <NCHW|NHWC> 输出 .ms 模型输入张量排布（默认：NCHW）
  --raw-head                 裁剪末尾 DFL/Softmax/Reshape 后处理，导出纯 CNN 6 输出 Raw-Head（推荐 NPU）
  --model-schema <schema>    类别 Schema：auto|coco80|joint2|joint5|plate1（默认：auto）
  --optimize <mode>          converter_lite 优化模式（默认：general）
  --mslite-version <ver>     MindSpore Lite 工具包版本（默认：2.2.14）
  --output-dir <dir>         产物输出目录（默认：entry/src/main/resources/rawfile/models）
  --tools-dir <dir>          工具与虚拟环境缓存目录（默认：$HOME/.cache/carpal-model-tools）
  --work-dir <dir>           中间下载与转换工作目录（默认：<tools-dir>/work）
  --skip-verify              跳过 benchmark 数值精度对齐与性能测试（仅校验体积与生成元信息）
  -h, --help                 显示本帮助信息

示例：
  ./scripts/models/export_yolov8_ms.sh
  ./scripts/models/export_yolov8_ms.sh --model yolov8n --imgsz 480 --precision fp32 --input-format NHWC --raw-head
  ./scripts/models/export_yolov8_ms.sh --model /path/to/vehicle_plate.pt --output-name vehicle_plate --imgsz 480 --precision fp32 --input-format NHWC --raw-head --model-schema joint2
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="${2:?缺少 --model 参数值}"
      shift 2
      ;;
    --output-name)
      OUTPUT_NAME="${2:?缺少 --output-name 参数值}"
      shift 2
      ;;
    --imgsz)
      IMGSZ="${2:?缺少 --imgsz 参数值}"
      shift 2
      ;;
    --opset)
      OPSET="${2:?缺少 --opset 参数值}"
      shift 2
      ;;
    --precision)
      PRECISION="${2:?缺少 --precision 参数值}"
      shift 2
      ;;
    --input-format)
      INPUT_FORMAT="${2:?缺少 --input-format 参数值}"
      shift 2
      ;;
    --mslite-version)
      MSLITE_VERSION="${2:?缺少 --mslite-version 参数值}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:?缺少 --output-dir 参数值}"
      shift 2
      ;;
    --tools-dir)
      TOOLS_DIR="${2:?缺少 --tools-dir 参数值}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2:?缺少 --work-dir 参数值}"
      shift 2
      ;;
    --skip-verify)
      SKIP_VERIFY="true"
      shift
      ;;
    --raw-head)
      RAW_HEAD="true"
      shift
      ;;
    --optimize)
      OPTIMIZE="${2:?缺少 --optimize 参数值}"
      shift 2
      ;;
    --model-schema)
      MODEL_SCHEMA="${2:?缺少 --model-schema 参数值}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[错误] 未知参数: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "$PRECISION" != "fp16" && "$PRECISION" != "fp32" ]]; then
  echo "[错误] --precision 仅支持 fp16 或 fp32，当前为: $PRECISION" >&2
  exit 1
fi

if [[ "$INPUT_FORMAT" != "NCHW" && "$INPUT_FORMAT" != "NHWC" ]]; then
  echo "[错误] --input-format 仅支持 NCHW 或 NHWC，当前为: $INPUT_FORMAT" >&2
  exit 1
fi

if [[ -z "$WORK_DIR" ]]; then
  WORK_DIR="$TOOLS_DIR/work"
fi

if [[ -z "$OUTPUT_NAME" ]]; then
  base_name="$(basename "$MODEL")"
  base_name="${base_name%.pt}"
  base_name="${base_name%.onnx}"
  OUTPUT_NAME="$base_name"
fi

mkdir -p "$TOOLS_DIR" "$WORK_DIR" "$OUTPUT_DIR"
export PATH="$HOME/.local/bin:$PATH"

echo "============================================================"
echo "[1/4] 检查并准备工具链与 Python 3.11 导出环境"
echo "============================================================"

if ! command -v uv >/dev/null 2>&1; then
  echo "[环境准备] 未检测到 uv，正在安装..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
echo "[环境准备] uv 版本: $(uv --version)"

VENV_DIR="$TOOLS_DIR/venv-py311"
VENV_PY="$VENV_DIR/bin/python"
DEPS_STAMP="$VENV_DIR/.carpal-deps-v1"

if [[ ! -x "$VENV_PY" ]]; then
  echo "[环境准备] 正在创建独立 Python 3.11 虚拟环境: $VENV_DIR"
  uv venv --python 3.11 "$VENV_DIR"
fi

if [[ ! -f "$DEPS_STAMP" ]] || ! "$VENV_PY" -c "import torch, ultralytics, onnx, onnxslim, onnxruntime, numpy" >/dev/null 2>&1; then
  echo "[环境准备] 正在安装 CPU 版 PyTorch 与导出/校验依赖..."
  uv pip install --python "$VENV_PY" --index-url https://download.pytorch.org/whl/cpu torch torchvision
  uv pip install --python "$VENV_PY" ultralytics onnx onnxslim onnxruntime numpy
  # 替换为 headless 版 OpenCV，避免无头 Linux 缺少 libGL.so.1 导致导入失败
  uv pip uninstall --python "$VENV_PY" opencv-python >/dev/null 2>&1 || true
  uv pip install --python "$VENV_PY" --reinstall opencv-python-headless
  "$VENV_PY" -c "import torch, ultralytics, onnx, onnxslim, onnxruntime, numpy"
  touch "$DEPS_STAMP"
fi
echo "[环境准备] Python 环境就绪: $("$VENV_PY" --version)"

MSLITE_DIR="$TOOLS_DIR/mindspore-lite-${MSLITE_VERSION}-linux-x64"
CONVERTER_BIN="$MSLITE_DIR/tools/converter/converter/converter_lite"
BENCHMARK_BIN="$MSLITE_DIR/tools/benchmark/benchmark"
MSLITE_TAR="$TOOLS_DIR/mindspore-lite-${MSLITE_VERSION}-linux-x64.tar.gz"
MSLITE_URL="https://ms-release.obs.cn-north-4.myhuaweicloud.com/${MSLITE_VERSION}/MindSpore/lite/release/linux/x86_64/mindspore-lite-${MSLITE_VERSION}-linux-x64.tar.gz"

if [[ ! -x "$CONVERTER_BIN" || ! -x "$BENCHMARK_BIN" ]]; then
  echo "[环境准备] 正在下载 MindSpore Lite ${MSLITE_VERSION} Linux x64 工具包..."
  curl -fL "$MSLITE_URL" -o "$MSLITE_TAR"
  tar -xzf "$MSLITE_TAR" -C "$TOOLS_DIR"
fi
echo "[环境准备] MindSpore Lite 就绪: $MSLITE_DIR"

echo "============================================================"
echo "[2/4] 导出 ONNX 并执行 MindSpore Lite 兼容修补"
echo "============================================================"

ONNX_FILE="$WORK_DIR/${OUTPUT_NAME}.patched.onnx"
ONNX_META="$WORK_DIR/${OUTPUT_NAME}.onnx.meta.json"

ONNX_ARGS=(
  --model "$MODEL"
  --output-onnx "$ONNX_FILE"
  --imgsz "$IMGSZ"
  --opset "$OPSET"
  --work-dir "$WORK_DIR"
  --meta-out "$ONNX_META"
)
if [[ "$RAW_HEAD" == "true" ]]; then
  ONNX_ARGS+=(--raw-head)
fi

"$VENV_PY" "$SCRIPT_DIR/export_onnx.py" "${ONNX_ARGS[@]}"

# 从 ONNX 元信息动态构造 converter_lite 所需的静态 --inputShape 参数（如 "images:1,3,640,640"）
INPUT_SHAPE_ARG="$("$VENV_PY" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    meta = json.load(f)
parts = []
for inp in meta["onnxInputs"]:
    dims = ",".join(str(d) for d in inp["shape"])
    name = inp["name"]
    parts.append(f"{name}:{dims}")
print(";".join(parts))
' "$ONNX_META")"

echo "============================================================"
echo "[3/4] 调用 converter_lite 转换为 MindSpore Lite (.ms)"
echo "============================================================"

FP16_FLAG="on"
if [[ "$PRECISION" == "fp32" ]]; then
  FP16_FLAG="off"
fi

WORK_MS_PREFIX="$WORK_DIR/${OUTPUT_NAME}.converted"
WORK_MS="${WORK_MS_PREFIX}.ms"
TARGET_MS="$OUTPUT_DIR/${OUTPUT_NAME}.ms"
TARGET_META="$OUTPUT_DIR/${OUTPUT_NAME}.meta.json"

# converter_lite 产出的 .ms 默认权限为 0400（只读），重复执行前先清理旧文件避免写入失败
rm -f "$WORK_MS" "$TARGET_MS"

echo "[模型转换] inputShape=\"$INPUT_SHAPE_ARG\" | inputDataFormat=$INPUT_FORMAT | fp16=$FP16_FLAG | optimize=$OPTIMIZE | rawHead=$RAW_HEAD"
LD_LIBRARY_PATH="$MSLITE_DIR/tools/converter/lib:${LD_LIBRARY_PATH:-}" \
  "$CONVERTER_BIN" \
  --fmk=ONNX \
  --modelFile="$ONNX_FILE" \
  --outputFile="$WORK_MS_PREFIX" \
  --inputShape="$INPUT_SHAPE_ARG" \
  --inputDataFormat="$INPUT_FORMAT" \
  --optimize="$OPTIMIZE" \
  --saveType=MINDIR_LITE \
  --fp16="$FP16_FLAG"

if [[ ! -f "$WORK_MS" ]]; then
  echo "[错误] converter_lite 未生成预期模型文件: $WORK_MS" >&2
  exit 1
fi

chmod 0644 "$WORK_MS"
cp -f "$WORK_MS" "$TARGET_MS"
chmod 0644 "$TARGET_MS"

echo "============================================================"
echo "[4/4] 验证 .ms 模型并生成元信息 JSON"
echo "============================================================"

VERIFY_ARGS=(
  --onnx "$ONNX_FILE"
  --ms "$TARGET_MS"
  --benchmark-bin "$BENCHMARK_BIN"
  --runtime-lib-dir "$MSLITE_DIR/runtime/lib"
  --glog-lib-dir "$MSLITE_DIR/runtime/third_party/glog"
  --meta-in "$ONNX_META"
  --meta-out "$TARGET_META"
  --work-dir "$WORK_DIR"
  --precision "$PRECISION"
  --input-format "$INPUT_FORMAT"
  --model-schema "$MODEL_SCHEMA"
  --mslite-version "$MSLITE_VERSION"
)

if [[ "$SKIP_VERIFY" == "true" ]]; then
  VERIFY_ARGS+=(--skip-verify)
fi

"$VENV_PY" "$SCRIPT_DIR/verify_ms_model.py" "${VERIFY_ARGS[@]}"

echo "============================================================"
echo "完成！端侧部署产物已就绪："
echo "  - 模型文件: $TARGET_MS"
echo "  - 元信息文件: $TARGET_META"
"$VENV_PY" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    m = json.load(f)
v = m["verification"]
print("  - 文件大小: {} MB ({} bytes)".format(m["fileSizeMB"], m["fileSizeBytes"]))
print("  - SHA-256:  {}".format(m["sha256"]))
print("  - 输入规格: layout={} shape={}".format(m["msInputLayout"], m["msInputShape"]))
print("  - 输出规格: shape={}".format(m["msOutputShape"]))
print("  - 校验状态: {} | cosine={} | cpu_avg={} ms".format(v["status"], v.get("cosineDistance"), v.get("avgCpuLatencyMs")))
' "$TARGET_META"
echo "============================================================"
