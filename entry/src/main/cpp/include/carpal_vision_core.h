#ifndef CARPAL_VISION_CORE_H
#define CARPAL_VISION_CORE_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace carpal {

enum class ModelSchema : int32_t {
  kCoco80 = 0,
  kJoint2 = 1,
  kJoint5 = 2,
  kPlate1 = 3,
};

enum class CategoryCode : int32_t {
  kCar = 0,
  kBus = 1,
  kTruck = 2,
  kMotorcycle = 3,
  kLicensePlate = 4,
};

enum class DiagReasonCode : int32_t {
  kOk = 0,
  kDimMismatch = 1,
  kLenShort = 2,
  kNanInf = 3,
  kOutOfRange = 4,
  kAllZero = 5,
  kRawHeadShapeMismatch = 6,
};

struct RawHeadView {
  const uint8_t* bytes = nullptr;
  size_t byte_length = 0;
  std::vector<int32_t> shape;
};

struct DecodedBoxItem {
  int32_t category = 0;
  float confidence = 0.0f;
  float left = 0.0f;
  float top = 0.0f;
  float right = 0.0f;
  float bottom = 0.0f;
};

struct YoloDecodeOutput {
  bool valid = false;
  bool is_degenerate = true;
  DiagReasonCode reason = DiagReasonCode::kAllZero;
  float max_any_score = 0.0f;
  float max_vehicle_score = 0.0f;
  std::vector<DecodedBoxItem> detections;
};

struct CompactOcrResult {
  bool valid = false;
  int32_t width = 0;
  int32_t height = 0;
  int32_t crop_width = 0;
  int32_t crop_height = 0;
  float recommended_scale = 1.0f;
  std::vector<uint8_t> rgba_pixels;
};

/** IEEE-754 半精度浮点与单精度浮点互转 */
float Float16ToFloat32(uint16_t h);
uint16_t Float32ToFloat16(float value);

/**
 * 将 BGRA_8888 / RGBA_8888 图像执行等比 Letterbox 缩放并归一化为 YOLO 张量。
 * out_bytes 容量须 >= input_w * input_h * 3 * (output_fp16 ? 2 : 4)。
 */
bool PreprocessBgraToYolo(
    const uint8_t* src_pixels,
    size_t src_byte_len,
    int32_t src_w,
    int32_t src_h,
    int32_t input_w,
    int32_t input_h,
    bool is_bgra,
    bool is_nhwc,
    bool output_fp16,
    uint8_t* out_bytes,
    size_t out_byte_len);

/**
 * 将相机 NV21（带 rowStride）按旋转角转正并直接融合 Letterbox 缩放与归一化输出为 YOLO 张量。
 */
bool PreprocessNv21ToYolo(
    const uint8_t* nv21_bytes,
    size_t nv21_byte_len,
    int32_t src_w,
    int32_t src_h,
    int32_t row_stride,
    int32_t rotation_deg,
    int32_t input_w,
    int32_t input_h,
    bool is_nhwc,
    bool output_fp16,
    uint8_t* out_bytes,
    size_t out_byte_len);

/**
 * 6 输出纯 CNN Raw-Head 单遍健康度诊断、DFL 解码、坐标反算与类别贪心 NMS（自动适配 FP16/FP32 与 NHWC/NCHW）。
 */
YoloDecodeOutput DecodeYoloRawHeads(
    const std::vector<RawHeadView>& heads,
    int32_t src_w,
    int32_t src_h,
    int32_t input_w,
    int32_t input_h,
    ModelSchema schema,
    float conf_threshold,
    float iou_threshold,
    float min_vehicle_width_px,
    float min_plate_height_px,
    int32_t max_detections);

/**
 * 单头 YOLO 输出张量（[1, C, N] / [1, N, C] / 4D 挤压形）单遍诊断、解码与类别贪心 NMS。
 */
YoloDecodeOutput DecodeYoloSingleHead(
    const uint8_t* buffer_bytes,
    size_t byte_length,
    const std::vector<int32_t>& shape,
    int32_t src_w,
    int32_t src_h,
    int32_t input_w,
    int32_t input_h,
    ModelSchema schema,
    float conf_threshold,
    float iou_threshold,
    float min_vehicle_width_px,
    float min_plate_height_px,
    int32_t max_detections);

/**
 * 提取紧凑型 OCR RGBA 缓冲：裁剪 clamp、整数步长抽样、长宽比补边、BGRA->RGBA 与 2%~98% LUT 对比度拉伸。
 */
CompactOcrResult ExtractCompactOcrRgba(
    const uint8_t* bgra_pixels,
    size_t byte_length,
    int32_t frame_w,
    int32_t frame_h,
    float left,
    float top,
    float right,
    float bottom,
    int32_t max_raw_side,
    int32_t pad_px,
    int32_t target_min_w,
    int32_t target_min_h,
    int32_t max_out_side,
    bool enhance_contrast);

}  // namespace carpal

#endif  // CARPAL_VISION_CORE_H
