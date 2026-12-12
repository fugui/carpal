#include "carpal_vision_core.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using carpal::CategoryCode;
using carpal::CompactOcrResult;
using carpal::DiagReasonCode;
using carpal::Float16ToFloat32;
using carpal::Float32ToFloat16;
using carpal::ModelSchema;
using carpal::RawHeadView;
using carpal::YoloDecodeOutput;

void TestFloat16Roundtrip() {
  const float vals[] = {0.0f, 0.5f, 1.0f, -1.5f, 114.0f / 255.0f, 320.0f, 0.0001f};
  for (float v : vals) {
    const uint16_t h = Float32ToFloat16(v);
    const float back = Float16ToFloat32(h);
    const float tol = std::fabs(v) * 0.005f + 1e-4f;
    assert(std::fabs(back - v) <= tol);
  }
  assert(std::isnan(Float16ToFloat32(0x7E00u)));
  assert(std::isinf(Float16ToFloat32(0x7C00u)));
}

void TestPreprocessBgraToYolo() {
  // 4x2 BGRA: B=10, G=120, R=255, A=255
  std::vector<uint8_t> bgra(4 * 2 * 4, 0);
  for (size_t i = 0; i < bgra.size(); i += 4) {
    bgra[i] = 10;
    bgra[i + 1] = 120;
    bgra[i + 2] = 255;
    bgra[i + 3] = 255;
  }

  std::vector<uint8_t> nchw_f32(4 * 4 * 3 * sizeof(float));
  assert(carpal::PreprocessBgraToYolo(
      bgra.data(), bgra.size(), 4, 2, 4, 4, true, false, false, nchw_f32.data(), nchw_f32.size()));
  const float* p32 = reinterpret_cast<const float*>(nchw_f32.data());
  const float pad = 114.0f / 255.0f;
  assert(std::fabs(p32[0] - pad) < 1e-4f);
  assert(std::fabs(p32[4] - 1.0f) < 1e-4f);
  assert(std::fabs(p32[16 + 4] - 120.0f / 255.0f) < 1e-4f);
  assert(std::fabs(p32[32 + 4] - 10.0f / 255.0f) < 1e-4f);

  // NHWC + FP16 复用外部缓冲
  std::vector<uint8_t> nhwc_f16(4 * 4 * 3 * sizeof(uint16_t));
  assert(carpal::PreprocessBgraToYolo(
      bgra.data(), bgra.size(), 4, 2, 4, 4, true, true, true, nhwc_f16.data(), nhwc_f16.size()));
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(nhwc_f16.data());
  assert(std::fabs(Float16ToFloat32(p16[0]) - pad) < 2e-3f);
  assert(std::fabs(Float16ToFloat32(p16[4 * 3]) - 1.0f) < 2e-3f);
  assert(std::fabs(Float16ToFloat32(p16[4 * 3 + 1]) - 120.0f / 255.0f) < 2e-3f);
  assert(std::fabs(Float16ToFloat32(p16[4 * 3 + 2]) - 10.0f / 255.0f) < 2e-3f);
}

void TestPreprocessNv21Rotations() {
  // 4x2 图像（带 rowStride=6），仅左上角 2x2 像素偏亮(Y=220)，其余较暗(Y=20)，中性色(U=V=128)
  const int32_t w = 4;
  const int32_t h = 2;
  const int32_t stride = 6;
  std::vector<uint8_t> nv21(stride * h + stride * ((h + 1) / 2), 128);
  for (int32_t y = 0; y < h; ++y) {
    for (int32_t x = 0; x < w; ++x) {
      nv21[y * stride + x] = (x < 2) ? 220 : 20;
    }
  }

  // 90 度顺时针旋转后，4x2 -> 2x4，原左半边(x<2)应来到旋转图的上半部分(ry<2)
  std::vector<uint8_t> out_f32(4 * 4 * 3 * sizeof(float));
  assert(carpal::PreprocessNv21ToYolo(
      nv21.data(), nv21.size(), w, h, stride, 90, 4, 4, true, false, out_f32.data(), out_f32.size()));
  const float* fp = reinterpret_cast<const float*>(out_f32.data());
  // 2x4 等比放入 4x4，padX = 1，有效列 dx = 1..2，有效行 dy = 0..3
  // ry=0 (dy=0, dx=1) 应对应亮区 (~220/255 = 0.86)
  assert(fp[(0 * 4 + 1) * 3] > 0.8f);
  // ry=3 (dy=3, dx=1) 应对应暗区 (~20/255 = 0.08)
  assert(fp[(3 * 4 + 1) * 3] < 0.15f);
  // dx=0 为灰边 pad (114/255)
  assert(std::fabs(fp[(0 * 4 + 0) * 3] - 114.0f / 255.0f) < 1e-4f);
}

void TestDecodeYoloRawHeadsAllSchemas() {
  auto make_heads = [](int32_t num_cls, bool nhwc, bool fp16) {
    const int32_t grids[3] = {60, 30, 15};
    std::vector<std::vector<uint8_t>> storage(6);
    std::vector<RawHeadView> views(6);
    for (int s = 0; s < 3; ++s) {
      const int g = grids[s];
      const int anchors = g * g;
      std::vector<float> reg_f(anchors * 64, 0.0f);
      std::vector<float> cls_f(anchors * num_cls, -8.0f);

      if (s == 2 && num_cls > 1) {
        // stride=32 (grid=15), anchor (7,7) -> 车辆类别 (COCO_80=2, JOINT_2/5=0)
        const int a = 7 * 15 + 7;
        const int cls_idx = (num_cls == 80) ? 2 : 0;
        if (nhwc) {
          cls_f[a * num_cls + cls_idx] = 2.2f;
          reg_f[a * 64 + 0 + 4] = 10.0f;
          reg_f[a * 64 + 16 + 3] = 10.0f;
          reg_f[a * 64 + 32 + 4] = 10.0f;
          reg_f[a * 64 + 48 + 3] = 10.0f;
        } else {
          cls_f[cls_idx * anchors + a] = 2.2f;
          reg_f[(0 + 4) * anchors + a] = 10.0f;
          reg_f[(16 + 3) * anchors + a] = 10.0f;
          reg_f[(32 + 4) * anchors + a] = 10.0f;
          reg_f[(48 + 3) * anchors + a] = 10.0f;
        }
      }
      if (s == 0 && (num_cls == 2 || num_cls == 5 || num_cls == 1)) {
        // stride=8 (grid=60) 放置 license_plate
        const int a = 35 * 60 + 30;
        const int plate_cls = (num_cls == 1) ? 0 : (num_cls - 1);
        if (nhwc) {
          cls_f[a * num_cls + plate_cls] = 2.5f;
          reg_f[a * 64 + 0 + 3] = 10.0f;
          reg_f[a * 64 + 16 + 1] = 10.0f;
          reg_f[a * 64 + 32 + 3] = 10.0f;
          reg_f[a * 64 + 48 + 1] = 10.0f;
        } else {
          cls_f[plate_cls * anchors + a] = 2.5f;
          reg_f[(0 + 3) * anchors + a] = 10.0f;
          reg_f[(16 + 1) * anchors + a] = 10.0f;
          reg_f[(32 + 3) * anchors + a] = 10.0f;
          reg_f[(48 + 1) * anchors + a] = 10.0f;
        }
      }

      auto pack = [fp16](const std::vector<float>& src, std::vector<uint8_t>& dst) {
        if (fp16) {
          dst.resize(src.size() * 2);
          uint16_t* p16 = reinterpret_cast<uint16_t*>(dst.data());
          for (size_t i = 0; i < src.size(); ++i) {
            p16[i] = Float32ToFloat16(src[i]);
          }
        } else {
          dst.resize(src.size() * 4);
          std::memcpy(dst.data(), src.data(), dst.size());
        }
      };

      pack(reg_f, storage[s * 2]);
      pack(cls_f, storage[s * 2 + 1]);
      views[s * 2].bytes = storage[s * 2].data();
      views[s * 2].byte_length = storage[s * 2].size();
      views[s * 2].shape = nhwc ? std::vector<int32_t>{1, g, g, 64}
                                : std::vector<int32_t>{1, 64, g, g};
      views[s * 2 + 1].bytes = storage[s * 2 + 1].data();
      views[s * 2 + 1].byte_length = storage[s * 2 + 1].size();
      views[s * 2 + 1].shape = nhwc ? std::vector<int32_t>{1, g, g, num_cls}
                                    : std::vector<int32_t>{1, num_cls, g, g};
    }
    return std::make_pair(std::move(storage), std::move(views));
  };

  // COCO_80 NHWC FP32
  {
    auto pair = make_heads(80, true, false);
    for (size_t i = 0; i < 6; ++i) pair.second[i].bytes = pair.first[i].data();
    const YoloDecodeOutput out = carpal::DecodeYoloRawHeads(
        pair.second, 1280, 720, 480, 480, ModelSchema::kCoco80, 0.28f, 0.45f, 48.0f, 12.0f, 20);
    assert(out.valid && !out.is_degenerate);
    assert(out.detections.size() == 1);
    assert(out.detections[0].category == static_cast<int32_t>(CategoryCode::kCar));
  }

  // JOINT_2 NCHW FP16
  {
    auto pair = make_heads(2, false, true);
    for (size_t i = 0; i < 6; ++i) pair.second[i].bytes = pair.first[i].data();
    const YoloDecodeOutput out = carpal::DecodeYoloRawHeads(
        pair.second, 1280, 720, 480, 480, ModelSchema::kJoint2, 0.28f, 0.45f, 48.0f, 12.0f, 20);
    assert(out.valid && !out.is_degenerate);
    assert(out.detections.size() == 2);
  }

  // PLATE_1 NHWC FP32
  {
    auto pair = make_heads(1, true, false);
    for (size_t i = 0; i < 6; ++i) pair.second[i].bytes = pair.first[i].data();
    const YoloDecodeOutput out = carpal::DecodeYoloRawHeads(
        pair.second, 1280, 720, 480, 480, ModelSchema::kPlate1, 0.28f, 0.45f, 48.0f, 12.0f, 20);
    assert(out.valid && !out.is_degenerate);
    assert(out.detections.size() == 1);
    assert(out.detections[0].category == static_cast<int32_t>(CategoryCode::kLicensePlate));
  }

  // 全零退化检测
  {
    std::vector<std::vector<uint8_t>> zeros(6);
    std::vector<RawHeadView> views(6);
    const int grids[3] = {60, 30, 15};
    for (int s = 0; s < 3; ++s) {
      zeros[s * 2].assign(grids[s] * grids[s] * 64 * 4, 0);
      zeros[s * 2 + 1].assign(grids[s] * grids[s] * 2 * 4, 0);
      views[s * 2] = {zeros[s * 2].data(), zeros[s * 2].size(), {1, grids[s], grids[s], 64}};
      views[s * 2 + 1] = {zeros[s * 2 + 1].data(), zeros[s * 2 + 1].size(), {1, grids[s], grids[s], 2}};
    }
    const YoloDecodeOutput out = carpal::DecodeYoloRawHeads(
        views, 1280, 720, 480, 480, ModelSchema::kJoint2, 0.28f, 0.45f, 48.0f, 12.0f, 20);
    assert(out.valid && out.is_degenerate && out.reason == DiagReasonCode::kAllZero);
  }
}

void TestDecodeYoloSingleHeadAndNms() {
  const int32_t ch = 9;  // JOINT_5: 4 + 5
  const int32_t anchors = 3;
  std::vector<float> tensor(ch * anchors, 0.0f);

  // Anchor 0: car(0)
  tensor[0 * anchors + 0] = 320.0f;
  tensor[1 * anchors + 0] = 320.0f;
  tensor[2 * anchors + 0] = 200.0f;
  tensor[3 * anchors + 0] = 120.0f;
  tensor[(4 + 0) * anchors + 0] = 0.90f;

  // Anchor 1: 与 Anchor 0 高度重叠的 car，应被 NMS 抑制
  tensor[0 * anchors + 1] = 322.0f;
  tensor[1 * anchors + 1] = 321.0f;
  tensor[2 * anchors + 1] = 198.0f;
  tensor[3 * anchors + 1] = 118.0f;
  tensor[(4 + 0) * anchors + 1] = 0.65f;

  // Anchor 2: license_plate(4)
  tensor[0 * anchors + 2] = 320.0f;
  tensor[1 * anchors + 2] = 360.0f;
  tensor[2 * anchors + 2] = 56.0f;
  tensor[3 * anchors + 2] = 18.0f;
  tensor[(4 + 4) * anchors + 2] = 0.88f;

  const YoloDecodeOutput out = carpal::DecodeYoloSingleHead(
      reinterpret_cast<const uint8_t*>(tensor.data()),
      tensor.size() * sizeof(float),
      {1, ch, anchors},
      1280,
      720,
      640,
      640,
      ModelSchema::kJoint5,
      0.30f,
      0.45f,
      48.0f,
      16.0f,
      20);
  assert(out.valid && !out.is_degenerate);
  assert(out.detections.size() == 2);
  assert(out.detections[0].category == static_cast<int32_t>(CategoryCode::kCar));
  assert(out.detections[1].category == static_cast<int32_t>(CategoryCode::kLicensePlate));
}

void TestExtractCompactOcrRgba() {
  const int32_t fw = 960;
  const int32_t fh = 540;
  std::vector<uint8_t> bgra(fw * fh * 4);
  for (size_t i = 0; i < bgra.size(); i += 4) {
    bgra[i] = 40;
    bgra[i + 1] = 80;
    bgra[i + 2] = 160;
    bgra[i + 3] = 255;
  }
  for (int y = 200; y < 230; ++y) {
    for (int x = 300; x < 420; x += 4) {
      const size_t idx = (static_cast<size_t>(y) * fw + x) * 4;
      bgra[idx] = 90;
      bgra[idx + 1] = 150;
      bgra[idx + 2] = 210;
    }
  }

  const CompactOcrResult res = carpal::ExtractCompactOcrRgba(
      bgra.data(), bgra.size(), fw, fh, 290.0f, 195.0f, 430.0f, 235.0f, 320, 10, 320, 130, 960, true);
  assert(res.valid);
  assert(res.width == 160);
  assert(res.height == 60);
  assert(res.width * res.recommended_scale >= 300.0f);
  assert(res.height * res.recommended_scale >= 120.0f);
  const size_t center_idx = (static_cast<size_t>(res.height / 2) * res.width + res.width / 2) * 4;
  // 已转成 RGBA，R > B
  assert(res.rgba_pixels[center_idx] > res.rgba_pixels[center_idx + 2]);
}

}  // namespace

int main() {
  TestFloat16Roundtrip();
  TestPreprocessBgraToYolo();
  TestPreprocessNv21Rotations();
  TestDecodeYoloRawHeadsAllSchemas();
  TestDecodeYoloSingleHeadAndNms();
  TestExtractCompactOcrRgba();
  std::printf("[PASS] All carpal_vision_core C++ tests passed!\n");
  return 0;
}
