#include "carpal_vision_core.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace carpal {

namespace {

constexpr float kPadNorm = 114.0f / 255.0f;
constexpr float kInv255 = 1.0f / 255.0f;
constexpr int32_t kMinCoreVisionWidth = 160;
constexpr int32_t kMinCoreVisionHeight = 120;
constexpr int32_t kMaxCoreVisionSide = 1280;

inline float ClampFloat(float val, float min_v, float max_v) {
  if (max_v < min_v) {
    return min_v;
  }
  if (val < min_v) {
    return min_v;
  }
  if (val > max_v) {
    return max_v;
  }
  return val;
}

inline int32_t ClampInt(int32_t val, int32_t min_v, int32_t max_v) {
  if (max_v < min_v) {
    return min_v;
  }
  if (val < min_v) {
    return min_v;
  }
  if (val > max_v) {
    return max_v;
  }
  return val;
}

inline float SigmoidFast(float x) {
  if (x >= 20.0f) {
    return 1.0f;
  }
  if (x <= -20.0f) {
    return 0.0f;
  }
  return 1.0f / (1.0f + std::exp(-x));
}

struct LetterboxMeta {
  float scale = 1.0f;
  float pad_x = 0.0f;
  float pad_y = 0.0f;
  int32_t input_w = 640;
  int32_t input_h = 640;
  int32_t src_w = 640;
  int32_t src_h = 640;
};

LetterboxMeta ComputeLetterbox(int32_t src_w, int32_t src_h, int32_t input_w, int32_t input_h) {
  LetterboxMeta m;
  m.src_w = std::max(1, src_w);
  m.src_h = std::max(1, src_h);
  m.input_w = std::max(1, input_w);
  m.input_h = std::max(1, input_h);

  const float scale_x = static_cast<float>(m.input_w) / static_cast<float>(m.src_w);
  const float scale_y = static_cast<float>(m.input_h) / static_cast<float>(m.src_h);
  m.scale = std::min(scale_x, scale_y);

  const float resized_w = static_cast<float>(m.src_w) * m.scale;
  const float resized_h = static_cast<float>(m.src_h) * m.scale;
  m.pad_x = (static_cast<float>(m.input_w) - resized_w) * 0.5f;
  m.pad_y = (static_cast<float>(m.input_h) - resized_h) * 0.5f;
  return m;
}

inline float ComputeBoxIoU(const DecodedBoxItem& a, const DecodedBoxItem& b) {
  const float il = std::max(a.left, b.left);
  const float it = std::max(a.top, b.top);
  const float ir = std::min(a.right, b.right);
  const float ib = std::min(a.bottom, b.bottom);
  const float iw = std::max(0.0f, ir - il);
  const float ih = std::max(0.0f, ib - it);
  const float inter = iw * ih;
  if (inter <= 0.0f) {
    return 0.0f;
  }
  const float area_a = std::max(0.0f, a.right - a.left) * std::max(0.0f, a.bottom - a.top);
  const float area_b = std::max(0.0f, b.right - b.left) * std::max(0.0f, b.bottom - b.top);
  const float uni = area_a + area_b - inter;
  if (uni <= 0.0f) {
    return 0.0f;
  }
  return inter / uni;
}

std::vector<DecodedBoxItem> ApplyClassWiseNms(
    std::vector<DecodedBoxItem>& candidates,
    float iou_threshold,
    int32_t max_detections) {
  if (candidates.empty()) {
    return {};
  }
  std::sort(
      candidates.begin(),
      candidates.end(),
      [](const DecodedBoxItem& a, const DecodedBoxItem& b) {
        return a.confidence > b.confidence;
      });

  std::vector<uint8_t> suppressed(candidates.size(), 0);
  std::vector<DecodedBoxItem> kept;
  const int32_t limit = max_detections > 0 ? max_detections : static_cast<int32_t>(candidates.size());

  for (size_t i = 0; i < candidates.size(); ++i) {
    if (suppressed[i]) {
      continue;
    }
    const DecodedBoxItem& cur = candidates[i];
    kept.push_back(cur);
    if (static_cast<int32_t>(kept.size()) >= limit) {
      break;
    }
    for (size_t j = i + 1; j < candidates.size(); ++j) {
      if (suppressed[j] || candidates[j].category != cur.category) {
        continue;
      }
      if (ComputeBoxIoU(cur, candidates[j]) > iou_threshold) {
        suppressed[j] = 1;
      }
    }
  }
  return kept;
}

int32_t MapClassToCategory(int32_t class_id, ModelSchema schema) {
  switch (schema) {
    case ModelSchema::kPlate1:
      return class_id == 0 ? static_cast<int32_t>(CategoryCode::kLicensePlate) : -1;
    case ModelSchema::kJoint2:
      if (class_id == 0) {
        return static_cast<int32_t>(CategoryCode::kCar);
      }
      if (class_id == 1) {
        return static_cast<int32_t>(CategoryCode::kLicensePlate);
      }
      return -1;
    case ModelSchema::kJoint5:
      switch (class_id) {
        case 0:
          return static_cast<int32_t>(CategoryCode::kCar);
        case 1:
          return static_cast<int32_t>(CategoryCode::kMotorcycle);
        case 2:
          return static_cast<int32_t>(CategoryCode::kBus);
        case 3:
          return static_cast<int32_t>(CategoryCode::kTruck);
        case 4:
          return static_cast<int32_t>(CategoryCode::kLicensePlate);
        default:
          return -1;
      }
    case ModelSchema::kCoco80:
    default:
      switch (class_id) {
        case 2:
          return static_cast<int32_t>(CategoryCode::kCar);
        case 3:
          return static_cast<int32_t>(CategoryCode::kMotorcycle);
        case 5:
          return static_cast<int32_t>(CategoryCode::kBus);
        case 7:
          return static_cast<int32_t>(CategoryCode::kTruck);
        default:
          return -1;
      }
  }
}

void GetTargetClasses(ModelSchema schema, int32_t out_ids[5], int32_t& out_count) {
  switch (schema) {
    case ModelSchema::kPlate1:
      out_ids[0] = 0;
      out_count = 1;
      break;
    case ModelSchema::kJoint2:
      out_ids[0] = 0;
      out_ids[1] = 1;
      out_count = 2;
      break;
    case ModelSchema::kJoint5:
      out_ids[0] = 0;
      out_ids[1] = 1;
      out_ids[2] = 2;
      out_ids[3] = 3;
      out_ids[4] = 4;
      out_count = 5;
      break;
    case ModelSchema::kCoco80:
    default:
      out_ids[0] = 2;
      out_ids[1] = 3;
      out_ids[2] = 5;
      out_ids[3] = 7;
      out_count = 4;
      break;
  }
}

int32_t ExpectedClsChannels(ModelSchema schema) {
  switch (schema) {
    case ModelSchema::kPlate1:
      return 1;
    case ModelSchema::kJoint2:
      return 2;
    case ModelSchema::kJoint5:
      return 5;
    case ModelSchema::kCoco80:
    default:
      return 80;
  }
}

class TensorAccessor {
 public:
  TensorAccessor(const uint8_t* bytes, bool is_fp16) : is_fp16_(is_fp16) {
    fp16_ptr_ = reinterpret_cast<const uint16_t*>(bytes);
    fp32_ptr_ = reinterpret_cast<const float*>(bytes);
  }

  inline float Read(size_t idx) const {
    if (is_fp16_) {
      return Float16ToFloat32(fp16_ptr_[idx]);
    }
    float val = 0.0f;
    std::memcpy(&val, fp32_ptr_ + idx, sizeof(float));
    return val;
  }

 private:
  bool is_fp16_;
  const uint16_t* fp16_ptr_;
  const float* fp32_ptr_;
};

struct ParsedRawHead {
  const uint8_t* bytes = nullptr;
  bool is_fp16 = false;
  bool is_nhwc = false;
  int32_t grid_h = 0;
  int32_t grid_w = 0;
  int32_t channels = 0;
  int32_t anchors = 0;

  inline float ReadAt(int32_t anchor_idx, int32_t ch_idx) const {
    const size_t offset = is_nhwc
        ? static_cast<size_t>(anchor_idx) * static_cast<size_t>(channels) + static_cast<size_t>(ch_idx)
        : static_cast<size_t>(ch_idx) * static_cast<size_t>(anchors) + static_cast<size_t>(anchor_idx);
    if (is_fp16) {
      const uint16_t* p16 = reinterpret_cast<const uint16_t*>(bytes);
      return Float16ToFloat32(p16[offset]);
    }
    float v = 0.0f;
    std::memcpy(&v, bytes + offset * sizeof(float), sizeof(float));
    return v;
  }
};

bool ParseRawHead(const RawHeadView& view, ParsedRawHead& out) {
  if (view.bytes == nullptr || view.shape.size() != 4 || view.shape[0] != 1) {
    return false;
  }
  const int32_t d1 = view.shape[1];
  const int32_t d2 = view.shape[2];
  const int32_t d3 = view.shape[3];
  if (d1 <= 0 || d2 <= 0 || d3 <= 0) {
    return false;
  }

  bool is_nhwc = false;
  if (d1 == d2 && d2 != d3) {
    is_nhwc = true;
  } else if (d2 == d3 && d1 != d2) {
    is_nhwc = false;
  } else if ((d3 == 64 || d3 == 80 || d3 == 5 || d3 == 2 || d3 == 1) && d1 != 64 && d1 != 80) {
    is_nhwc = true;
  } else if ((d1 == 64 || d1 == 80 || d1 == 5 || d1 == 2 || d1 == 1) && d3 != 64 && d3 != 80) {
    is_nhwc = false;
  } else {
    is_nhwc = d3 > d1;
  }

  const int32_t gh = is_nhwc ? d1 : d2;
  const int32_t gw = is_nhwc ? d2 : d3;
  const int32_t ch = is_nhwc ? d3 : d1;
  const size_t total = static_cast<size_t>(gh) * static_cast<size_t>(gw) * static_cast<size_t>(ch);
  if (total == 0) {
    return false;
  }

  bool is_fp16 = false;
  if (view.byte_length == total * 2) {
    is_fp16 = true;
  } else if (view.byte_length >= total * 4) {
    is_fp16 = false;
  } else {
    return false;
  }

  out.bytes = view.bytes;
  out.is_fp16 = is_fp16;
  out.is_nhwc = is_nhwc;
  out.grid_h = gh;
  out.grid_w = gw;
  out.channels = ch;
  out.anchors = gh * gw;
  return true;
}

float ComputeDflDist(const ParsedRawHead& reg, int32_t anchor_idx, int32_t bin_offset) {
  float vals[16];
  float max_v = -std::numeric_limits<float>::infinity();
  for (int32_t b = 0; b < 16; ++b) {
    const float v = reg.ReadAt(anchor_idx, bin_offset + b);
    vals[b] = v;
    if (v > max_v) {
      max_v = v;
    }
  }
  float sum_exp = 0.0f;
  float weighted = 0.0f;
  for (int32_t b = 0; b < 16; ++b) {
    const float e = std::exp(vals[b] - max_v);
    sum_exp += e;
    weighted += e * static_cast<float>(b);
  }
  return sum_exp > 0.0f ? (weighted / sum_exp) : 0.0f;
}

}  // namespace

float Float16ToFloat32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t frac = h & 0x03FFu;

  uint32_t f32_bits = 0;
  if (exp == 0) {
    if (frac == 0) {
      f32_bits = sign;
    } else {
      uint32_t shift_frac = frac;
      uint32_t e = 127 - 14;
      while ((shift_frac & 0x0400u) == 0) {
        shift_frac <<= 1;
        e -= 1;
      }
      shift_frac &= 0x03FFu;
      f32_bits = sign | (e << 23) | (shift_frac << 13);
    }
  } else if (exp == 31) {
    f32_bits = sign | 0x7F800000u | (frac << 13);
  } else {
    const uint32_t e = exp + (127 - 15);
    f32_bits = sign | (e << 23) | (frac << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(float));
  return out;
}

uint16_t Float32ToFloat16(float value) {
  uint32_t fbits = 0;
  std::memcpy(&fbits, &value, sizeof(uint32_t));
  const uint16_t sign = static_cast<uint16_t>((fbits >> 16) & 0x8000u);
  const uint32_t exp = (fbits >> 23) & 0xFFu;
  const uint32_t frac = fbits & 0x007FFFFFu;

  if (exp == 0xFFu) {
    if (frac != 0) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (new_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      return sign;
    }
    const uint32_t mant = frac | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
    uint32_t sub = mant >> shift;
    const uint32_t round_bit = (mant >> (shift - 1)) & 1u;
    sub += round_bit;
    return static_cast<uint16_t>(sign | std::min<uint32_t>(0x03FFu, sub));
  }

  uint32_t out_exp = static_cast<uint32_t>(new_exp);
  uint32_t out_mant = frac >> 13;
  if ((frac & 0x00001000u) != 0) {
    out_mant += 1;
    if ((out_mant & 0x0400u) != 0) {
      out_mant = 0;
      out_exp += 1;
      if (out_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
      }
    }
  }
  return static_cast<uint16_t>(sign | (out_exp << 10) | (out_mant & 0x03FFu));
}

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
    size_t out_byte_len) {
  if (!src_pixels || !out_bytes || src_w <= 0 || src_h <= 0 || input_w <= 0 || input_h <= 0) {
    return false;
  }
  const size_t min_src = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 4;
  if (src_byte_len < min_src) {
    return false;
  }

  const size_t plane_size = static_cast<size_t>(input_w) * static_cast<size_t>(input_h);
  const size_t total_elems = plane_size * 3;
  const size_t elem_size = output_fp16 ? 2 : 4;
  if (out_byte_len < total_elems * elem_size) {
    return false;
  }

  const LetterboxMeta lb = ComputeLetterbox(src_w, src_h, input_w, input_h);

  // 预填 Letterbox 灰边
  if (output_fp16) {
    const uint16_t pad_h = Float32ToFloat16(kPadNorm);
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(out_bytes);
    std::fill(dst16, dst16 + total_elems, pad_h);
  } else {
    float* dst32 = reinterpret_cast<float*>(out_bytes);
    std::fill(dst32, dst32 + total_elems, kPadNorm);
  }

  const int32_t resized_w = std::max(1, static_cast<int32_t>(std::lround(lb.src_w * lb.scale)));
  const int32_t resized_h = std::max(1, static_cast<int32_t>(std::lround(lb.src_h * lb.scale)));
  const int32_t start_x = std::max(0, static_cast<int32_t>(std::floor(lb.pad_x)));
  const int32_t start_y = std::max(0, static_cast<int32_t>(std::floor(lb.pad_y)));
  const int32_t end_x = std::min(lb.input_w, start_x + resized_w);
  const int32_t end_y = std::min(lb.input_h, start_y + resized_h);
  const int32_t loop_w = end_x - start_x;
  if (loop_w <= 0 || end_y <= start_y) {
    return true;
  }

  // 构建 256 项查找表避免循环内浮点乘法与 FP16 转换开销
  float lut_f32[256];
  uint16_t lut_f16[256];
  for (int32_t v = 0; v < 256; ++v) {
    lut_f32[v] = static_cast<float>(v) * kInv255;
    lut_f16[v] = Float32ToFloat16(lut_f32[v]);
  }

  const float inv_scale = 1.0f / lb.scale;
  const int32_t max_src_x = lb.src_w - 1;
  const int32_t max_src_y = lb.src_h - 1;
  const int32_t r_off = is_bgra ? 2 : 0;
  const int32_t g_off = 1;
  const int32_t b_off = is_bgra ? 0 : 2;
  const size_t src_row_bytes = static_cast<size_t>(lb.src_w) * 4;

  std::vector<size_t> src_x_offsets(static_cast<size_t>(loop_w));
  for (int32_t i = 0; i < loop_w; ++i) {
    const int32_t dst_x = start_x + i;
    const int32_t sx = ClampInt(
        static_cast<int32_t>(std::floor((static_cast<float>(dst_x) - lb.pad_x) * inv_scale)),
        0,
        max_src_x);
    src_x_offsets[static_cast<size_t>(i)] = static_cast<size_t>(sx) * 4;
  }

  if (output_fp16) {
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(out_bytes);
    if (is_nhwc) {
      for (int32_t dy = start_y; dy < end_y; ++dy) {
        const int32_t sy = ClampInt(
            static_cast<int32_t>(std::floor((static_cast<float>(dy) - lb.pad_y) * inv_scale)),
            0,
            max_src_y);
        const uint8_t* src_row = src_pixels + static_cast<size_t>(sy) * src_row_bytes;
        uint16_t* dst_row = dst16 + (static_cast<size_t>(dy) * lb.input_w + start_x) * 3;
        for (int32_t i = 0; i < loop_w; ++i) {
          const uint8_t* sp = src_row + src_x_offsets[static_cast<size_t>(i)];
          dst_row[0] = lut_f16[sp[r_off]];
          dst_row[1] = lut_f16[sp[g_off]];
          dst_row[2] = lut_f16[sp[b_off]];
          dst_row += 3;
        }
      }
    } else {
      uint16_t* plane0 = dst16;
      uint16_t* plane1 = dst16 + plane_size;
      uint16_t* plane2 = dst16 + plane_size * 2;
      for (int32_t dy = start_y; dy < end_y; ++dy) {
        const int32_t sy = ClampInt(
            static_cast<int32_t>(std::floor((static_cast<float>(dy) - lb.pad_y) * inv_scale)),
            0,
            max_src_y);
        const uint8_t* src_row = src_pixels + static_cast<size_t>(sy) * src_row_bytes;
        const size_t dst_base = static_cast<size_t>(dy) * lb.input_w + start_x;
        for (int32_t i = 0; i < loop_w; ++i) {
          const uint8_t* sp = src_row + src_x_offsets[static_cast<size_t>(i)];
          const size_t di = dst_base + static_cast<size_t>(i);
          plane0[di] = lut_f16[sp[r_off]];
          plane1[di] = lut_f16[sp[g_off]];
          plane2[di] = lut_f16[sp[b_off]];
        }
      }
    }
  } else {
    float* dst32 = reinterpret_cast<float*>(out_bytes);
    if (is_nhwc) {
      for (int32_t dy = start_y; dy < end_y; ++dy) {
        const int32_t sy = ClampInt(
            static_cast<int32_t>(std::floor((static_cast<float>(dy) - lb.pad_y) * inv_scale)),
            0,
            max_src_y);
        const uint8_t* src_row = src_pixels + static_cast<size_t>(sy) * src_row_bytes;
        float* dst_row = dst32 + (static_cast<size_t>(dy) * lb.input_w + start_x) * 3;
        for (int32_t i = 0; i < loop_w; ++i) {
          const uint8_t* sp = src_row + src_x_offsets[static_cast<size_t>(i)];
          dst_row[0] = lut_f32[sp[r_off]];
          dst_row[1] = lut_f32[sp[g_off]];
          dst_row[2] = lut_f32[sp[b_off]];
          dst_row += 3;
        }
      }
    } else {
      float* plane0 = dst32;
      float* plane1 = dst32 + plane_size;
      float* plane2 = dst32 + plane_size * 2;
      for (int32_t dy = start_y; dy < end_y; ++dy) {
        const int32_t sy = ClampInt(
            static_cast<int32_t>(std::floor((static_cast<float>(dy) - lb.pad_y) * inv_scale)),
            0,
            max_src_y);
        const uint8_t* src_row = src_pixels + static_cast<size_t>(sy) * src_row_bytes;
        const size_t dst_base = static_cast<size_t>(dy) * lb.input_w + start_x;
        for (int32_t i = 0; i < loop_w; ++i) {
          const uint8_t* sp = src_row + src_x_offsets[static_cast<size_t>(i)];
          const size_t di = dst_base + static_cast<size_t>(i);
          plane0[di] = lut_f32[sp[r_off]];
          plane1[di] = lut_f32[sp[g_off]];
          plane2[di] = lut_f32[sp[b_off]];
        }
      }
    }
  }
  return true;
}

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
    size_t out_byte_len) {
  if (!nv21_bytes || !out_bytes || src_w <= 0 || src_h <= 0 || input_w <= 0 || input_h <= 0) {
    return false;
  }
  const int32_t stride = row_stride >= src_w ? row_stride : src_w;
  const size_t y_plane_bytes = static_cast<size_t>(stride) * static_cast<size_t>(src_h);
  const size_t uv_rows = static_cast<size_t>((src_h + 1) / 2);
  const size_t min_nv21 = y_plane_bytes + uv_rows * static_cast<size_t>(stride);
  if (nv21_byte_len < min_nv21) {
    return false;
  }

  const size_t plane_size = static_cast<size_t>(input_w) * static_cast<size_t>(input_h);
  const size_t total_elems = plane_size * 3;
  const size_t elem_size = output_fp16 ? 2 : 4;
  if (out_byte_len < total_elems * elem_size) {
    return false;
  }

  const int32_t norm_deg = ((rotation_deg % 360) + 360) % 360;
  const bool swap_wh = (norm_deg == 90 || norm_deg == 270);
  const int32_t rot_w = swap_wh ? src_h : src_w;
  const int32_t rot_h = swap_wh ? src_w : src_h;

  const LetterboxMeta lb = ComputeLetterbox(rot_w, rot_h, input_w, input_h);

  if (output_fp16) {
    const uint16_t pad_h = Float32ToFloat16(kPadNorm);
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(out_bytes);
    std::fill(dst16, dst16 + total_elems, pad_h);
  } else {
    float* dst32 = reinterpret_cast<float*>(out_bytes);
    std::fill(dst32, dst32 + total_elems, kPadNorm);
  }

  const int32_t resized_w = std::max(1, static_cast<int32_t>(std::lround(lb.src_w * lb.scale)));
  const int32_t resized_h = std::max(1, static_cast<int32_t>(std::lround(lb.src_h * lb.scale)));
  const int32_t start_x = std::max(0, static_cast<int32_t>(std::floor(lb.pad_x)));
  const int32_t start_y = std::max(0, static_cast<int32_t>(std::floor(lb.pad_y)));
  const int32_t end_x = std::min(lb.input_w, start_x + resized_w);
  const int32_t end_y = std::min(lb.input_h, start_y + resized_h);
  const int32_t loop_w = end_x - start_x;
  if (loop_w <= 0 || end_y <= start_y) {
    return true;
  }

  float lut_f32[256];
  uint16_t lut_f16[256];
  for (int32_t v = 0; v < 256; ++v) {
    lut_f32[v] = static_cast<float>(v) * kInv255;
    lut_f16[v] = Float32ToFloat16(lut_f32[v]);
  }

  const uint8_t* y_plane = nv21_bytes;
  const uint8_t* uv_plane = nv21_bytes + y_plane_bytes;
  const float inv_scale = 1.0f / lb.scale;
  const int32_t max_rx = rot_w - 1;
  const int32_t max_ry = rot_h - 1;

  std::vector<int32_t> rx_table(static_cast<size_t>(loop_w));
  for (int32_t i = 0; i < loop_w; ++i) {
    const int32_t dst_x = start_x + i;
    rx_table[static_cast<size_t>(i)] = ClampInt(
        static_cast<int32_t>(std::floor((static_cast<float>(dst_x) - lb.pad_x) * inv_scale)),
        0,
        max_rx);
  }

  for (int32_t dy = start_y; dy < end_y; ++dy) {
    const int32_t ry = ClampInt(
        static_cast<int32_t>(std::floor((static_cast<float>(dy) - lb.pad_y) * inv_scale)),
        0,
        max_ry);
    const size_t dst_row_base = static_cast<size_t>(dy) * lb.input_w + start_x;

    for (int32_t i = 0; i < loop_w; ++i) {
      const int32_t rx = rx_table[static_cast<size_t>(i)];
      int32_t orig_x = rx;
      int32_t orig_y = ry;
      if (norm_deg == 90) {
        orig_x = ry;
        orig_y = src_h - 1 - rx;
      } else if (norm_deg == 180) {
        orig_x = src_w - 1 - rx;
        orig_y = src_h - 1 - ry;
      } else if (norm_deg == 270) {
        orig_x = src_w - 1 - ry;
        orig_y = rx;
      }
      orig_x = ClampInt(orig_x, 0, src_w - 1);
      orig_y = ClampInt(orig_y, 0, src_h - 1);

      const int32_t y_val = static_cast<int32_t>(y_plane[static_cast<size_t>(orig_y) * stride + orig_x]);
      const size_t uv_base = static_cast<size_t>(orig_y >> 1) * stride + static_cast<size_t>(orig_x & ~1);
      const int32_t v_val = static_cast<int32_t>(uv_plane[uv_base]) - 128;
      const int32_t u_val = static_cast<int32_t>(uv_plane[uv_base + 1]) - 128;

      const int32_t r = ClampInt((y_val * 256 + 359 * v_val + 128) >> 8, 0, 255);
      const int32_t g = ClampInt((y_val * 256 - 88 * u_val - 183 * v_val + 128) >> 8, 0, 255);
      const int32_t b = ClampInt((y_val * 256 + 454 * u_val + 128) >> 8, 0, 255);

      if (output_fp16) {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(out_bytes);
        if (is_nhwc) {
          const size_t idx = (dst_row_base + static_cast<size_t>(i)) * 3;
          dst16[idx] = lut_f16[r];
          dst16[idx + 1] = lut_f16[g];
          dst16[idx + 2] = lut_f16[b];
        } else {
          const size_t di = dst_row_base + static_cast<size_t>(i);
          dst16[di] = lut_f16[r];
          dst16[plane_size + di] = lut_f16[g];
          dst16[plane_size * 2 + di] = lut_f16[b];
        }
      } else {
        float* dst32 = reinterpret_cast<float*>(out_bytes);
        if (is_nhwc) {
          const size_t idx = (dst_row_base + static_cast<size_t>(i)) * 3;
          dst32[idx] = lut_f32[r];
          dst32[idx + 1] = lut_f32[g];
          dst32[idx + 2] = lut_f32[b];
        } else {
          const size_t di = dst_row_base + static_cast<size_t>(i);
          dst32[di] = lut_f32[r];
          dst32[plane_size + di] = lut_f32[g];
          dst32[plane_size * 2 + di] = lut_f32[b];
        }
      }
    }
  }
  return true;
}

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
    int32_t max_detections) {
  YoloDecodeOutput result;
  if (heads.size() < 6) {
    result.reason = DiagReasonCode::kRawHeadShapeMismatch;
    return result;
  }

  std::vector<ParsedRawHead> regs;
  std::vector<ParsedRawHead> clss;
  const int32_t expected_cls = ExpectedClsChannels(schema);
  for (size_t i = 0; i < heads.size(); ++i) {
    ParsedRawHead parsed;
    if (!ParseRawHead(heads[i], parsed)) {
      result.reason = DiagReasonCode::kRawHeadShapeMismatch;
      return result;
    }
    if (parsed.channels == 64) {
      regs.push_back(parsed);
    } else if (parsed.channels == expected_cls || parsed.channels >= 1) {
      clss.push_back(parsed);
    }
  }

  if (regs.empty() || regs.size() != clss.size()) {
    result.reason = DiagReasonCode::kRawHeadShapeMismatch;
    return result;
  }

  struct ScalePair {
    ParsedRawHead reg;
    ParsedRawHead cls;
  };
  std::vector<ScalePair> scales;
  std::vector<uint8_t> used_cls(clss.size(), 0);
  for (size_t i = 0; i < regs.size(); ++i) {
    int32_t match_idx = -1;
    for (size_t j = 0; j < clss.size(); ++j) {
      if (!used_cls[j] && clss[j].grid_h == regs[i].grid_h && clss[j].grid_w == regs[i].grid_w) {
        used_cls[j] = 1;
        match_idx = static_cast<int32_t>(j);
        break;
      }
    }
    if (match_idx < 0) {
      result.reason = DiagReasonCode::kRawHeadShapeMismatch;
      return result;
    }
    scales.push_back({regs[i], clss[static_cast<size_t>(match_idx)]});
  }

  result.valid = true;
  int32_t target_classes[5];
  int32_t target_count = 0;
  GetTargetClasses(schema, target_classes, target_count);

  const float safe_conf = ClampFloat(conf_threshold, 0.001f, 0.999f);
  const float logit_thresh = std::log(safe_conf / (1.0f - safe_conf));
  const LetterboxMeta lb = ComputeLetterbox(src_w, src_h, input_w, input_h);

  float max_abs_val = 0.0f;
  float max_vehicle_prob = 0.0f;
  float max_any_prob = 0.0f;
  std::vector<DecodedBoxItem> candidates;

  for (size_t s = 0; s < scales.size(); ++s) {
    const ParsedRawHead& reg = scales[s].reg;
    const ParsedRawHead& cls = scales[s].cls;
    const int32_t gh = reg.grid_h;
    const int32_t gw = reg.grid_w;
    const int32_t anchors = reg.anchors;
    const int32_t num_classes = cls.channels;
    const float stride_x = static_cast<float>(lb.input_w) / static_cast<float>(std::max(1, gw));
    const float stride_y = static_cast<float>(lb.input_h) / static_cast<float>(std::max(1, gh));

    // 单遍遍历目标类别 logit：同时做 NaN/Inf 诊断、最高分统计与阈值候选解码
    for (int32_t gy = 0; gy < gh; ++gy) {
      const int32_t row_off = gy * gw;
      for (int32_t gx = 0; gx < gw; ++gx) {
        const int32_t anchor_idx = row_off + gx;
        int32_t best_cls = -1;
        float best_logit = logit_thresh;

        for (int32_t t = 0; t < target_count; ++t) {
          const int32_t cls_id = target_classes[t];
          if (cls_id >= num_classes) {
            continue;
          }
          const float logit = cls.ReadAt(anchor_idx, cls_id);
          if (!std::isfinite(logit)) {
            result.is_degenerate = true;
            result.reason = DiagReasonCode::kNanInf;
            result.max_any_score = max_any_prob;
            result.max_vehicle_score = max_vehicle_prob;
            return result;
          }
          const float abs_l = std::fabs(logit);
          if (abs_l > max_abs_val) {
            max_abs_val = abs_l;
          }
          const float prob = SigmoidFast(logit);
          if (prob > max_vehicle_prob) {
            max_vehicle_prob = prob;
          }
          if (prob > max_any_prob) {
            max_any_prob = prob;
          }
          if (logit >= best_logit) {
            best_logit = logit;
            best_cls = cls_id;
          }
        }

        if (best_cls < 0) {
          continue;
        }

        const int32_t cat = MapClassToCategory(best_cls, schema);
        if (cat < 0) {
          continue;
        }

        const float dl = ComputeDflDist(reg, anchor_idx, 0);
        const float dt = ComputeDflDist(reg, anchor_idx, 16);
        const float dr = ComputeDflDist(reg, anchor_idx, 32);
        const float db = ComputeDflDist(reg, anchor_idx, 48);

        const float cx_g = static_cast<float>(gx) + 0.5f;
        const float cy_g = static_cast<float>(gy) + 0.5f;
        const float in_l = (cx_g - dl) * stride_x;
        const float in_t = (cy_g - dt) * stride_y;
        const float in_r = (cx_g + dr) * stride_x;
        const float in_b = (cy_g + db) * stride_y;
        if (in_r <= in_l || in_b <= in_t) {
          continue;
        }

        const float inv_s = 1.0f / lb.scale;
        const float raw_l = (in_l - lb.pad_x) * inv_s;
        const float raw_t = (in_t - lb.pad_y) * inv_s;
        const float raw_r = (in_r - lb.pad_x) * inv_s;
        const float raw_b = (in_b - lb.pad_y) * inv_s;

        const float cl = ClampFloat(std::min(raw_l, raw_r), 0.0f, static_cast<float>(lb.src_w));
        const float cr = ClampFloat(std::max(raw_l, raw_r), cl, static_cast<float>(lb.src_w));
        const float ct = ClampFloat(std::min(raw_t, raw_b), 0.0f, static_cast<float>(lb.src_h));
        const float cb = ClampFloat(std::max(raw_t, raw_b), ct, static_cast<float>(lb.src_h));

        const float out_w = cr - cl;
        const float out_h = cb - ct;
        if (cat == static_cast<int32_t>(CategoryCode::kLicensePlate)) {
          if (out_h < min_plate_height_px || out_w < 24.0f) {
            continue;
          }
        } else if (out_w < min_vehicle_width_px || out_h < 32.0f) {
          continue;
        }

        DecodedBoxItem item;
        item.category = cat;
        item.confidence = SigmoidFast(best_logit);
        item.left = cl;
        item.top = ct;
        item.right = cr;
        item.bottom = cb;
        candidates.push_back(item);
      }
    }

    // 抽样检查 reg 通道退化
    const int32_t step = std::max(1, anchors / 64);
    for (int32_t a = 0; a < anchors; a += step) {
      for (int32_t b = 0; b < 64; b += 8) {
        const float rv = reg.ReadAt(a, b);
        if (!std::isfinite(rv)) {
          result.is_degenerate = true;
          result.reason = DiagReasonCode::kNanInf;
          result.max_any_score = max_any_prob;
          result.max_vehicle_score = max_vehicle_prob;
          return result;
        }
        const float ar = std::fabs(rv);
        if (ar > max_abs_val) {
          max_abs_val = ar;
        }
      }
    }
  }

  result.max_any_score = max_any_prob;
  result.max_vehicle_score = max_vehicle_prob;

  if (max_abs_val <= 1e-6f) {
    result.is_degenerate = true;
    result.reason = DiagReasonCode::kAllZero;
    return result;
  }

  result.is_degenerate = false;
  result.reason = DiagReasonCode::kOk;
  result.detections = ApplyClassWiseNms(candidates, iou_threshold, max_detections);
  return result;
}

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
    int32_t max_detections) {
  YoloDecodeOutput result;
  if (!buffer_bytes) {
    result.reason = DiagReasonCode::kDimMismatch;
    return result;
  }

  int32_t non_unit[4];
  int32_t non_unit_cnt = 0;
  int64_t total_elems = shape.empty() ? 0 : 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] <= 0) {
      result.reason = DiagReasonCode::kDimMismatch;
      return result;
    }
    total_elems *= shape[i];
    if (shape[i] != 1) {
      if (non_unit_cnt >= 4) {
        result.reason = DiagReasonCode::kDimMismatch;
        return result;
      }
      non_unit[non_unit_cnt++] = shape[i];
    }
  }

  if (non_unit_cnt != 2) {
    result.reason = DiagReasonCode::kDimMismatch;
    return result;
  }

  const int32_t dim1 = non_unit[0];
  const int32_t dim2 = non_unit[1];
  const int32_t expected_ch = ExpectedClsChannels(schema) + 4;
  bool is_ch_first = dim1 < dim2;
  if (dim1 == expected_ch && dim2 != expected_ch) {
    is_ch_first = true;
  } else if (dim2 == expected_ch && dim1 != expected_ch) {
    is_ch_first = false;
  }

  const int32_t num_channels = is_ch_first ? dim1 : dim2;
  const int32_t num_anchors = is_ch_first ? dim2 : dim1;
  if (num_channels <= 4 || num_anchors <= 0) {
    result.reason = DiagReasonCode::kLenShort;
    return result;
  }

  const size_t matrix_elems = static_cast<size_t>(num_channels) * static_cast<size_t>(num_anchors);
  bool is_fp16 = false;
  if (total_elems > 0 && byte_length == static_cast<size_t>(total_elems) * 2) {
    is_fp16 = true;
  } else if (byte_length >= matrix_elems * 4) {
    is_fp16 = false;
  } else if (byte_length >= matrix_elems * 2) {
    is_fp16 = true;
  } else {
    result.reason = DiagReasonCode::kLenShort;
    return result;
  }

  TensorAccessor accessor(buffer_bytes, is_fp16);
  result.valid = true;

  const int32_t num_classes = num_channels - 4;
  int32_t target_classes[5];
  int32_t target_count = 0;
  GetTargetClasses(schema, target_classes, target_count);

  const LetterboxMeta lb = ComputeLetterbox(src_w, src_h, input_w, input_h);
  const float inv_scale = 1.0f / lb.scale;

  float max_any = 0.0f;
  float max_veh = 0.0f;
  bool has_any = false;
  bool has_veh = false;
  std::vector<DecodedBoxItem> candidates;

  for (int32_t a = 0; a < num_anchors; ++a) {
    int32_t best_cls = -1;
    float best_score = conf_threshold;

    for (int32_t t = 0; t < target_count; ++t) {
      const int32_t cls_id = target_classes[t];
      if (cls_id >= num_classes) {
        continue;
      }
      const int32_t ch = 4 + cls_id;
      const size_t idx = is_ch_first
          ? static_cast<size_t>(ch) * num_anchors + a
          : static_cast<size_t>(a) * num_channels + ch;
      const float score = accessor.Read(idx);
      if (!std::isfinite(score)) {
        result.is_degenerate = true;
        result.reason = DiagReasonCode::kNanInf;
        result.max_any_score = has_any ? max_any : 0.0f;
        result.max_vehicle_score = has_veh ? max_veh : 0.0f;
        return result;
      }
      if (score < -0.5f || score > 1.5f) {
        result.is_degenerate = true;
        result.reason = DiagReasonCode::kOutOfRange;
        result.max_any_score = has_any ? max_any : 0.0f;
        result.max_vehicle_score = has_veh ? max_veh : 0.0f;
        return result;
      }
      if (!has_veh || score > max_veh) {
        max_veh = score;
        has_veh = true;
      }
      if (!has_any || score > max_any) {
        max_any = score;
        has_any = true;
      }
      if (score >= best_score) {
        best_score = score;
        best_cls = cls_id;
      }
    }

    if (best_cls < 0) {
      continue;
    }

    const int32_t cat = MapClassToCategory(best_cls, schema);
    if (cat < 0) {
      continue;
    }

    float cx = is_ch_first ? accessor.Read(a) : accessor.Read(static_cast<size_t>(a) * num_channels);
    float cy = is_ch_first ? accessor.Read(num_anchors + a) : accessor.Read(static_cast<size_t>(a) * num_channels + 1);
    float bw = is_ch_first ? accessor.Read(static_cast<size_t>(num_anchors) * 2 + a) : accessor.Read(static_cast<size_t>(a) * num_channels + 2);
    float bh = is_ch_first ? accessor.Read(static_cast<size_t>(num_anchors) * 3 + a) : accessor.Read(static_cast<size_t>(a) * num_channels + 3);

    if (cx <= 2.0f && cy <= 2.0f && bw <= 1.5f && bh <= 1.5f) {
      cx *= static_cast<float>(lb.input_w);
      cy *= static_cast<float>(lb.input_h);
      bw *= static_cast<float>(lb.input_w);
      bh *= static_cast<float>(lb.input_h);
    }
    if (bw <= 0.0f || bh <= 0.0f) {
      continue;
    }

    const float raw_l = (cx - bw * 0.5f - lb.pad_x) * inv_scale;
    const float raw_t = (cy - bh * 0.5f - lb.pad_y) * inv_scale;
    const float raw_r = (cx + bw * 0.5f - lb.pad_x) * inv_scale;
    const float raw_b = (cy + bh * 0.5f - lb.pad_y) * inv_scale;

    const float cl = ClampFloat(std::min(raw_l, raw_r), 0.0f, static_cast<float>(lb.src_w));
    const float cr = ClampFloat(std::max(raw_l, raw_r), cl, static_cast<float>(lb.src_w));
    const float ct = ClampFloat(std::min(raw_t, raw_b), 0.0f, static_cast<float>(lb.src_h));
    const float cb = ClampFloat(std::max(raw_t, raw_b), ct, static_cast<float>(lb.src_h));

    const float out_w = cr - cl;
    const float out_h = cb - ct;
    if (cat == static_cast<int32_t>(CategoryCode::kLicensePlate)) {
      if (out_h < min_plate_height_px || out_w < 24.0f) {
        continue;
      }
    } else if (out_w < min_vehicle_width_px || out_h < 32.0f) {
      continue;
    }

    DecodedBoxItem item;
    item.category = cat;
    item.confidence = best_score;
    item.left = cl;
    item.top = ct;
    item.right = cr;
    item.bottom = cb;
    candidates.push_back(item);
  }

  // 步长抽样检查坐标与非目标通道退化
  const int32_t sample_stride = std::max(1, num_anchors / 128);
  for (int32_t a = 0; a < num_anchors; a += sample_stride) {
    for (int32_t c = 0; c < 4; ++c) {
      const size_t idx = is_ch_first
          ? static_cast<size_t>(c) * num_anchors + a
          : static_cast<size_t>(a) * num_channels + c;
      if (!std::isfinite(accessor.Read(idx))) {
        result.is_degenerate = true;
        result.reason = DiagReasonCode::kNanInf;
        result.max_any_score = has_any ? max_any : 0.0f;
        result.max_vehicle_score = has_veh ? max_veh : 0.0f;
        return result;
      }
    }
    for (int32_t cls_id = 0; cls_id < num_classes; ++cls_id) {
      const int32_t ch = 4 + cls_id;
      const size_t idx = is_ch_first
          ? static_cast<size_t>(ch) * num_anchors + a
          : static_cast<size_t>(a) * num_channels + ch;
      const float sc = accessor.Read(idx);
      if (!std::isfinite(sc)) {
        result.is_degenerate = true;
        result.reason = DiagReasonCode::kNanInf;
        result.max_any_score = has_any ? max_any : 0.0f;
        result.max_vehicle_score = has_veh ? max_veh : 0.0f;
        return result;
      }
      if (sc < -0.5f || sc > 1.5f) {
        result.is_degenerate = true;
        result.reason = DiagReasonCode::kOutOfRange;
        result.max_any_score = has_any ? max_any : 0.0f;
        result.max_vehicle_score = has_veh ? max_veh : 0.0f;
        return result;
      }
      if (!has_any || sc > max_any) {
        max_any = sc;
        has_any = true;
      }
    }
  }

  result.max_any_score = has_any ? max_any : 0.0f;
  result.max_vehicle_score = has_veh ? max_veh : 0.0f;

  if (!has_any || max_any <= 0.0001f) {
    result.is_degenerate = true;
    result.reason = DiagReasonCode::kAllZero;
    return result;
  }

  result.is_degenerate = false;
  result.reason = DiagReasonCode::kOk;
  result.detections = ApplyClassWiseNms(candidates, iou_threshold, max_detections);
  return result;
}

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
    bool enhance_contrast) {
  CompactOcrResult res;
  if (!bgra_pixels || frame_w <= 0 || frame_h <= 0 ||
      byte_length < static_cast<size_t>(frame_w) * static_cast<size_t>(frame_h) * 4) {
    return res;
  }

  const float raw_l = ClampFloat(std::min(left, right), 0.0f, static_cast<float>(frame_w));
  const float raw_r = ClampFloat(std::max(left, right), raw_l, static_cast<float>(frame_w));
  const float raw_t = ClampFloat(std::min(top, bottom), 0.0f, static_cast<float>(frame_h));
  const float raw_b = ClampFloat(std::max(top, bottom), raw_t, static_cast<float>(frame_h));

  const int32_t crop_x = static_cast<int32_t>(std::floor(raw_l));
  const int32_t crop_y = static_cast<int32_t>(std::floor(raw_t));
  const int32_t crop_w = static_cast<int32_t>(std::floor(raw_r)) - crop_x;
  const int32_t crop_h = static_cast<int32_t>(std::floor(raw_b)) - crop_y;
  if (crop_w < 16 || crop_h < 8) {
    return res;
  }

  const int32_t safe_max_raw = std::max(64, max_raw_side);
  const int32_t step_w = (crop_w + safe_max_raw - 1) / safe_max_raw;
  const int32_t step_h = (crop_h + safe_max_raw - 1) / safe_max_raw;
  const int32_t step = std::max(1, std::max(step_w, step_h));

  const int32_t content_w = std::max(1, crop_w / step);
  const int32_t content_h = std::max(1, crop_h / step);
  const int32_t safe_pad = std::max(0, pad_px);
  int32_t canvas_w = content_w + safe_pad * 2;
  int32_t canvas_h = content_h + safe_pad * 2;

  constexpr float kMaxCompactAspect = 6.5f;
  if (static_cast<float>(canvas_w) / static_cast<float>(std::max(1, canvas_h)) > kMaxCompactAspect) {
    canvas_h = static_cast<int32_t>(std::ceil(static_cast<float>(canvas_w) / kMaxCompactAspect));
  }
  if (static_cast<float>(canvas_h) / static_cast<float>(std::max(1, canvas_w)) > kMaxCompactAspect) {
    canvas_w = static_cast<int32_t>(std::ceil(static_cast<float>(canvas_h) / kMaxCompactAspect));
  }

  const int32_t offset_x = std::max(0, (canvas_w - content_w) / 2);
  const int32_t offset_y = std::max(0, (canvas_h - content_h) / 2);

  res.rgba_pixels.resize(static_cast<size_t>(canvas_w) * static_cast<size_t>(canvas_h) * 4);
  for (size_t i = 0; i < res.rgba_pixels.size(); i += 4) {
    res.rgba_pixels[i] = 128;
    res.rgba_pixels[i + 1] = 128;
    res.rgba_pixels[i + 2] = 128;
    res.rgba_pixels[i + 3] = 255;
  }

  const size_t frame_stride = static_cast<size_t>(frame_w) * 4;
  for (int32_t dy = 0; dy < content_h; ++dy) {
    const int32_t sy = std::min(frame_h - 1, crop_y + dy * step);
    const uint8_t* src_row = bgra_pixels + static_cast<size_t>(sy) * frame_stride;
    uint8_t* dst_row =
        res.rgba_pixels.data() + (static_cast<size_t>(offset_y + dy) * canvas_w + offset_x) * 4;
    for (int32_t dx = 0; dx < content_w; ++dx) {
      const int32_t sx = std::min(frame_w - 1, crop_x + dx * step);
      const uint8_t* sp = src_row + static_cast<size_t>(sx) * 4;
      uint8_t* dp = dst_row + static_cast<size_t>(dx) * 4;
      dp[0] = sp[2];
      dp[1] = sp[1];
      dp[2] = sp[0];
      dp[3] = 255;
    }
  }

  if (enhance_contrast) {
    int32_t hist[256] = {0};
    int32_t sample_count = 0;
    for (int32_t y = 0; y < content_h; ++y) {
      const uint8_t* row =
          res.rgba_pixels.data() + (static_cast<size_t>(offset_y + y) * canvas_w + offset_x) * 4;
      for (int32_t x = 0; x < content_w; ++x) {
        const uint8_t* p = row + static_cast<size_t>(x) * 4;
        const int32_t lum = (p[0] * 77 + p[1] * 150 + p[2] * 29) >> 8;
        hist[lum] += 1;
        sample_count += 1;
      }
    }
    if (sample_count > 16) {
      const int32_t low_target = std::max(1, static_cast<int32_t>(std::floor(sample_count * 0.02f)));
      const int32_t high_target =
          std::max(low_target + 1, static_cast<int32_t>(std::floor(sample_count * 0.98f)));
      int32_t acc = 0;
      int32_t low_val = 0;
      for (int32_t i = 0; i < 256; ++i) {
        acc += hist[i];
        if (acc >= low_target) {
          low_val = i;
          break;
        }
      }
      acc = 0;
      int32_t high_val = 255;
      for (int32_t i = 0; i < 256; ++i) {
        acc += hist[i];
        if (acc >= high_target) {
          high_val = i;
          break;
        }
      }
      const int32_t range = high_val - low_val;
      if (range >= 15 && range <= 195) {
        const float gain = std::min(2.4f, 255.0f / static_cast<float>(range));
        const float center = (low_val + high_val) * 0.5f;
        uint8_t lut[256];
        for (int32_t v = 0; v < 256; ++v) {
          const int32_t stretched = static_cast<int32_t>(std::lround((v - center) * gain + 127.5f));
          lut[v] = static_cast<uint8_t>(ClampInt(stretched, 0, 255));
        }
        for (int32_t y = 0; y < content_h; ++y) {
          uint8_t* row =
              res.rgba_pixels.data() + (static_cast<size_t>(offset_y + y) * canvas_w + offset_x) * 4;
          for (int32_t x = 0; x < content_w; ++x) {
            uint8_t* p = row + static_cast<size_t>(x) * 4;
            p[0] = lut[p[0]];
            p[1] = lut[p[1]];
            p[2] = lut[p[2]];
          }
        }
      }
    }
  }

  const int32_t safe_target_w = std::max(kMinCoreVisionWidth, target_min_w);
  const int32_t safe_target_h = std::max(kMinCoreVisionHeight, target_min_h);
  const int32_t safe_max_out =
      std::min(kMaxCoreVisionSide, std::max(std::max(safe_target_w, safe_target_h), max_out_side));

  const float desired_scale = std::max(
      1.0f,
      std::max(
          static_cast<float>(safe_target_w) / static_cast<float>(std::max(1, canvas_w)),
          static_cast<float>(safe_target_h) / static_cast<float>(std::max(1, canvas_h))));
  const float max_allowed_scale = std::max(
      1.0f,
      std::min(
          static_cast<float>(safe_max_out) / static_cast<float>(std::max(1, canvas_w)),
          static_cast<float>(safe_max_out) / static_cast<float>(std::max(1, canvas_h))));

  res.valid = true;
  res.width = canvas_w;
  res.height = canvas_h;
  res.crop_width = crop_w;
  res.crop_height = crop_h;
  res.recommended_scale = ClampFloat(desired_scale, 1.0f, max_allowed_scale);
  return res;
}

}  // namespace carpal
