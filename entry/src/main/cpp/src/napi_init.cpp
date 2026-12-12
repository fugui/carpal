#include <napi/native_api.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "carpal_vision_core.h"

namespace {

struct BufferView {
  uint8_t* data = nullptr;
  size_t byte_length = 0;
  bool valid = false;
};

/**
 * 统一读取 ArrayBuffer 或 TypedArray 底层指针及字节长度。
 * 注意：napi_get_typedarray_info 返回的 data 已指向 byte_offset 位置，不可重复加偏移。
 */
BufferView ExtractBufferView(napi_env env, napi_value val) {
  BufferView view;
  if (val == nullptr) {
    return view;
  }

  bool is_arraybuffer = false;
  if (napi_is_arraybuffer(env, val, &is_arraybuffer) == napi_ok && is_arraybuffer) {
    void* ptr = nullptr;
    size_t len = 0;
    if (napi_get_arraybuffer_info(env, val, &ptr, &len) == napi_ok && ptr != nullptr) {
      view.data = static_cast<uint8_t*>(ptr);
      view.byte_length = len;
      view.valid = true;
    }
    return view;
  }

  bool is_typedarray = false;
  if (napi_is_typedarray(env, val, &is_typedarray) == napi_ok && is_typedarray) {
    napi_typedarray_type type;
    size_t elem_len = 0;
    void* ptr = nullptr;
    napi_value ab = nullptr;
    size_t byte_offset = 0;
    if (napi_get_typedarray_info(env, val, &type, &elem_len, &ptr, &ab, &byte_offset) == napi_ok &&
        ptr != nullptr) {
      size_t elem_size = 1;
      switch (type) {
        case napi_int16_array:
        case napi_uint16_array:
          elem_size = 2;
          break;
        case napi_int32_array:
        case napi_uint32_array:
        case napi_float32_array:
          elem_size = 4;
          break;
        case napi_float64_array:
        case napi_bigint64_array:
        case napi_biguint64_array:
          elem_size = 8;
          break;
        default:
          elem_size = 1;
          break;
      }
      view.data = static_cast<uint8_t*>(ptr);
      view.byte_length = elem_len * elem_size;
      view.valid = true;
    }
  }
  return view;
}

bool GetInt32Arg(napi_env env, napi_value val, int32_t& out) {
  return napi_get_value_int32(env, val, &out) == napi_ok;
}

bool GetDoubleArg(napi_env env, napi_value val, double& out) {
  return napi_get_value_double(env, val, &out) == napi_ok;
}

bool GetBoolArg(napi_env env, napi_value val, bool& out) {
  return napi_get_value_bool(env, val, &out) == napi_ok;
}

bool ExtractInt32Array(napi_env env, napi_value arr_val, std::vector<int32_t>& out) {
  bool is_array = false;
  if (napi_is_array(env, arr_val, &is_array) != napi_ok || !is_array) {
    return false;
  }
  uint32_t len = 0;
  if (napi_get_array_length(env, arr_val, &len) != napi_ok) {
    return false;
  }
  out.resize(len);
  for (uint32_t i = 0; i < len; ++i) {
    napi_value elem = nullptr;
    if (napi_get_element(env, arr_val, i, &elem) != napi_ok ||
        napi_get_value_int32(env, elem, &out[i]) != napi_ok) {
      return false;
    }
  }
  return true;
}

carpal::ModelSchema ToModelSchema(int32_t code) {
  switch (code) {
    case 1:
      return carpal::ModelSchema::kJoint2;
    case 2:
      return carpal::ModelSchema::kJoint5;
    case 3:
      return carpal::ModelSchema::kPlate1;
    case 0:
    default:
      return carpal::ModelSchema::kCoco80;
  }
}

napi_value PackDecodeResultToFloat32Array(napi_env env, const carpal::YoloDecodeOutput& out) {
  const size_t det_count = out.detections.size();
  const size_t float_count = 6 + det_count * 6;
  void* raw_data = nullptr;
  napi_value ab = nullptr;
  if (napi_create_arraybuffer(env, float_count * sizeof(float), &raw_data, &ab) != napi_ok ||
      raw_data == nullptr) {
    return nullptr;
  }
  float* arr = static_cast<float*>(raw_data);
  arr[0] = out.valid ? 1.0f : 0.0f;
  arr[1] = out.is_degenerate ? 1.0f : 0.0f;
  arr[2] = static_cast<float>(out.reason);
  arr[3] = out.max_any_score;
  arr[4] = out.max_vehicle_score;
  arr[5] = static_cast<float>(det_count);
  for (size_t i = 0; i < det_count; ++i) {
    const size_t base = 6 + i * 6;
    const carpal::DecodedBoxItem& d = out.detections[i];
    arr[base] = static_cast<float>(d.category);
    arr[base + 1] = d.confidence;
    arr[base + 2] = d.left;
    arr[base + 3] = d.top;
    arr[base + 4] = d.right;
    arr[base + 5] = d.bottom;
  }

  napi_value typed_arr = nullptr;
  if (napi_create_typedarray(env, napi_float32_array, float_count, ab, 0, &typed_arr) != napi_ok) {
    return nullptr;
  }
  return typed_arr;
}

napi_value GetUndefined(napi_env env) {
  napi_value undef = nullptr;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value GetNull(napi_env env) {
  napi_value n = nullptr;
  napi_get_null(env, &n);
  return n;
}

static napi_value NapiPreprocessBgraToYolo(napi_env env, napi_callback_info info) {
  size_t argc = 9;
  napi_value args[9] = {nullptr};
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 8) {
    return GetUndefined(env);
  }

  BufferView src = ExtractBufferView(env, args[0]);
  int32_t src_w = 0, src_h = 0, input_w = 0, input_h = 0;
  bool is_bgra = true, is_nhwc = false, output_fp16 = false;
  if (!src.valid || !GetInt32Arg(env, args[1], src_w) || !GetInt32Arg(env, args[2], src_h) ||
      !GetInt32Arg(env, args[3], input_w) || !GetInt32Arg(env, args[4], input_h) ||
      !GetBoolArg(env, args[5], is_bgra) || !GetBoolArg(env, args[6], is_nhwc) ||
      !GetBoolArg(env, args[7], output_fp16)) {
    return GetUndefined(env);
  }

  const size_t needed_bytes =
      static_cast<size_t>(input_w) * static_cast<size_t>(input_h) * 3 * (output_fp16 ? 2 : 4);

  napi_value out_ab = nullptr;
  uint8_t* out_ptr = nullptr;
  size_t out_len = 0;
  bool reused = false;

  if (argc >= 9) {
    napi_valuetype arg8_type = napi_undefined;
    if (napi_typeof(env, args[8], &arg8_type) == napi_ok && arg8_type != napi_undefined &&
        arg8_type != napi_null) {
      BufferView out_view = ExtractBufferView(env, args[8]);
      if (out_view.valid && out_view.byte_length >= needed_bytes) {
        out_ptr = out_view.data;
        out_len = out_view.byte_length;
        out_ab = args[8];
        reused = true;
      }
    }
  }

  if (!reused) {
    void* raw_out = nullptr;
    if (napi_create_arraybuffer(env, needed_bytes, &raw_out, &out_ab) != napi_ok ||
        raw_out == nullptr) {
      return GetUndefined(env);
    }
    out_ptr = static_cast<uint8_t*>(raw_out);
    out_len = needed_bytes;
  }

  if (!carpal::PreprocessBgraToYolo(
          src.data,
          src.byte_length,
          src_w,
          src_h,
          input_w,
          input_h,
          is_bgra,
          is_nhwc,
          output_fp16,
          out_ptr,
          out_len)) {
    return GetUndefined(env);
  }
  return out_ab;
}

static napi_value NapiPreprocessNv21ToYolo(napi_env env, napi_callback_info info) {
  size_t argc = 10;
  napi_value args[10] = {nullptr};
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 9) {
    return GetUndefined(env);
  }

  BufferView src = ExtractBufferView(env, args[0]);
  int32_t src_w = 0, src_h = 0, row_stride = 0, rot_deg = 0, input_w = 0, input_h = 0;
  bool is_nhwc = false, output_fp16 = false;
  if (!src.valid || !GetInt32Arg(env, args[1], src_w) || !GetInt32Arg(env, args[2], src_h) ||
      !GetInt32Arg(env, args[3], row_stride) || !GetInt32Arg(env, args[4], rot_deg) ||
      !GetInt32Arg(env, args[5], input_w) || !GetInt32Arg(env, args[6], input_h) ||
      !GetBoolArg(env, args[7], is_nhwc) || !GetBoolArg(env, args[8], output_fp16)) {
    return GetUndefined(env);
  }

  const size_t needed_bytes =
      static_cast<size_t>(input_w) * static_cast<size_t>(input_h) * 3 * (output_fp16 ? 2 : 4);

  napi_value out_ab = nullptr;
  uint8_t* out_ptr = nullptr;
  size_t out_len = 0;
  bool reused = false;

  if (argc >= 10) {
    napi_valuetype arg9_type = napi_undefined;
    if (napi_typeof(env, args[9], &arg9_type) == napi_ok && arg9_type != napi_undefined &&
        arg9_type != napi_null) {
      BufferView out_view = ExtractBufferView(env, args[9]);
      if (out_view.valid && out_view.byte_length >= needed_bytes) {
        out_ptr = out_view.data;
        out_len = out_view.byte_length;
        out_ab = args[9];
        reused = true;
      }
    }
  }

  if (!reused) {
    void* raw_out = nullptr;
    if (napi_create_arraybuffer(env, needed_bytes, &raw_out, &out_ab) != napi_ok ||
        raw_out == nullptr) {
      return GetUndefined(env);
    }
    out_ptr = static_cast<uint8_t*>(raw_out);
    out_len = needed_bytes;
  }

  if (!carpal::PreprocessNv21ToYolo(
          src.data,
          src.byte_length,
          src_w,
          src_h,
          row_stride,
          rot_deg,
          input_w,
          input_h,
          is_nhwc,
          output_fp16,
          out_ptr,
          out_len)) {
    return GetUndefined(env);
  }
  return out_ab;
}

static napi_value NapiDecodeYoloRawHeads(napi_env env, napi_callback_info info) {
  size_t argc = 12;
  napi_value args[12] = {nullptr};
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 12) {
    return GetUndefined(env);
  }

  uint32_t buf_len = 0, shape_len = 0;
  if (napi_get_array_length(env, args[0], &buf_len) != napi_ok ||
      napi_get_array_length(env, args[1], &shape_len) != napi_ok || buf_len != shape_len ||
      buf_len < 6) {
    return GetUndefined(env);
  }

  std::vector<carpal::RawHeadView> heads(buf_len);
  for (uint32_t i = 0; i < buf_len; ++i) {
    napi_value buf_el = nullptr, shape_el = nullptr;
    if (napi_get_element(env, args[0], i, &buf_el) != napi_ok ||
        napi_get_element(env, args[1], i, &shape_el) != napi_ok) {
      return GetUndefined(env);
    }
    BufferView bv = ExtractBufferView(env, buf_el);
    if (!bv.valid || !ExtractInt32Array(env, shape_el, heads[i].shape)) {
      return GetUndefined(env);
    }
    heads[i].bytes = bv.data;
    heads[i].byte_length = bv.byte_length;
  }

  int32_t src_w = 0, src_h = 0, input_w = 0, input_h = 0, schema_code = 0, max_det = 20;
  double conf_th = 0.28, iou_th = 0.45, min_veh_w = 48.0, min_plate_h = 16.0;
  if (!GetInt32Arg(env, args[2], src_w) || !GetInt32Arg(env, args[3], src_h) ||
      !GetInt32Arg(env, args[4], input_w) || !GetInt32Arg(env, args[5], input_h) ||
      !GetInt32Arg(env, args[6], schema_code) || !GetDoubleArg(env, args[7], conf_th) ||
      !GetDoubleArg(env, args[8], iou_th) || !GetDoubleArg(env, args[9], min_veh_w) ||
      !GetDoubleArg(env, args[10], min_plate_h) || !GetInt32Arg(env, args[11], max_det)) {
    return GetUndefined(env);
  }

  const carpal::YoloDecodeOutput decoded = carpal::DecodeYoloRawHeads(
      heads,
      src_w,
      src_h,
      input_w,
      input_h,
      ToModelSchema(schema_code),
      static_cast<float>(conf_th),
      static_cast<float>(iou_th),
      static_cast<float>(min_veh_w),
      static_cast<float>(min_plate_h),
      max_det);

  napi_value res = PackDecodeResultToFloat32Array(env, decoded);
  return res != nullptr ? res : GetUndefined(env);
}

static napi_value NapiDecodeYoloSingleHead(napi_env env, napi_callback_info info) {
  size_t argc = 12;
  napi_value args[12] = {nullptr};
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 12) {
    return GetUndefined(env);
  }

  BufferView out_view = ExtractBufferView(env, args[0]);
  std::vector<int32_t> shape;
  if (!out_view.valid || !ExtractInt32Array(env, args[1], shape)) {
    return GetUndefined(env);
  }

  int32_t src_w = 0, src_h = 0, input_w = 0, input_h = 0, schema_code = 0, max_det = 20;
  double conf_th = 0.28, iou_th = 0.45, min_veh_w = 48.0, min_plate_h = 16.0;
  if (!GetInt32Arg(env, args[2], src_w) || !GetInt32Arg(env, args[3], src_h) ||
      !GetInt32Arg(env, args[4], input_w) || !GetInt32Arg(env, args[5], input_h) ||
      !GetInt32Arg(env, args[6], schema_code) || !GetDoubleArg(env, args[7], conf_th) ||
      !GetDoubleArg(env, args[8], iou_th) || !GetDoubleArg(env, args[9], min_veh_w) ||
      !GetDoubleArg(env, args[10], min_plate_h) || !GetInt32Arg(env, args[11], max_det)) {
    return GetUndefined(env);
  }

  const carpal::YoloDecodeOutput decoded = carpal::DecodeYoloSingleHead(
      out_view.data,
      out_view.byte_length,
      shape,
      src_w,
      src_h,
      input_w,
      input_h,
      ToModelSchema(schema_code),
      static_cast<float>(conf_th),
      static_cast<float>(iou_th),
      static_cast<float>(min_veh_w),
      static_cast<float>(min_plate_h),
      max_det);

  napi_value res = PackDecodeResultToFloat32Array(env, decoded);
  return res != nullptr ? res : GetUndefined(env);
}

static napi_value NapiExtractCompactOcrRgba(napi_env env, napi_callback_info info) {
  size_t argc = 14;
  napi_value args[14] = {nullptr};
  if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 14) {
    return GetNull(env);
  }

  BufferView bgra_view = ExtractBufferView(env, args[0]);
  BufferView meta_view = ExtractBufferView(env, args[13]);
  int32_t frame_w = 0, frame_h = 0;
  double left = 0, top = 0, right = 0, bottom = 0;
  int32_t max_raw_side = 320, pad_px = 10, target_min_w = 320, target_min_h = 130, max_out_side = 960;
  bool enhance_contrast = true;

  if (!bgra_view.valid || !meta_view.valid || meta_view.byte_length < 5 * sizeof(float) ||
      !GetInt32Arg(env, args[1], frame_w) || !GetInt32Arg(env, args[2], frame_h) ||
      !GetDoubleArg(env, args[3], left) || !GetDoubleArg(env, args[4], top) ||
      !GetDoubleArg(env, args[5], right) || !GetDoubleArg(env, args[6], bottom) ||
      !GetInt32Arg(env, args[7], max_raw_side) || !GetInt32Arg(env, args[8], pad_px) ||
      !GetInt32Arg(env, args[9], target_min_w) || !GetInt32Arg(env, args[10], target_min_h) ||
      !GetInt32Arg(env, args[11], max_out_side) || !GetBoolArg(env, args[12], enhance_contrast)) {
    return GetNull(env);
  }

  const carpal::CompactOcrResult ocr_res = carpal::ExtractCompactOcrRgba(
      bgra_view.data,
      bgra_view.byte_length,
      frame_w,
      frame_h,
      static_cast<float>(left),
      static_cast<float>(top),
      static_cast<float>(right),
      static_cast<float>(bottom),
      max_raw_side,
      pad_px,
      target_min_w,
      target_min_h,
      max_out_side,
      enhance_contrast);

  if (!ocr_res.valid || ocr_res.rgba_pixels.empty()) {
    return GetNull(env);
  }

  float* out_meta = reinterpret_cast<float*>(meta_view.data);
  out_meta[0] = static_cast<float>(ocr_res.width);
  out_meta[1] = static_cast<float>(ocr_res.height);
  out_meta[2] = static_cast<float>(ocr_res.crop_width);
  out_meta[3] = static_cast<float>(ocr_res.crop_height);
  out_meta[4] = ocr_res.recommended_scale;

  void* dst_ptr = nullptr;
  napi_value ab = nullptr;
  const size_t pixel_bytes = ocr_res.rgba_pixels.size();
  if (napi_create_arraybuffer(env, pixel_bytes, &dst_ptr, &ab) != napi_ok || dst_ptr == nullptr) {
    return GetNull(env);
  }
  std::memcpy(dst_ptr, ocr_res.rgba_pixels.data(), pixel_bytes);

  napi_value uint8_arr = nullptr;
  if (napi_create_typedarray(env, napi_uint8_array, pixel_bytes, ab, 0, &uint8_arr) != napi_ok) {
    return GetNull(env);
  }
  return uint8_arr;
}

}  // namespace

EXTERN_C_START
static napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
      {"preprocessBgraToYolo", nullptr, NapiPreprocessBgraToYolo, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"preprocessNv21ToYolo", nullptr, NapiPreprocessNv21ToYolo, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"decodeYoloRawHeads", nullptr, NapiDecodeYoloRawHeads, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"decodeYoloSingleHead", nullptr, NapiDecodeYoloSingleHead, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"extractCompactOcrRgba", nullptr, NapiExtractCompactOcrRgba, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}
EXTERN_C_END

static napi_module carpalNativeModule = {
    1,
    0,
    nullptr,
    Init,
    "carpal_native",
    nullptr,
    {0},
};

extern "C" __attribute__((constructor)) void RegisterCarpalNativeModule(void) {
  napi_module_register(&carpalNativeModule);
}
