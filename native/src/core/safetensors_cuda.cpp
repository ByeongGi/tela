#include "core/safetensors.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/parse_text.h"

#include <cstring>
#include <stdexcept>

namespace tela {
namespace {

void check_bytes(std::string_view name, const TensorView& v, std::size_t count, std::size_t elem_bytes) {
  if (v.bytes != count * elem_bytes)
    throw std::runtime_error(std::string(name) + ": got " + std::to_string(v.bytes) + " bytes, expected " +
                             std::to_string(count * elem_bytes));
}

template <class T>
constexpr Dtype float_dtype() {
  if constexpr (std::is_same_v<T, float>) return Dtype::f32;
  else if constexpr (std::is_same_v<T, __half>) return Dtype::f16;
  else return Dtype::bf16;
}

template <class Src>
Src load_unaligned(const std::byte* p) {
  Src val;
  std::memcpy(&val, p, sizeof(Src));
  return val;
}

template <class Src, class T>
void convert_float(std::string_view name, const TensorView& v, T* dst, std::size_t count) {
  check_bytes(name, v, count, sizeof(Src));
  for (std::size_t i = 0; i < count; ++i)
    dst[i] = from_f32<T>(to_f32(load_unaligned<Src>(v.data + i * sizeof(Src))));
}

template <class T>
void read_float_into(const Safetensors& file, std::string_view name, T* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == float_dtype<T>()) {
    check_bytes(name, v, count, sizeof(T));
    if (v.bytes > 0) std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    convert_float<float>(name, v, dst, count);
  } else if (v.dtype == Dtype::f16) {
    convert_float<__half>(name, v, dst, count);
  } else if (v.dtype == Dtype::bf16) {
    convert_float<__nv_bfloat16>(name, v, dst, count);
  } else if (v.dtype == Dtype::f8_e4m3) {
    check_bytes(name, v, count, 1);
    for (std::size_t i = 0; i < count; ++i)
      dst[i] = from_f32<T>(decode_e4m3(static_cast<std::uint8_t>(v.data[i])));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype " + dtype_name(v.dtype) + " for " +
                             dtype_name(float_dtype<T>()) + " read");
  }
}

}  // namespace

void SafetensorsStreamWriter::write_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (dev_stage_.size() < bytes) dev_stage_.resize(bytes);
  CUDA_CHECK(cudaMemcpyAsync(dev_stage_.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  write_host(dev_stage_.data(), bytes);
}

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count) {
  read_float_into(file, name, dst, count);
}

void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count) {
  read_float_into(file, name, dst, count);
}

void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count) {
  read_float_into(file, name, dst, count);
}

double read_scalar_f64(const Safetensors& file, std::string_view name) {
  const TensorView& v = file.at(name);
  const bool is_scalar = v.shape.empty() || (v.shape.size() == 1 && v.shape[0] == 1);
  if (!is_scalar)
    throw std::runtime_error(parse::utf8_from_path(file.path()) + ": " + std::string(name) + " has shape " +
                             format_shape(v.shape) + ", expected scalar [] or [1]");
  switch (v.dtype) {
    case Dtype::f32: check_bytes(name, v, 1, 4); return double(load_unaligned<float>(v.data));
    case Dtype::f16: check_bytes(name, v, 1, 2); return double(to_f32(load_unaligned<__half>(v.data)));
    case Dtype::bf16: check_bytes(name, v, 1, 2); return double(to_f32(load_unaligned<__nv_bfloat16>(v.data)));
    case Dtype::f64: check_bytes(name, v, 1, 8); return load_unaligned<double>(v.data);
    case Dtype::i32: check_bytes(name, v, 1, 4); return double(load_unaligned<std::int32_t>(v.data));
    case Dtype::i64: check_bytes(name, v, 1, 8); return double(load_unaligned<std::int64_t>(v.data));
    default:
      throw std::runtime_error(parse::utf8_from_path(file.path()) + ": " + std::string(name) +
                               " has unsupported scalar dtype " + dtype_name(v.dtype));
  }
}

}
