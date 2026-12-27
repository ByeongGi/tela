#pragma once

#include "core/safetensors_host.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <type_traits>

namespace tela {

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count);
double read_scalar_f64(const Safetensors& file, std::string_view name);

template <class T>
std::vector<T> read_as(const Safetensors& file, std::string_view name) {
  const TensorView& v = file.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
  std::vector<T> out(count);
  read_into(file, name, out.data(), count);
  return out;
}

template <class T>
void queue_or_convert(const Safetensors& file, std::string_view name, std::span<const std::int64_t> shape, T* dst,
                      std::vector<HostCopy>& batch) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>,
                "queue_or_convert: unsupported float type");
  constexpr Dtype target =
      std::is_same_v<T, float> ? Dtype::f32 : (std::is_same_v<T, __half> ? Dtype::f16 : Dtype::bf16);
  const TensorView& v = expect_float(file, name, shape);
  if (v.dtype == target) {
    batch.push_back({dst, file.slice(v)});
  } else {
    std::size_t count = 1;
    for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
    read_into(file, name, dst, count);
  }
}

template <class T>
void queue_or_convert(const Safetensors& file, std::string_view name, std::initializer_list<std::int64_t> shape, T* dst,
                      std::vector<HostCopy>& batch) {
  queue_or_convert(file, name, std::span<const std::int64_t>(shape.begin(), shape.size()), dst, batch);
}

}
