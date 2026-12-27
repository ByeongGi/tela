#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace tela::embed::rocm {

class Projection {
 public:
  explicit Projection(const char* path);
  ~Projection() noexcept;
  Projection(const Projection&) = delete;
  Projection& operator=(const Projection&) = delete;

  void patchify(const float* latent, int t, int h, int w, float* rows, hipStream_t stream) const;
  void denoise(const float* rows, int t, int h, int w, const float* x, float sigma, float* out,
               hipStream_t stream, const float* mask = nullptr) const;
  void project(const float* rows, int n, int k, const std::uint16_t* weights, const float* bias,
               std::uint16_t* output, hipStream_t stream) const;

 private:
  hipModule_t module_{};
  hipFunction_t patchify_{};
  hipFunction_t project_{};
  hipFunction_t denoise_{};
};

}  // namespace tela::embed::rocm
