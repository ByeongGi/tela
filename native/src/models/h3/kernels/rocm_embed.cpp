#include "models/h3/kernels/rocm_embed.h"

#include "core/math.h"
#include "models/h3/config.h"

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::embed::rocm {
namespace {

void check(hipError_t status, const char* operation) {
  if (status != hipSuccess) throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}

std::size_t patch_elements(int t, int h, int w) {
  static_assert(model::patch == 2);
  if (t <= 0 || h <= 0 || w <= 0 || h % 2 || w % 2)
    throw std::invalid_argument("H3 requires a positive frame count and even positive latent dimensions");
  const std::size_t patches = std::size_t(h / 2) * (w / 2);
  if (patches > std::size_t(std::numeric_limits<int>::max()) / t)
    throw std::overflow_error("H3 patch count exceeds int");
  return patches * t * model::video_in;
}

}  // namespace

Projection::Projection(const char* path) {
  if (!path || !*path) throw std::invalid_argument("empty H3 code object path");
  hipModule_t module{};
  check(hipModuleLoad(&module, path), "hipModuleLoad H3 (check device architecture and code object path)");
  std::unique_ptr<std::remove_pointer_t<hipModule_t>, decltype(&hipModuleUnload)> guard(module, hipModuleUnload);
  check(hipModuleGetFunction(&patchify_, module, "tela_h3_patchify"), "hipModuleGetFunction patchify");
  check(hipModuleGetFunction(&project_, module, "tela_h3_project"), "hipModuleGetFunction project");
  check(hipModuleGetFunction(&denoise_, module, "tela_h3_denoise"), "hipModuleGetFunction denoise");
  module_ = guard.release();
}

Projection::~Projection() noexcept { (void)hipModuleUnload(module_); }

void Projection::patchify(const float* latent, int t, int h, int w, float* rows, hipStream_t stream) const {
  if (!latent || !rows) throw std::invalid_argument("patchify needs distinct buffers");
  int columns = model::video_in;
  auto count = patch_elements(t, h, w);
  if (overlaps(latent, count * sizeof(float), rows, count * sizeof(float)))
    throw std::invalid_argument("patchify buffers overlap");
  constexpr unsigned threads = 256;
  void* args[] = {&latent, &t, &h, &w, &rows, &columns, &count};
  check(hipModuleLaunchKernel(patchify_, blocks_for(count, threads), 1, 1,
                              threads, 1, 1, 0, stream, args, nullptr), "hipModuleLaunchKernel patchify");
}

void Projection::denoise(const float* rows, int t, int h, int w, const float* x, float sigma, float* out,
                         hipStream_t stream, const float* mask) const {
  if (!rows || !x || !out) throw std::invalid_argument("denoise needs distinct rows and output");
  int columns = model::video_in;
  auto count = patch_elements(t, h, w);
  const auto bytes = count * sizeof(float);
  if (overlaps(rows, bytes, out, bytes) || (out != x && overlaps(x, bytes, out, bytes)) ||
      (mask && out != mask && overlaps(mask, bytes, out, bytes)))
    throw std::invalid_argument("denoise output overlaps source data");
  constexpr unsigned threads = 256;
  void* args[] = {&rows, &t, &h, &w, &x, &sigma, &mask, &out, &columns, &count};
  check(hipModuleLaunchKernel(denoise_, blocks_for(count, threads), 1, 1, threads, 1, 1, 0, stream, args, nullptr),
        "hipModuleLaunchKernel denoise");
}

void Projection::project(const float* rows, int n, int k, const std::uint16_t* weights, const float* bias,
                         std::uint16_t* output, hipStream_t stream) const {
  constexpr int tile = 16;
  static_assert(model::hidden % (tile * 4) == 0 && model::video_in % tile == 0);
  if (!rows || !weights || !bias || !output || n <= 0 || k != model::video_in)
    throw std::invalid_argument("project requires buffers and H3 video patch width");
  if (n > 65535 * tile) throw std::overflow_error("project row count exceeds HIP grid height");
  int width = model::hidden;
  const auto bytes = std::size_t(n) * width * sizeof(*output);
  if (overlaps(output, bytes, rows, std::size_t(n) * k * sizeof(*rows)) ||
      overlaps(output, bytes, weights, std::size_t(width) * k * sizeof(*weights)) ||
      overlaps(output, bytes, bias, std::size_t(width) * sizeof(*bias)))
    throw std::invalid_argument("project output overlaps input");
  void* args[] = {&rows, &n, &k, &weights, &bias, &output, &width};
  check(hipModuleLaunchKernel(project_, div_up(width, tile * 4), div_up(n, tile), 1, tile, tile, 1, 0,
                              stream, args, nullptr), "hipModuleLaunchKernel project");
}

}  // namespace tela::embed::rocm
