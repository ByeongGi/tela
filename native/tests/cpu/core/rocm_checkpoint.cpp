#include "core/safetensors_host.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <future>
#include <stdexcept>

namespace {

namespace fs = std::filesystem;
using namespace tela;

void verify(const fs::path& path, std::span<const std::byte> bytes) {
  const Safetensors file(path, "video_patch_proj.");
  const auto& tensor = expect_tensor(file, "video_patch_proj.weight", Dtype::f32, {2, 3});
  if (file.names().size() != 1 || tensor.bytes != bytes.size() || std::memcmp(tensor.data, bytes.data(), bytes.size()))
    throw std::runtime_error("filtered checkpoint content mismatch");
  try {
    expect_tensor(file, "video_patch_proj.weight", Dtype::f32, {3, 2});
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("transposed projection shape accepted");
}

}  // namespace

int main() try {
  const auto path = fs::current_path() / ("rocm-checkpoint-" + std::to_string(os::process_id()) + ".safetensors");
  const std::array<float, 6> values{1.f, -2.f, 0.f, 0.5f, 1.25f, 8.f};
  const auto bytes = std::as_bytes(std::span(values));
  const TensorView weight{Dtype::f32, {2, 3}, bytes.data(), bytes.size()};
  const std::pair<std::string, TensorView> tensors[] = {{"video_patch_proj.weight", weight}, {"unrelated", weight}};
  write_safetensors(path, tensors);
  try {
    auto reader = std::async(std::launch::async, verify, path, bytes);
    verify(path, bytes);
    reader.get();
  } catch (...) {
    std::error_code ignored;
    fs::remove(path, ignored);
    throw;
  }
  fs::remove(path);
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
