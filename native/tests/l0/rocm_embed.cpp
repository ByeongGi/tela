#include "core/bf16.h"
#include "core/safetensors_host.h"
#include "models/h3/config.h"
#include "models/h3/kernels/rocm_embed.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using namespace tela::model;
using tela::bf16::from_f32;
using tela::bf16::to_f32;
using tela::embed::rocm::Projection;

void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template <class T>
auto upload(const std::vector<T>& values) {
  void* data = nullptr;
  const auto bytes = values.size() * sizeof(T);
  check(hipMalloc(&data, bytes));
  std::unique_ptr<T, decltype(&hipFree)> buffer(static_cast<T*>(data), hipFree);
  check(hipMemcpy(data, values.data(), bytes, hipMemcpyHostToDevice));
  return buffer;
}

float sample(std::size_t index) {
  return float(int(index * 179 % 509) - 254) / 512.f;
}

void read_tensor(const tela::Safetensors& file, const char* key, std::initializer_list<std::int64_t> shape,
                 std::vector<float>& values) {
  const auto& view = tela::expect_tensor(file, key, tela::Dtype::f32, shape);
  if (view.bytes != values.size() * sizeof(float)) throw std::runtime_error("wrong projection tensor length");
  std::memcpy(values.data(), view.data, view.bytes);
  for (float value : values)
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite H3 parameter");
}

void verify(const Projection& projection, const char* fixture) {
  constexpr int frames = 3, height = 6, width = 10;
  constexpr int count = frames * (height / patch) * (width / patch);
  std::vector<float> latent(latent_channels * frames * height * width);
  for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = sample(i);
  latent[0] = 1.00390625f;
  latent[1] = -1.01171875f;
  std::vector<float> weights(hidden * video_in), bias(hidden);
  if (fixture) {
    const tela::Safetensors input(fixture, "video_patch_proj.");
    read_tensor(input, "video_patch_proj.weight", {hidden, video_in}, weights);
    read_tensor(input, "video_patch_proj.bias", {hidden}, bias);
  } else {
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = sample(i + 7);
    for (int i = 0; i < hidden; ++i) bias[i] = sample(i) / 3.f;
  }
  std::vector<std::uint16_t> packed(weights.size());
  for (std::size_t i = 0; i < packed.size(); ++i) packed[i] = from_f32(weights[i]);

  std::vector<float> rows(count * video_in);
  std::vector<std::uint16_t> output(count * hidden);
  auto x = upload(latent), a = upload(rows), b = upload(bias);
  auto w = upload(packed), y = upload(output);
  try {
    projection.patchify(x.get(), std::numeric_limits<int>::max(), height, width, a.get(), nullptr);
    throw std::runtime_error("overflowing row count accepted");
  } catch (const std::overflow_error&) {
  }
  auto reject = [](auto invoke, const char* message) {
    try {
      invoke();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error(message);
  };
  reject([&] { projection.patchify(x.get(), frames, height - 1, width, a.get(), nullptr); }, "odd height accepted");
  for (const int k : {video_in - 1, video_in + 16})
    reject([&] { projection.project(a.get(), count, k, w.get(), b.get(), y.get(), nullptr); },
           "wrong projection width accepted");
  reject([&] { projection.project(a.get(), count, video_in, w.get(), b.get(), w.get(), nullptr); },
         "overlapping output accepted");
  projection.patchify(x.get(), frames, height, width, a.get(), nullptr);
  projection.project(a.get(), count, video_in, w.get(), b.get(), y.get(), nullptr);
  check(hipMemcpy(rows.data(), a.get(), rows.size() * sizeof(float), hipMemcpyDeviceToHost));
  check(hipMemcpy(output.data(), y.get(), output.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost));

  std::vector<float> velocity(rows.size()), mask(rows.size()), updated(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    velocity[i] = sample(i + 17) / 3.f;
    mask[i] = float(int(i % 7) - 1) / 4.f;
  }
  auto v = upload(velocity), m = upload(mask), out = upload(updated);
  constexpr float sigma = 0.731f;
  for (auto* alias : {x.get() + 1, m.get() + 1})
    reject([&] { projection.denoise(v.get(), frames, height, width, x.get(), sigma, alias, nullptr, m.get()); },
           "partial denoise alias accepted");
  for (int mode = 0; mode < 3; ++mode) {
    const bool masked = mode != 0;
    auto* destination = mode == 1 ? x.get() : mode == 2 ? m.get() : out.get();
    check(hipMemcpy(x.get(), latent.data(), latent.size() * sizeof(float), hipMemcpyHostToDevice));
    projection.denoise(v.get(), frames, height, width, x.get(), sigma, destination, nullptr, masked ? m.get() : nullptr);
    check(hipMemcpy(updated.data(), destination, updated.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (std::size_t i = 0; i < updated.size(); ++i) {
      const auto px = i % width, py = i / width % height;
      const auto frame = i / (height * width) % frames, channel = i / (frames * height * width);
      const auto row = (frame * (height / patch) + py / patch) * (width / patch) + px / patch;
      const auto column = channel * patch * patch + py % patch * patch + px % patch;
      float speed = to_f32(from_f32(velocity[row * video_in + column]));
      if (masked) speed *= std::clamp(mask[i], 0.f, 1.f);
      const float delta = std::fma(sigma, speed, 0.f);
      if (updated[i] != latent[i] + delta)
        throw std::runtime_error("denoise mismatch in mode " + std::to_string(mode) + " at " + std::to_string(i));
    }
  }

  std::size_t pos = 0;
  for (int t = 0; t < frames; ++t)
    for (int h = 0; h < height; h += patch)
      for (int col = 0; col < width; col += patch)
        for (int c = 0; c < latent_channels; ++c)
          for (int dy = 0; dy < patch; ++dy)
            for (int dx = 0; dx < patch; ++dx) {
              const auto value = latent[((c * frames + t) * height + h + dy) * width + col + dx];
              if (std::bit_cast<std::uint32_t>(rows[pos++]) != std::bit_cast<std::uint32_t>(to_f32(from_f32(value))))
                throw std::runtime_error("patch order or rounding mismatch");
            }
  for (int row = 0; row < count; ++row)
    for (int col = 0; col < hidden; ++col) {
      float sum = 0;
      for (int k = 0; k < video_in; ++k)
        sum = std::fma(rows[row * video_in + k], to_f32(packed[col * video_in + k]), sum);
      const auto expected = from_f32(sum + to_f32(from_f32(bias[col])));
      if (output[row * hidden + col] != expected)
        throw std::runtime_error("BF16 mismatch at row " + std::to_string(row) + ", column " + std::to_string(col));
    }
  std::printf("PASS %zu patch values, %zu BF16 outputs (%s)\n", rows.size(), output.size(), fixture ? "H3" : "synthetic");
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3 && argc != 4) throw std::runtime_error("expected device index, HIP module and optional weights");
  int device = -1;
  const std::string_view arg(argv[1]);
  const auto end = arg.data() + arg.size();
  const auto parsed = std::from_chars(arg.data(), end, device);
  if (parsed.ec != std::errc{} || parsed.ptr != end || device < 0) throw std::runtime_error("invalid device");
  check(hipSetDevice(device));
  const Projection projection(argv[2]);
  verify(projection, argc == 4 ? argv[3] : nullptr);
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
