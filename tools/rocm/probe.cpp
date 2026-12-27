#include <hip/hip_runtime_api.h>

#include <array>
#include <charconv>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

void check(hipError_t status, const char* operation, int device = -1) {
  if (status == hipSuccess) return;
  std::string message = operation;
  if (device >= 0) message += " on device " + std::to_string(device);
  throw std::runtime_error(message + ": " + hipGetErrorString(status));
}

std::size_t roundtrip(int device) {
  check(hipSetDevice(device), "hipSetDevice", device);
  int current = -1;
  check(hipGetDevice(&current), "hipGetDevice", device);
  if (current != device) throw std::runtime_error("HIP selected the wrong device");

  std::array<unsigned char, 4096> source{}, result{};
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<unsigned char>(i ^ (i >> 8));

  void* data = nullptr;
  check(hipMalloc(&data, source.size()), "hipMalloc", device);
  std::unique_ptr<void, decltype(&hipFree)> allocation(data, hipFree);
  check(hipMemcpy(data, source.data(), source.size(), hipMemcpyHostToDevice), "hipMemcpy H2D", device);
  check(hipMemcpy(result.data(), data, result.size(), hipMemcpyDeviceToHost), "hipMemcpy D2H", device);
  check(hipFree(allocation.release()), "hipFree", device);
  if (source != result) throw std::runtime_error("device " + std::to_string(device) + ": roundtrip mismatch");
  return source.size();
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc > 2) throw std::runtime_error("usage: tela-rocm-probe [device]");
  int selected = -1;
  if (argc == 2) {
    const std::string_view arg(argv[1]);
    const auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, selected);
    if (parsed.ec != std::errc{} || parsed.ptr != end || selected < 0 || arg.front() == '-')
      throw std::runtime_error("invalid device index");
  }

  int count = 0;
  const auto status = hipGetDeviceCount(&count);
  if (status == hipErrorNoDevice || (status == hipSuccess && count == 0))
    throw std::runtime_error("no HIP devices");
  check(status, "hipGetDeviceCount");
  if (selected >= count) throw std::runtime_error("device index out of range");

  std::string name;
  for (int device = 0; device < count; ++device) {
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, device), "hipGetDeviceProperties", device);
    std::printf("[%d] %s | %s | %zu MiB | %s\n", device, props.name, props.gcnArchName,
                props.totalGlobalMem >> 20, props.integrated ? "integrated" : "discrete");
    if (device == selected) name = props.name;
  }
  if (selected >= 0) {
    const auto bytes = roundtrip(selected);
    std::printf("PASS [%d] %s: %zu bytes\n", selected, name.c_str(), bytes);
  }
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
