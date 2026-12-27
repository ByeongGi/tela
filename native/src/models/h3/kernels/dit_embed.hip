#include <hip/hip_runtime.h>

using Index = decltype(sizeof(0));

// Device-only clang omits HIP's host-header definition of __syncthreads.
static __device__ __attribute__((convergent)) void sync_tile() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

static __device__ Index latent_offset(Index i, int columns, int t, int h, int w) {
  const auto row = i / columns;
  const int column = int(i % columns);
  const auto x = row % (w / 2), y = row / (w / 2) % (h / 2), frame = row / (w / 2) / (h / 2);
  return ((frame + column / 4 * Index(t)) * h + 2 * y + column / 2 % 2) * w + 2 * x + column % 2;
}

extern "C" __global__ void tela_h3_patchify(const float* __restrict__ latent, int t, int h, int w,
                                            float* __restrict__ rows, int columns, Index count) {
  const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto offset = latent_offset(i, columns, t, h, w);
  rows[i] = float(__bf16(latent[offset]));
}

extern "C" __global__ void tela_h3_project(const float* __restrict__ rows, int n, int k,
                                           const __bf16* __restrict__ weights, const float* __restrict__ bias,
                                           __bf16* __restrict__ output, int width) {
  constexpr int tile = 16, outputs = 4;
  __shared__ float inputs[tile][tile];
  __shared__ float filters[tile * outputs][tile + 1];
  const int x = threadIdx.x, y = threadIdx.y;
  const int row = blockIdx.y * tile + y, first = blockIdx.x * tile * outputs + x;
  float acc[outputs]{};
  for (int base = 0; base < k; base += tile) {
    inputs[y][x] = row < n ? rows[Index(row) * k + base + x] : 0.f;
    for (int j = 0; j < outputs; ++j) {
      const int col = blockIdx.x * tile * outputs + y + j * tile;
      filters[y + j * tile][x] = float(weights[Index(col) * k + base + x]);
    }
    sync_tile();
    for (int d = 0; d < tile; ++d)
      for (int j = 0; j < outputs; ++j)
        acc[j] = __builtin_fmaf(inputs[y][d], filters[x + j * tile][d], acc[j]);
    sync_tile();
  }
  if (row >= n) return;
  for (int j = 0; j < outputs; ++j) {
    const int col = first + j * tile;
    output[Index(row) * width + col] = __bf16(acc[j] + float(__bf16(bias[col])));
  }
}

extern "C" __global__ void tela_h3_denoise(const float* __restrict__ rows, int t, int h, int w,
                                          const float* x, float sigma, const float* mask, float* out,
                                          int columns, Index count) {
  const Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto offset = latent_offset(i, columns, t, h, w);
  float velocity = float(__bf16(rows[i]));
  if (mask && mask[offset] < 1.f) velocity *= __builtin_fmaxf(mask[offset], 0.f);
  out[offset] = x[offset] + sigma * velocity;
}
