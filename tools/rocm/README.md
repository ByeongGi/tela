# Windows ROCm device probe

List the GPUs visible to HIP and check a 4 KiB transfer on a selected device.
This standalone tool builds independently of Tela's CUDA engine. The native HIP build also runs H3 layer checks. Full model inference still requires CUDA.

Use PowerShell with a C++20 compiler, Ninja, CMake 3.28 or newer, and the
ROCm SDK. Set `ROCM_PATH` to the directory containing `include/hip/hip_runtime_api.h`,
`lib/amdhip64.lib`, and `bin/amdhip64_7.dll` for ROCm 7.14.0. For a ComfyUI
environment with that SDK installed, run from the Tela repository root:

```powershell
$env:ROCM_PATH = Join-Path $env:VIRTUAL_ENV 'Lib\site-packages\_rocm_sdk_core'
$env:PATH = "$env:ROCM_PATH\bin;$env:PATH"
cmake -S tools/rocm -B build/rocm -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/rocm
.\build\rocm\tela-rocm-probe.exe
```

Choose the index printed beside the intended GPU. The example uses device 0.
The transfer check compares all 4,096 bytes after copying them to the GPU
and back. A HIP error or a data mismatch returns a nonzero exit code.

```powershell
.\build\rocm\tela-rocm-probe.exe 0
cmake -S tools/rocm -B build/rocm -DROCM_TEST_DEVICE=0
ctest --test-dir build/rocm --output-on-failure
```

With `ROCM_TEST_DEVICE` empty, CTest checks argument parsing only.

## H3 Image input and denoising kernels

Run from the repository root in a C++20 developer shell with the SDK environment
above. Set `ROCM_ARCH` to the architecture before the first colon in the probe
output. Use the device index from the same run. The example targets a Radeon AI
PRO R9700 with ROCm 7.14.0 and the ComfyUI H3 Image checkpoint.

```powershell
$checkpoint = Read-Host 'Path to your H3 Image safetensors checkpoint'
cmake -S native -B build/hip-native -G Ninja -DTELA_ROCM=ON -DCMAKE_BUILD_TYPE=Release `
  -DROCM_ARCH=gfx1201 -DROCM_TEST_DEVICE=0 "-DROCM_H3_CHECKPOINT=$checkpoint"
cmake --build build/hip-native
ctest --test-dir build/hip-native --output-on-failure
```

The device compiler needs AMD Clang and the ROCm device libraries. A single
build targets one GPU architecture. Use a fresh build directory when changing
SDKs or switching between HIP and CUDA.

The H3 test checks patch ordering, BF16 rounding, projection with bias, and
the masked and unmasked denoising update. It uses a CPU reference for each
element. The optional checkpoint test maps only the FP32 `video_patch_proj`
weight and bias through Tela's safetensors reader. Other layers, including
quantized transformer blocks, are outside this test.
