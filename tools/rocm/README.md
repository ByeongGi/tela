# Windows ROCm device probe

List the GPUs visible to HIP and check a 4 KiB transfer on a selected device.
This standalone tool builds independently of Tela's CUDA engine. It checks device
discovery and memory copies only. Model inference still requires CUDA.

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
