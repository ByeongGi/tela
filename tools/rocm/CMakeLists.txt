cmake_minimum_required(VERSION 3.28)
project(tela_rocm_probe LANGUAGES CXX)

find_path(HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS ENV ROCM_PATH ENV HIP_PATH PATH_SUFFIXES include REQUIRED)
find_library(HIP_RUNTIME NAMES amdhip64 HINTS ENV ROCM_PATH ENV HIP_PATH PATH_SUFFIXES lib REQUIRED)

add_executable(tela-rocm-probe probe.cpp)
target_compile_features(tela-rocm-probe PRIVATE cxx_std_20)
target_compile_definitions(tela-rocm-probe PRIVATE __HIP_PLATFORM_AMD__=1)
target_include_directories(tela-rocm-probe SYSTEM PRIVATE "${HIP_INCLUDE_DIR}")
target_link_libraries(tela-rocm-probe PRIVATE "${HIP_RUNTIME}")

include(CTest)
if(BUILD_TESTING)
  add_test(NAME rocm_indices COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:tela-rocm-probe>"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/indices.cmake")
  set(ROCM_TEST_DEVICE "" CACHE STRING "HIP device index for the transfer test")
  if(NOT ROCM_TEST_DEVICE STREQUAL "")
    if(NOT ROCM_TEST_DEVICE MATCHES "^(0|[1-9][0-9]*)$")
      message(FATAL_ERROR "ROCM_TEST_DEVICE must be a decimal device index")
    endif()
    add_test(NAME rocm_transfer COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:tela-rocm-probe>"
             "-DDEVICE=${ROCM_TEST_DEVICE}" -P "${CMAKE_CURRENT_SOURCE_DIR}/transfer.cmake")
  endif()
endif()
