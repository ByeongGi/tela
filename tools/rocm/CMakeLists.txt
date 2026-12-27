cmake_minimum_required(VERSION 3.28)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(tela_rocm_probe LANGUAGES CXX)
  include(CTest)
endif()

find_path(HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS ENV ROCM_PATH ENV HIP_PATH PATH_SUFFIXES include REQUIRED)
find_library(HIP_RUNTIME NAMES amdhip64 HINTS ENV ROCM_PATH ENV HIP_PATH PATH_SUFFIXES lib REQUIRED)

add_library(tela_hip INTERFACE)
target_compile_features(tela_hip INTERFACE cxx_std_20)
target_compile_definitions(tela_hip INTERFACE __HIP_PLATFORM_AMD__=1)
target_include_directories(tela_hip SYSTEM INTERFACE "${HIP_INCLUDE_DIR}")
target_link_libraries(tela_hip INTERFACE "${HIP_RUNTIME}")

add_executable(tela-rocm-probe probe.cpp)
target_link_libraries(tela-rocm-probe PRIVATE tela_hip)

set(ROCM_TEST_DEVICE "" CACHE STRING "HIP device index for hardware tests")
if(BUILD_TESTING)
  add_test(NAME rocm_indices COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:tela-rocm-probe>"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/indices.cmake")
  set_tests_properties(rocm_indices PROPERTIES LABELS cpu)
  if(NOT ROCM_TEST_DEVICE STREQUAL "")
    if(NOT ROCM_TEST_DEVICE MATCHES "^(0|[1-9][0-9]*)$")
      message(FATAL_ERROR "ROCM_TEST_DEVICE must be a decimal device index")
    endif()
    add_test(NAME rocm_transfer COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:tela-rocm-probe>"
             "-DDEVICE=${ROCM_TEST_DEVICE}" -P "${CMAKE_CURRENT_SOURCE_DIR}/transfer.cmake")
  endif()
endif()
