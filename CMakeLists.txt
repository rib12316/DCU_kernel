cmake_minimum_required(VERSION 3.21)
project(operator_challenge LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Toolchain auto-detection: DTK root, hipcc, gfx936, Python3 + PyTorch
# ---------------------------------------------------------------------------
if(NOT DEFINED DTK_ROOT)
  if(DEFINED ENV{ROCM_PATH})
    set(DTK_ROOT "$ENV{ROCM_PATH}")
  elseif(DEFINED ENV{HIP_PATH})
    set(DTK_ROOT "$ENV{HIP_PATH}")
  elseif(EXISTS "/opt/dtk")
    set(DTK_ROOT "/opt/dtk")
  else()
    set(DTK_ROOT "/opt/rocm")
  endif()
endif()
message(STATUS "DTK_ROOT = ${DTK_ROOT}")

# hipcc (the perl wrapper) is located for reference, but CMake >= 3.21 refuses
# to use the wrapper as CMAKE_HIP_COMPILER, so targets are compiled by the same
# clang it wraps: <DTK>/llvm/bin/clang++ with --offload-arch=gfx936.
if(NOT DEFINED HIPCC_PATH)
  find_program(HIPCC_PATH NAMES hipcc HINTS "${DTK_ROOT}/bin" PATHS ENV PATH REQUIRED)
endif()
if(NOT DEFINED HIP_CLANG_PATH)
  find_program(HIP_CLANG_PATH NAMES clang++ HINTS "${DTK_ROOT}/llvm/bin" "${DTK_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
endif()
message(STATUS "hipcc    = ${HIPCC_PATH}")
message(STATUS "clang++  = ${HIP_CLANG_PATH}  (used as CMAKE_HIP_COMPILER)")
set(ENV{ROCM_PATH} "${DTK_ROOT}")

# Build directory must stay inside the project tree, never under "/".
get_filename_component(OC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
if(CMAKE_BINARY_DIR MATCHES "^${OC_ROOT}/")
  message(STATUS "build dir = ${CMAKE_BINARY_DIR}")
else()
  message(FATAL_ERROR "Build dir must be inside ${OC_ROOT} (got ${CMAKE_BINARY_DIR})")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_HIP_ARCHITECTURES "gfx936" CACHE STRING "GPU arch")
set(CMAKE_HIP_PLATFORM "amd")
set(CMAKE_MODULE_PATH "${DTK_ROOT}/lib/cmake/hip" "${DTK_ROOT}/share/rocmcmakefindcomponents" ${CMAKE_MODULE_PATH})
# DTK's hip-config defaults to building gfx906/926/928/936/938; pin gfx936 only.
set(AMDGPU_TARGETS "gfx936" CACHE STRING "DCU targets to compile for" FORCE)
set(GPU_TARGETS "gfx936" CACHE STRING "GPU targets to compile for" FORCE)
find_package(hip REQUIRED PATHS "${DTK_ROOT}")
enable_language(HIP)

# ---------------------------------------------------------------------------
# Python3 + PyTorch include/lib dirs
# ---------------------------------------------------------------------------
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c
    "import torch,os;d=os.path.dirname(torch.__file__);print(torch.__version__);print(d+'/include');print(d+'/include/torch/csrc/api/include');print(d+'/lib');print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
  OUTPUT_VARIABLE _TORCH_INFO OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _TORCH_RC ERROR_QUIET)
if(_TORCH_RC EQUAL 0)
  string(REPLACE "\n" ";" _TORCH_INFO "${_TORCH_INFO}")
  list(GET _TORCH_INFO 0 TORCH_VERSION)
  list(GET _TORCH_INFO 1 TORCH_INC0)
  list(GET _TORCH_INFO 2 TORCH_INC1)
  list(GET _TORCH_INFO 3 TORCH_LIB_DIR)
  list(GET _TORCH_INFO 4 TORCH_CXX11_ABI)
  set(TORCH_FOUND TRUE)
  set(TORCH_INCLUDE_DIRS "${TORCH_INC0}" "${TORCH_INC1}")
  message(STATUS "Python3  = ${Python3_EXECUTABLE}")
  message(STATUS "PyTorch  = ${TORCH_VERSION} at ${TORCH_LIB_DIR}")
else()
  set(TORCH_FOUND FALSE)
  message(WARNING "PyTorch not importable; torch extension targets are skipped")
endif()

# ---------------------------------------------------------------------------
# Common flags: gfx936 only, optimized, no fast-math (exact FP semantics).
# ---------------------------------------------------------------------------
add_library(oc_build_flags INTERFACE)
target_compile_options(oc_build_flags INTERFACE
  $<$<COMPILE_LANGUAGE:HIP>:--offload-arch=gfx936;-O2;-std=c++17>)
target_compile_options(oc_build_flags INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-O2 -std=c++17>)
if(TORCH_FOUND)
  target_compile_definitions(oc_build_flags INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI}>)
endif()

# ---------------------------------------------------------------------------
# 1) Standalone device smoke test (no PyTorch dependency)
# ---------------------------------------------------------------------------
add_executable(test_mma_smoke test/test_mma_smoke.hip)  # gfx936 native MMA smoke test
set_source_files_properties(test/test_mma_smoke.hip PROPERTIES LANGUAGE HIP)
target_include_directories(test_mma_smoke PRIVATE "${OC_ROOT}/src")
target_link_libraries(test_mma_smoke PRIVATE oc_build_flags hip::host hip::device)

# ---------------------------------------------------------------------------
# 1b) Phase 2 roofline microbenchmarks (MFMA issue rate, HBM/L2 bandwidth)
#     and the standalone Group-GEMM unit test (no PyTorch dependency).
# ---------------------------------------------------------------------------
add_executable(bench_peak test/bench_peak.hip)
set_source_files_properties(test/bench_peak.hip PROPERTIES LANGUAGE HIP)
target_include_directories(bench_peak PRIVATE "${OC_ROOT}/src")
target_link_libraries(bench_peak PRIVATE oc_build_flags hip::host hip::device)

if(EXISTS "${OC_ROOT}/test/test_group_gemm.hip")
  add_executable(test_group_gemm test/test_group_gemm.hip)
  set_source_files_properties(test/test_group_gemm.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(test_group_gemm PRIVATE "${OC_ROOT}/src")
  target_link_libraries(test_group_gemm PRIVATE oc_build_flags hip::host hip::device)
endif()

# ---------------------------------------------------------------------------
# 2) PyTorch C++/HIP extension targets are built with split host/device TUs
#    (hipcc -O3 --offload-arch=gfx936 for *.hip, g++ -O3 for binding.cpp) by
#    src/{group_gemm,flash_grouped_moe,flash_kda}/build_ext.sh via ./build.sh.
#    All built .so outputs live in ${CMAKE_BINARY_DIR}:
#      build/group_gemm_ext.so
#      build/flash_grouped_moe_ext.so
#      build/flash_kda.so
# ---------------------------------------------------------------------------
message(STATUS "Standalone HIP test targets configured; run ./build.sh to build all extensions too.")
