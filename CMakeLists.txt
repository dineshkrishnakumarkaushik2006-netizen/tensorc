cmake_minimum_required(VERSION 3.16)

project(TensorC
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(tensorc
    src/main.cpp
    src/lexer.cpp
    src/parser.cpp
    src/ast.cpp
    src/tensor.cpp
    src/shape.cpp
    src/semantic.cpp
    src/interpreter.cpp
    src/type.cpp
    src/ir.cpp
    src/ir_generator.cpp
    src/constant_folding.cpp
    src/pass_manager.cpp
    src/avx2_backend.cpp
    src/operator_fusion.cpp
    )

target_include_directories(tensorc
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)
add_executable(matmul_benchmark
    benchmarks/matmul_benchmark.cpp
)
add_executable(matmul_blocked_benchmark
    benchmarks/matmul_blocked_benchmark.cpp
)
add_executable(matmul_loop_optimized_benchmark
    benchmarks/matmul_loop_optimized_benchmark.cpp
)
add_executable(matmul_unrolled_benchmark
    benchmarks/matmul_unrolled_benchmark.cpp
)
add_executable(matmul_aligned_benchmark
    benchmarks/matmul_aligned_benchmark.cpp
)
add_executable(matmul_avx2_benchmark
    benchmarks/matmul_avx2_benchmark.cpp
)

target_compile_options(matmul_avx2_benchmark
    PRIVATE
    -mavx2
)
add_executable(matmul_avx2_transposed_benchmark
    benchmarks/matmul_avx2_transposed_benchmark.cpp
)

target_compile_options(matmul_avx2_transposed_benchmark
    PRIVATE
    -mavx2
)
target_compile_options(tensorc
    PRIVATE
    -mavx2
)
add_executable(avx2_backend_test
    benchmarks/avx2_backend_test.cpp
    src/avx2_backend.cpp
    src/tensor.cpp
    src/ir.cpp
)

target_include_directories(avx2_backend_test
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_options(avx2_backend_test
    PRIVATE
    -mavx2
)
enable_testing()

add_executable(tensorc_tests
    tests/tensorc_tests.cpp
    src/lexer.cpp
    src/parser.cpp
    src/ast.cpp
    src/tensor.cpp
    src/shape.cpp
    src/semantic.cpp
    src/type.cpp
    src/ir.cpp
    src/ir_generator.cpp
    src/constant_folding.cpp
    src/operator_fusion.cpp
    src/pass_manager.cpp
    src/avx2_backend.cpp
)

target_include_directories(tensorc_tests
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_options(tensorc_tests
    PRIVATE
    -mavx2
)

add_test(
    NAME TensorCAutomatedTests
    COMMAND tensorc_tests
)
find_path(OPENBLAS_INCLUDE_DIR
    cblas.h
    PATHS /usr/include /usr/local/include
)

find_library(OPENBLAS_LIBRARY
    NAMES openblas
    PATHS /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib
)

if(NOT OPENBLAS_INCLUDE_DIR)
    message(FATAL_ERROR "OpenBLAS cblas.h not found")
endif()

if(NOT OPENBLAS_LIBRARY)
    message(FATAL_ERROR "OpenBLAS library not found")
endif()

add_executable(blas_comparison
    benchmarks/blas_comparison.cpp
    src/tensor.cpp
    src/avx2_backend.cpp
    src/ir.cpp
)

target_include_directories(blas_comparison
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${OPENBLAS_INCLUDE_DIR}
)

target_link_libraries(blas_comparison
    PRIVATE
    ${OPENBLAS_LIBRARY}
)

target_compile_options(blas_comparison
    PRIVATE
    -mavx2
)
add_executable(profile_tensorc
    benchmarks/profile_tensorc.cpp
    src/tensor.cpp
    src/avx2_backend.cpp
    src/ir.cpp
)

target_include_directories(profile_tensorc
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_options(profile_tensorc
    PRIVATE
    -mavx2
)