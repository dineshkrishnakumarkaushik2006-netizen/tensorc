# TensorC Performance

This document records the performance measurements of TensorC's matrix multiplication implementation and compares it with OpenBLAS.

The purpose of the benchmark is to measure the effect of TensorC's CPU optimizations and establish a real-world performance baseline.

---

## Benchmark Method

The benchmark evaluates square matrix multiplication at several sizes:

* 128 × 128
* 256 × 256
* 512 × 512
* 1024 × 1024

Performance is reported using:

* execution time in milliseconds
* GFLOPS
* numerical correctness

GFLOPS represents the approximate number of billions of floating-point operations performed per second.

---

## TensorC Optimization Progress

The original matrix multiplication implementation was a straightforward CPU implementation.

The implementation was progressively improved using:

* cache blocking
* improved loop and memory access patterns
* memory alignment
* AVX2 SIMD
* matrix transposition

The measured performance changed substantially as these techniques were introduced.

### Original Implementation

For a 1024 × 1024 matrix:

Execution time: 34666.394 ms
Performance:     0.062 GFLOPS

### Final Optimized Implementation

For the same matrix size:

Execution time: 2957.080 ms
Performance:       0.726 GFLOPS

This represents approximately an:
11.7×


improvement over the original implementation.

---

## Correctness

The optimized implementation was tested at multiple matrix sizes.

The final benchmark produced correct numerical results for:

128 × 128
256 × 256
512 × 512
1024 × 1024

Correctness checks passed for the tested workloads.

Performance improvements are therefore accompanied by verification that the numerical result remains correct.

---

## TensorC vs OpenBLAS

TensorC was benchmarked against OpenBLAS using the same benchmark program and input sizes. Each result was verified for numerical correctness.

The final controlled benchmark produced the following result for a 1024 × 1024 matrix:

| Implementation | Time | Performance |
| -------------- | ---: | ----------: |
| TensorC | ~447 ms | ~4.8 GFLOPS |
| OpenBLAS | ~33.6 ms | ~64.0 GFLOPS |

TensorC therefore achieved approximately **7.5% of the measured OpenBLAS throughput**.

Two independent runs were performed to check measurement stability:

| Run | TensorC | OpenBLAS | Verification |
| --- | ---: | ---: | --- |
| 1 | 4.859 GFLOPS | 63.165 GFLOPS | PASS |
| 2 | 4.737 GFLOPS | 64.839 GFLOPS | PASS |

The results were sufficiently close between runs to provide a useful controlled measurement. The remaining performance gap is expected because OpenBLAS is a mature numerical library containing highly optimized CPU-specific matrix multiplication kernels, whereas TensorC currently uses a custom AVX2 implementation.

This benchmark establishes a reproducible baseline for future TensorC kernel and compiler optimization work.
---

## Interpreting the OpenBLAS Comparison

OpenBLAS is substantially faster than the current TensorC matrix multiplication implementation.

For the 1024 × 1024 benchmark:

TensorC:   0.641 GFLOPS
OpenBLAS: 69.679 GFLOPS

OpenBLAS therefore provides approximately 109 times the throughput of TensorC in this standalone GEMM benchmark.

This result is expected because OpenBLAS is a mature numerical library containing highly optimized CPU kernels and extensive hardware-specific optimization.

The comparison should therefore not be interpreted as TensorC being a general replacement for OpenBLAS.

Instead, it provides a quantitative reference point for evaluating TensorC's compiler-generated execution.

---

## Profiling Results

Linux `perf` was used to investigate the CPU behavior of TensorC's matrix multiplication kernel.

The profiling benchmark focused directly on:
AVX2Backend::matmul()


The profile showed approximately:
89.33%

of sampled CPU activity inside the matrix multiplication function.

The profile also showed execution of AVX2 operations including:

_mm256_add_pd
_mm256_mul_pd
_mm256_storeu_pd

There were zero lost samples during the profiling run.

These results confirm that:

1. Matrix multiplication is the dominant computational hotspot.
2. TensorC is actually executing AVX2 vectorized operations.
3. The main performance limitation is the efficiency of the current matrix multiplication kernel rather than the absence of SIMD.

---

## Why Performance Matters

The purpose of optimization in TensorC is not simply to produce a smaller or more complicated implementation.

The goal is to translate high-level tensor operations into efficient execution on real hardware.

The performance measurements provide a way to evaluate whether compiler and backend changes actually improve execution.

For this reason, TensorC records both:

* correctness
* performance

An optimization is considered useful only when it preserves the correct result while improving or otherwise meaningfully affecting execution behavior.

---

## Summary

TensorC's matrix multiplication improved from:

0.062 GFLOPS

to:

0.726 GFLOPS

for a 1024 × 1024 workload, representing approximately an 11.7× improvement.

The OpenBLAS comparison establishes a much higher performance reference, while profiling identifies the TensorC matrix multiplication kernel as the primary area responsible for the remaining performance gap.

These measurements provide an evidence-based performance history for the TensorC compiler and its CPU backend.

-----------------------------------------------------------------------------------------