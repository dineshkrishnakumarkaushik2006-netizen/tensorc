# TensorC Optimization

TensorC applies optimizations at multiple levels of the system, from the intermediate representation to the CPU execution backend.

The goal is to reduce unnecessary computation, improve memory access, and make better use of CPU hardware.

---

## 1. Intermediate Representation Optimization

TensorC uses an intermediate representation (IR) between the frontend and backend.

This allows optimizations to be performed on the computation before it reaches the CPU backend.

The optimization pipeline is managed by the TensorC pass manager.

Current IR-level optimizations include:

* constant folding
* operator fusion

---

## 2. Constant Folding

Constant folding evaluates operations whose values are already known during compilation.

For example, an expression involving constant values does not need to be recalculated during execution if its result can be determined earlier.

The purpose is to move unnecessary computation from runtime to compile time.

---

## 3. Operator Fusion

TensorC can recognize sequences of related tensor operations and combine them into a single operation.

For example:

C = A @ B
D = C + bias
E = relu(D)

would normally require three separate operations.

TensorC can recognize this pattern and replace it with:

fused_matmul_add_relu

The fused operation allows the backend to perform the computation as one combined operation.

This can reduce intermediate results and unnecessary data movement.

---

## 4. Matrix Multiplication Optimization

Matrix multiplication is the most computationally intensive operation in the current TensorC backend.

The original implementation used a straightforward matrix multiplication algorithm.

Performance was improved through several techniques.

### Cache Blocking

Matrices are divided into smaller blocks.

Instead of operating on the entire matrix at once, the implementation processes smaller regions that can make better use of the CPU cache.

This reduces the amount of data that repeatedly needs to be fetched from slower levels of memory.

---

## 5. Improved Memory Access

The order in which matrix elements are accessed has a major effect on CPU performance.

TensorC's optimized implementation changes the memory-access pattern so that data needed by the computation is accessed more sequentially.

This improves memory locality and reduces inefficient memory accesses.

---

## 6. Matrix Transposition

TensorC transposes matrix `B` before performing the optimized matrix multiplication.

Matrices are stored in row-major order.

Accessing a column directly from a row-major matrix produces strided memory accesses.

After transposition, the values that were originally in columns become rows.

This allows the multiplication kernel to access the required values more sequentially.

The result is better memory locality and more efficient SIMD loading.

---

## 7. AVX2 SIMD

TensorC uses AVX2 SIMD instructions in the CPU backend.

AVX2 provides 256-bit vector registers.

For double-precision floating-point values, one 256-bit register can contain four `double` values.

Instead of performing one multiplication or addition at a time, the CPU can therefore process multiple values in parallel.

The implementation uses instructions including:

_mm256_loadu_pd
_mm256_mul_pd
_mm256_add_pd
_mm256_storeu_pd

These instructions are used to load, multiply, add, and store vectorized data.

---

## 8. Performance Improvement

The original matrix multiplication implementation achieved approximately:
0.062 GFLOPS


on a 1024 × 1024 matrix.

After applying the optimization techniques, the implementation achieved approximately:

0.726 GFLOPS

This represents approximately:
11.7×


the performance of the original implementation.

The optimization process therefore produced a measurable improvement rather than only a theoretical change.

---

## 9. Profiling-Guided Optimization

TensorC was also profiled using Linux `perf`.

The profiling results showed that:

AVX2Backend::matmul()

accounted for approximately 89% of sampled CPU activity in the profiling workload.

The profile also showed execution of AVX2 operations such as:

_mm256_add_pd
_mm256_mul_pd
_mm256_storeu_pd

This confirmed that the optimized matrix multiplication implementation is actually using the intended SIMD instructions.

Profiling therefore provides evidence about where the CPU is spending time instead of relying only on assumptions about performance.

---

## 10. Optimization Philosophy

TensorC follows an important performance-engineering principle:

> Measure first, optimize based on evidence, and verify the result.

Performance changes are evaluated using execution time, GFLOPS, correctness checks, and profiling information.

An optimization is useful only if it improves execution without changing the mathematical result.

This approach connects compiler optimization with actual hardware performance.
