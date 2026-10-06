# TensorC

TensorC is a small shape-aware tensor programming language and compiler written in C++.

It allows users to express matrix and tensor computations at a high level while the compiler converts those operations into an intermediate representation (IR), applies optimization passes, and executes them using an optimized CPU backend with AVX2 SIMD instructions.

## Example

A TensorC program can look like:

let A = [[1, 2], [3, 4]]
let B = [[5, 6], [7, 8]]

C = A @ B

print C

Output:

19 22
43 50

Instead of manually writing low-level matrix multiplication code, the user describes the computation and TensorC handles its representation, optimization, and execution.

---

## Compiler Architecture

TensorC Source
      |
      v
    Lexer
      |
      v
    Parser
      |
      v
     AST
      |
      v
Semantic Analysis
      |
      v
   Tensor IR
      |
      v
Optimization Passes
      |
      +------------------+
      |                  |
      v                  v
Constant Folding    Operator Fusion
      |                  |
      +--------+---------+
               |
               v
          AVX2 Backend
               |
               v
          CPU Execution

TensorC separates the mathematical meaning of a program from the way that computation is executed on the CPU.

---

## Main Components

### Lexer

The lexer converts the TensorC source code into tokens.

For example:

A @ B

is converted into tokens representing the identifiers `A` and `B` and the matrix multiplication operator `@`.

### Parser

The parser converts the tokens into an Abstract Syntax Tree (AST).

The AST represents the structure of the TensorC program and its mathematical operations.

### Semantic Analysis

The semantic analyzer checks whether a TensorC program is valid before execution.

It detects errors such as:

* undefined variables
* duplicate variable definitions
* incompatible tensor shapes
* invalid matrix multiplication
* invalid ReLU operations
* unsupported operations

For example:

(2 x 3) @ (2 x 2)
is rejected because the dimensions required for matrix multiplication do not match.

### Tensor IR

TensorC converts the AST into an intermediate representation (IR).
The IR provides a lower-level representation of the computation that can be analyzed and optimized independently of the original source syntax.

For example:

%3 = load A
%4 = load B
%5 = matmul %3, %4

This separation makes it possible to apply compiler optimizations before the computation reaches the CPU backend.

---

## Optimization

TensorC currently contains optimization infrastructure including constant folding and operator fusion.

### Constant Folding

Constant arithmetic expressions can be evaluated during compilation instead of during execution.

### Operator Fusion

TensorC can recognize a sequence of related tensor operations and combine them into a single operation.

For example:

C = A @ B
D = C + bias
E = relu(D)

can be transformed into:
fused_matmul_add_relu

This reduces unnecessary intermediate computation and data movement.
---

## AVX2 Backend

TensorC includes an AVX2 CPU backend for matrix multiplication.

The matrix multiplication implementation uses:
* cache blocking
* improved memory access patterns
* matrix transposition
* AVX2 SIMD instructions
* vectorized arithmetic

AVX2 allows multiple double-precision values to be processed in parallel using 256-bit vector registers.
The backend converts the compiler's tensor operations into actual CPU execution.

---

## Supported Operations

| Operation | Meaning                     |
| --------- | --------------------------- |
| `+`       | Element-wise addition       |
| `-`       | Element-wise subtraction    |
| `*`       | Element-wise multiplication |
| `@`       | Matrix multiplication       |
| `relu()`  | ReLU activation             |

Example:

let A = [[1, 2], [3, 4]]
let B = [[5, 6], [7, 8]]
let bias = [[1, 1], [1, 1]]

C = A @ B
D = C + bias
E = relu(D)

print E
Output:

20 23
44 51

---

## Testing

TensorC contains an automated test suite covering:

* lexical analysis
* parsing
* semantic analysis
* tensor operations
* shape validation
* IR generation
* matrix multiplication
* AVX2 backend execution
* invalid program detection

The project uses CTest for automated test execution.

Build and run the tests with:

```bash
cmake -S . -B build
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```
---

## Performance

TensorC's matrix multiplication implementation was progressively optimized using cache blocking, improved memory access patterns, memory alignment, AVX2 SIMD instructions, and matrix transposition.
For a 1024 × 1024 matrix multiplication, the original implementation achieved:
0.062 GFLOPS

The optimized implementation achieved:
0.726 GFLOPS

This represents approximately an **11.7× improvement** over the original implementation.

### TensorC vs OpenBLAS

TensorC was benchmarked against OpenBLAS, a highly optimized implementation of the BLAS numerical computing standard. Both implementations were measured using the same benchmark program and input sizes, with numerical correctness verified after each test.

For a 1024 × 1024 matrix multiplication, the final controlled benchmark produced approximately:

| Implementation | Time | Performance |
| -------------- | ---: | ----------: |
| TensorC | 447 ms | 4.8 GFLOPS |
| OpenBLAS | 33.6 ms | 64.0 GFLOPS |

TensorC achieved approximately **7.5% of the measured OpenBLAS throughput** in the controlled benchmark.

Two independent benchmark runs produced TensorC results of 4.859 and 4.737 GFLOPS, while OpenBLAS achieved 63.165 and 64.839 GFLOPS. All correctness checks passed.

OpenBLAS remains significantly faster because it is a mature numerical library with highly optimized CPU-specific kernels. The comparison provides a realistic performance baseline and identifies further kernel optimization as an important future direction for TensorC.

---

## Profiling

Linux `perf` was used to investigate where TensorC spends CPU time during matrix multiplication.

Profiling showed that:

AVX2Backend::matmul()

accounted for approximately **89% of sampled CPU activity** in the profiling workload.

The profile also identified AVX2 operations including:

_mm256_add_pd
_mm256_mul_pd
_mm256_storeu_pd

This confirmed that TensorC's matrix multiplication is actually executing through the AVX2 vectorized implementation.
The profiling results also established that the matrix multiplication kernel itself is the primary CPU hotspot rather than benchmark setup or unrelated compiler code.

---

## Project Structure

tensorc/
├── CMakeLists.txt
├── README.md
├── src/
├── include/
├── tests/
├── examples/
├── benchmarks/
├── docs/
└── .git/
### Important directories

**`src/`**
Compiler and backend implementation.

**`include/`**
Public header files.

**`tests/`**
Automated compiler and backend tests.

**`examples/`**
Example TensorC programs.

**`benchmarks/`**
Performance benchmarks and profiling programs.

**`docs/`**
Language and compiler documentation.

---

## Building TensorC

TensorC uses CMake.

From the project root:

```bash
cmake -S . -B build
cmake --build build -j$(nproc)
```

Run the compiler:

```bash
./build/tensorc
```

Run the automated tests:

```bash
ctest --test-dir build --output-on-failure
```

---

## Technologies

* C++
* CMake
* Git
* Compiler Design
* Abstract Syntax Trees
* Intermediate Representation
* Compiler Optimization
* Tensor Computation
* SIMD
* AVX2
* Linux `perf`
* OpenBLAS
* CTest

---

## Project Goal

TensorC is a learning-oriented compiler project focused on understanding how high-level tensor operations can be represented, analyzed, optimized, and executed efficiently on real CPU hardware.

The project combines:

* compiler construction
* intermediate representations
* optimization
* numerical computing
* CPU architecture
* SIMD programming
* performance engineering
* tensor computation

into a single end-to-end system.

The long-term goal is to explore how compiler techniques can automatically transform high-level mathematical operations into efficient hardware-oriented execution.
