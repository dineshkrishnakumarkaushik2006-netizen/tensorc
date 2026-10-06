# TensorC Compiler Architecture

TensorC is organized as a sequence of compiler stages that transform a high-level tensor program into optimized CPU execution.

The main compilation pipeline is:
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
      v
  AVX2 Backend
      |
      v
 CPU Execution

Each stage has a specific responsibility and passes its result to the next stage.

---
## 1. Source Program

The user writes mathematical operations using the TensorC language.

Example:

let A = [[1, 2], [3, 4]]
let B = [[5, 6], [7, 8]]

C = A @ B

print C

The user describes the computation without manually specifying the low-level CPU instructions required to perform it.

---

## 2. Lexer

The lexer performs lexical analysis.

It reads the source code character by character and converts it into a sequence of tokens.

For example:
A @ B

produces tokens representing:

Identifier(A)
Operator(@)
Identifier(B)

The lexer is responsible for recognizing the basic elements of the TensorC language.

---

## 3. Parser

The parser receives the tokens produced by the lexer and determines their structure.

It builds an Abstract Syntax Tree (AST) representing the program.

For:
C = A @ B

the AST represents the assignment and the matrix multiplication operation.
The parser therefore converts a flat sequence of tokens into a structured representation that later compiler stages can understand.

---

## 4. Abstract Syntax Tree

The AST represents the logical structure of the TensorC program.

TensorC contains AST nodes for operations including:

* numbers
* identifiers
* tensor literals
* binary expressions
* function calls
* assignments
* print statements

The AST is independent of the eventual CPU implementation.

This separation allows the compiler to reason about what the program means before deciding how it should execute.

---

## 5. Semantic Analysis

The semantic analyzer checks whether the parsed program is valid.

It performs checks such as:

* variable existence
* duplicate definitions
* tensor shape consistency
* matrix multiplication compatibility
* element-wise operation compatibility
* valid ReLU usage
* supported operations

For example:

A = (2 x 3)
B = (2 x 2)

A @ B

is rejected because the number of columns in `A` does not match the number of rows in `B`.

Semantic analysis prevents invalid tensor operations from reaching the execution stage.

---

## 6. Tensor Representation

TensorC represents tensors using contiguous storage together with their dimensions.

A tensor contains:

* number of rows
* number of columns
* numerical data

TensorC currently focuses primarily on two-dimensional tensors and matrix operations.

The tensor representation is used by both the interpreter-style execution path and the optimized CPU backend.

---

## 7. Intermediate Representation

After semantic analysis, TensorC converts the program into an Intermediate Representation (IR).

The IR provides a lower-level representation of the computation.

For example:

%3 = load A
%4 = load B
%5 = matmul %3, %4
store %5, C

The IR describes the operations that must be performed without directly tying them to specific CPU instructions.
This is an important separation in the compiler architecture.
The frontend determines **what the program means**, while the backend determines **how that computation is executed**.

---

## 8. Optimization Passes

TensorC applies optimization passes to the IR before execution.

The optimization infrastructure is managed through a pass manager.

Current optimization passes include:

### Constant Folding

Constant expressions can be evaluated during compilation instead of during execution.

### Operator Fusion

Related operations can be combined into a single operation.

For example:

C = A @ B
D = C + bias
E = relu(D)

can be transformed into:

fused_matmul_add_relu

The fused operation avoids unnecessary intermediate processing and allows the backend to execute the combined computation directly.

---

## 9. Backend

After optimization, the IR is passed to the backend.

TensorC currently contains an AVX2 CPU backend.

The backend is responsible for converting the high-level IR operations into actual tensor computations executed by the CPU.

The backend supports operations including:

* load
* store
* matrix multiplication
* addition
* subtraction
* multiplication
* ReLU
* fused matrix multiplication + addition + ReLU

---

## 10. AVX2 Matrix Multiplication

TensorC's matrix multiplication backend uses several CPU optimization techniques.

### Cache Blocking

Large matrices are divided into smaller blocks so that more of the active data can remain in CPU cache.

### Matrix Transposition

Matrix `B` is transposed before the main computation.
Without transposition, accessing a column of a row-major matrix results in non-contiguous memory accesses.
After transposition, the values needed for the computation can be accessed more sequentially.
This improves memory locality.

### AVX2 SIMD

AVX2 provides 256-bit vector registers.
For double-precision values, one AVX2 register can contain four `double` values.
TensorC uses AVX2 instructions such as:

_mm256_loadu_pd
_mm256_mul_pd
_mm256_add_pd
_mm256_storeu_pd

to perform multiple arithmetic operations in parallel.

---

## 11. Operator Fusion

One of TensorC's compiler-level optimizations is operator fusion.

Consider:

C = A @ B
D = C + bias
E = relu(D)

A straightforward implementation creates several intermediate results.
TensorC's optimization pass can recognize this data-flow pattern and replace it with:

fused_matmul_add_relu

The AVX2 backend then executes the fused operation directly.
This demonstrates how TensorC can optimize beyond individual instructions by looking at multiple operations together.

---

## 12. Execution

After optimization, the AVX2 backend executes the resulting operations.

The overall process is therefore:

High-level tensor program
          |
          v
       Tokens
          |
          v
         AST
          |
          v
   Semantic validation
          |
          v
          IR
          |
          v
   Optimized IR
          |
          v
     AVX2 Backend
          |
          v
      CPU execution


The final numerical result is produced by executing the optimized tensor operations on the CPU.

---

## 13. Design Principle

The central design principle of TensorC is separation between the **computation** and its **implementation**.

For example:
A @ B

describes a mathematical matrix multiplication.

The IR represents that operation as:
matmul

The backend then decides how to execute it efficiently using techniques such as:

* blocking
* transposition
* SIMD
* CPU-specific instructions

This architecture makes it possible to improve the backend without changing the TensorC language itself.

It also provides a foundation for supporting additional hardware backends in the future.

---

## Summary

TensorC follows a complete compiler pipeline:

Source
  ↓
Lexical Analysis
  ↓
Parsing
  ↓
AST
  ↓
Semantic Analysis
  ↓
Tensor IR
  ↓
Optimization
  ↓
AVX2 Code/Execution Backend
  ↓
CPU

This architecture connects high-level tensor programming with compiler optimization and low-level CPU performance engineering in a single system.
