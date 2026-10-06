#include "avx2_backend.h"

#include <algorithm>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

Tensor AVX2Backend::matmul(
    const Tensor& A,
    const Tensor& B
) {
    if (A.columns() != B.rows()) {
        throw std::invalid_argument(
            "Invalid dimensions for AVX2 matrix multiplication"
        );
    }

    int M =
        static_cast<int>(A.rows());

    int K =
        static_cast<int>(A.columns());

    int N =
        static_cast<int>(B.columns());

    std::size_t aElements =
        static_cast<std::size_t>(M) * K;

    std::size_t bElements =
        static_cast<std::size_t>(K) * N;

    std::size_t cElements =
        static_cast<std::size_t>(M) * N;

    std::vector<double> aData(aElements);
    std::vector<double> bData(bElements);
    std::vector<double> btData(bElements);
    std::vector<double> cData(
        cElements,
        0.0
    );

    // Copy A into contiguous memory.
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < K; ++j) {
            aData[i * K + j] =
                A.get(i, j);
        }
    }

    // Copy B into contiguous memory.
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < N; ++j) {
            bData[i * N + j] =
                B.get(i, j);
        }
    }

    // Transpose B.
    //
    // Original:
    //
    // B column
    //
    // becomes:
    //
    // BT row
    //
    // This allows contiguous AVX2 loads.
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < N; ++j) {
            btData[j * K + i] =
                bData[i * N + j];
        }
    }

    const int blockSize = 32;

    for (int ii = 0;
         ii < M;
         ii += blockSize) {

        for (int jj = 0;
             jj < N;
             jj += blockSize) {

            for (int kk = 0;
                 kk < K;
                 kk += blockSize) {

                int iEnd =
                    std::min(
                        ii + blockSize,
                        M
                    );

                int jEnd =
                    std::min(
                        jj + blockSize,
                        N
                    );

                int kEnd =
                    std::min(
                        kk + blockSize,
                        K
                    );

                for (int i = ii;
                     i < iEnd;
                     ++i) {

                    for (int j = jj;
                         j < jEnd;
                         ++j) {

                        __m256d vectorSum =
                            _mm256_setzero_pd();

                        int k = kk;

                        // Four doubles per AVX2 operation.
                        for (; k + 3 < kEnd; k += 4) {

                            __m256d a =
                                _mm256_loadu_pd(
                                    &aData[i * K + k]
                                );

                            __m256d b =
                                _mm256_loadu_pd(
                                    &btData[j * K + k]
                                );

                            __m256d product =
                                _mm256_mul_pd(
                                    a,
                                    b
                                );

                            vectorSum =
                                _mm256_add_pd(
                                    vectorSum,
                                    product
                                );
                        }

                        double partial[4];

                        _mm256_storeu_pd(
                            partial,
                            vectorSum
                        );

                        double sum =
                            partial[0] +
                            partial[1] +
                            partial[2] +
                            partial[3];

                        // Remaining elements.
                        for (; k < kEnd; ++k) {

                            sum +=
                                aData[i * K + k] *
                                btData[j * K + k];
                        }

                        cData[i * N + j] += sum;
                    }
                }
            }
        }
    }

    Tensor result(M, N);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {

            result.set(
                i,
                j,
                cData[i * N + j]
            );
        }
    }

    return result;
}


void AVX2Backend::execute(
    IRProgram& program,
    std::unordered_map<std::string, Tensor>& variables
) {
    std::unordered_map<std::string, Tensor> temporaries;

    for (const auto& instruction :
         program.getInstructions()) {

        // ------------------------------------------------------------
        // LOAD
        // ------------------------------------------------------------
        if (instruction.opcode == IROpcode::Load) {

            if (instruction.variable == "<tensor_literal>") {

                Tensor value =
                    Tensor::fromMatrix(
                        instruction.tensorValue
                    );

                temporaries.insert_or_assign(
                    instruction.result,
                    std::move(value)
                );

                continue;
            }

            auto it =
                variables.find(
                    instruction.variable
                );

            if (it == variables.end()) {

                throw std::runtime_error(
                    "Backend: variable '" +
                    instruction.variable +
                    "' not found"
                );
            }

            temporaries.insert_or_assign(
                instruction.result,
                it->second
            );

            continue;
        }

        // ------------------------------------------------------------
        // MATMUL
        // ------------------------------------------------------------
        if (instruction.opcode == IROpcode::Matmul) {

            auto left =
                temporaries.find(
                    instruction.operand1
                );

            auto right =
                temporaries.find(
                    instruction.operand2
                );

            if (left == temporaries.end() ||
                right == temporaries.end()) {

                throw std::runtime_error(
                    "Backend: MATMUL operands not found"
                );
            }

            Tensor result =
                AVX2Backend::matmul(
                    left->second,
                    right->second
                );

            temporaries.insert_or_assign(
                instruction.result,
                std::move(result)
            );

            continue;
        }

        // ------------------------------------------------------------
        // ADD
        // ------------------------------------------------------------
        if (instruction.opcode == IROpcode::Add) {

            auto left =
                temporaries.find(
                    instruction.operand1
                );

            auto right =
                temporaries.find(
                    instruction.operand2
                );

            if (left == temporaries.end() ||
                right == temporaries.end()) {

                throw std::runtime_error(
                    "Backend: ADD operands not found"
                );
            }

            if (left->second.rows() != right->second.rows() ||
                left->second.columns() != right->second.columns()) {

                throw std::runtime_error(
                    "Backend: ADD shape mismatch"
                );
            }

            Tensor result(
                left->second.rows(),
                left->second.columns()
            );

            for (std::size_t i = 0;
                 i < left->second.rows();
                 ++i) {

                for (std::size_t j = 0;
                     j < left->second.columns();
                     ++j) {

                    result.set(
                        i,
                        j,
                        left->second.get(i, j) +
                        right->second.get(i, j)
                    );
                }
            }

            temporaries.insert_or_assign(
                instruction.result,
                std::move(result)
            );

            continue;
        }

        // ------------------------------------------------------------
        // SUBTRACT
        // ------------------------------------------------------------
        if (instruction.opcode == IROpcode::Subtract) {

            auto left =
                temporaries.find(
                    instruction.operand1
                );

            auto right =
                temporaries.find(
                    instruction.operand2
                );

            if (left == temporaries.end() ||
                right == temporaries.end()) {

                throw std::runtime_error(
                    "Backend: SUBTRACT operands not found"
                );
            }

            if (left->second.rows() != right->second.rows() ||
                left->second.columns() != right->second.columns()) {

                throw std::runtime_error(
                    "Backend: SUBTRACT shape mismatch"
                );
            }

            Tensor result(
                left->second.rows(),
                left->second.columns()
            );

            for (std::size_t i = 0;
                 i < left->second.rows();
                 ++i) {

                for (std::size_t j = 0;
                     j < left->second.columns();
                     ++j) {

                    result.set(
                        i,
                        j,
                        left->second.get(i, j) -
                        right->second.get(i, j)
                    );
                }
            }

            temporaries.insert_or_assign(
                instruction.result,
                std::move(result)
            );

            continue;
        }

        // ------------------------------------------------------------
        // ELEMENT-WISE MULTIPLICATION
        // ------------------------------------------------------------
        if (instruction.opcode == IROpcode::Multiply) {

            auto left =
                temporaries.find(
                    instruction.operand1
                );

            auto right =
                temporaries.find(
                    instruction.operand2
                );

            if (left == temporaries.end() ||
                right == temporaries.end()) {

                throw std::runtime_error(
                    "Backend: MULTIPLY operands not found"
                );
            }

            if (left->second.rows() != right->second.rows() ||
                left->second.columns() != right->second.columns()) {

                throw std::runtime_error(
                    "Backend: MULTIPLY shape mismatch"
                );
            }

            Tensor result(
                left->second.rows(),
                left->second.columns()
            );

            for (std::size_t i = 0;
                 i < left->second.rows();
                 ++i) {

                for (std::size_t j = 0;
                     j < left->second.columns();
                     ++j) {

                    result.set(
                        i,
                        j,
                        left->second.get(i, j) *
                        right->second.get(i, j)
                    );
                }
            }

            temporaries.insert_or_assign(
                instruction.result,
                std::move(result)
            );

            continue;
        }

        // ------------------------------------------------------------
        // RELU
        // ------------------------------------------------------------
        if (instruction.opcode == IROpcode::Relu) {

            auto input =
                temporaries.find(
                    instruction.operand1
                );

            if (input == temporaries.end()) {

                throw std::runtime_error(
                    "Backend: RELU operand not found"
                );
            }

            Tensor result(
                input->second.rows(),
                input->second.columns()
            );

            for (std::size_t i = 0;
                 i < input->second.rows();
                 ++i) {

                for (std::size_t j = 0;
                     j < input->second.columns();
                     ++j) {

                    double value =
                        input->second.get(i, j);

                    if (value < 0.0) {
                        value = 0.0;
                    }

                    result.set(
                        i,
                        j,
                        value
                    );
                }
            }

            temporaries.insert_or_assign(
                instruction.result,
                std::move(result)
            );

            continue;
        }

        // ------------------------------------------------------------
        // STORE
        // ------------------------------------------------------------
        if (instruction.opcode == IROpcode::Store) {

            auto value =
                temporaries.find(
                    instruction.result
                );

            if (value == temporaries.end()) {

                throw std::runtime_error(
                    "Backend: value to store not found"
                );
            }

            if (instruction.variable == "__print__") {

                value->second.print();

            } else {

                variables.insert_or_assign(
                    instruction.variable,
                    value->second
                );
            }

            continue;
        }

        // ------------------------------------------------------------
        // FUSED MATMUL + ADD + RELU
        // ------------------------------------------------------------
        if (instruction.opcode ==
            IROpcode::FusedMatmulAddRelu) {

            auto left =
                temporaries.find(
                    instruction.operand1
                );

            auto right =
                temporaries.find(
                    instruction.operand2
                );

            auto bias =
                variables.find(
                    instruction.variable
                );

            if (left == temporaries.end() ||
                right == temporaries.end() ||
                bias == variables.end()) {

                throw std::runtime_error(
                    "Backend: fused operation operands not found"
                );
            }

            Tensor matmulResult =
                AVX2Backend::matmul(
                    left->second,
                    right->second
                );

            if (matmulResult.rows() !=
                    bias->second.rows() ||
                matmulResult.columns() !=
                    bias->second.columns()) {

                throw std::runtime_error(
                    "Backend: fused bias shape mismatch"
                );
            }

            Tensor result(
                matmulResult.rows(),
                matmulResult.columns()
            );

            for (std::size_t i = 0;
                 i < matmulResult.rows();
                 ++i) {

                for (std::size_t j = 0;
                     j < matmulResult.columns();
                     ++j) {

                    double value =
                        matmulResult.get(i, j) +
                        bias->second.get(i, j);

                    if (value < 0.0) {
                        value = 0.0;
                    }

                    result.set(
                        i,
                        j,
                        value
                    );
                }
            }

            temporaries.insert_or_assign(
                instruction.result,
                std::move(result)
            );

            continue;
        }

        throw std::runtime_error(
            "Backend: unsupported IR instruction"
        );
    }
}