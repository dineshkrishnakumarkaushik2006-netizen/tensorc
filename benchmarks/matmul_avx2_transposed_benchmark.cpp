#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <immintrin.h>

void transposeMatrix(
    const double* B,
    double* BT,
    int N
) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            BT[j * N + i] =
                B[i * N + j];
        }
    }
}

void matmulAVX2(
    const double* A,
    const double* BT,
    double* C,
    int N,
    int blockSize
) {
    for (int ii = 0; ii < N; ii += blockSize) {

        for (int jj = 0; jj < N; jj += blockSize) {

            for (int kk = 0; kk < N; kk += blockSize) {

                int iEnd =
                    std::min(ii + blockSize, N);

                int jEnd =
                    std::min(jj + blockSize, N);

                int kEnd =
                    std::min(kk + blockSize, N);

                for (int i = ii; i < iEnd; ++i) {

                    for (int j = jj; j < jEnd; ++j) {

                        __m256d vectorSum =
                            _mm256_setzero_pd();

                        int k = kk;

                        for (; k + 3 < kEnd; k += 4) {

                            __m256d a =
                                _mm256_loadu_pd(
                                    &A[i * N + k]
                                );

                            __m256d b =
                                _mm256_loadu_pd(
                                    &BT[j * N + k]
                                );

                            __m256d product =
                                _mm256_mul_pd(a, b);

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

                        for (; k < kEnd; ++k) {

                            sum +=
                                A[i * N + k] *
                                BT[j * N + k];
                        }

                        C[i * N + j] += sum;
                    }
                }
            }
        }
    }
}
bool verifyResult(
    const double* C,
    int N
) {
    double expected =
        static_cast<double>(N);

    for (int i = 0; i < N; ++i) {

        for (int j = 0; j < N; ++j) {

            double actual =
                C[i * N + j];

            if (actual != expected) {

                std::cout
                    << "Verification failed at ["
                    << i
                    << "]["
                    << j
                    << "]: expected "
                    << expected
                    << ", got "
                    << actual
                    << "\n";

                return false;
            }
        }
    }

    return true;
}
void benchmark(
    int N,
    int blockSize
) {
    std::size_t elements =
        static_cast<std::size_t>(N) * N;

    std::size_t bytes =
        elements * sizeof(double);

    double* A = nullptr;
    double* B = nullptr;
    double* BT = nullptr;
    double* C = nullptr;

    if (posix_memalign(
            reinterpret_cast<void**>(&A),
            32,
            bytes) != 0 ||
        posix_memalign(
            reinterpret_cast<void**>(&B),
            32,
            bytes) != 0 ||
        posix_memalign(
            reinterpret_cast<void**>(&BT),
            32,
            bytes) != 0 ||
        posix_memalign(
            reinterpret_cast<void**>(&C),
            32,
            bytes) != 0) {

        std::cerr
            << "Aligned memory allocation failed.\n";

        std::free(A);
        std::free(B);
        std::free(BT);
        std::free(C);

        return;
    }

    for (std::size_t i = 0; i < elements; ++i) {
        A[i] = 1.0;
        B[i] = 1.0;
        C[i] = 0.0;
    }

    // Transpose B before multiplication.
    transposeMatrix(
        B,
        BT,
        N
    );

    auto start =
        std::chrono::high_resolution_clock::now();

    matmulAVX2(
        A,
        BT,
        C,
        N,
        blockSize
    );

    auto end =
        std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed =
        end - start;

    double seconds =
        elapsed.count();

    double operations =
        2.0 *
        N *
        N *
        N;

    double gflops =
        operations /
        seconds /
        1e9;
    bool correct =
    verifyResult(C, N);

    std::cout
        << std::setw(6)
        << N
        << " x "
        << std::setw(6)
        << N
        << "    ";

    std::cout
        << std::fixed
        << std::setprecision(3)
        << std::setw(10)
        << seconds * 1000.0
        << " ms    ";

    std::cout
        << std::setprecision(3)
        << gflops
        << " GFLOPS\n";
    std::cout
    << "    Verification: "
    << (correct ? "PASS" : "FAIL")
    << "\n";

    std::free(A);
    std::free(B);
    std::free(BT);
    std::free(C);
}

int main() {

    const int blockSize = 32;

    std::cout
        << "TensorC AVX2 Transposed Matrix Multiplication Benchmark\n\n";

    std::cout
        << "Block size: "
        << blockSize
        << "\n\n";

    std::cout
        << "Size          Time          Performance\n";

    benchmark(128, blockSize);
    benchmark(256, blockSize);
    benchmark(512, blockSize);
    benchmark(1024, blockSize);

    return 0;
}