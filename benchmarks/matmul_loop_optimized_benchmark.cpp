#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

void matmulOptimized(
    const std::vector<double>& A,
    const std::vector<double>& B,
    std::vector<double>& C,
    int N,
    int blockSize
) {
    for (int ii = 0; ii < N; ii += blockSize) {

        for (int kk = 0; kk < N; kk += blockSize) {

            for (int i = ii;
                 i < std::min(ii + blockSize, N);
                 ++i) {

                for (int k = kk;
                     k < std::min(kk + blockSize, N);
                     ++k) {

                    double Aik =
                        A[i * N + k];

                    for (int j = 0;
                         j < N;
                         ++j) {

                        C[i * N + j] +=
                            Aik * B[k * N + j];
                    }
                }
            }
        }
    }
}

void benchmark(int N, int blockSize) {

    std::vector<double> A(
        N * N,
        1.0
    );

    std::vector<double> B(
        N * N,
        1.0
    );

    std::vector<double> C(
        N * N,
        0.0
    );

    auto start =
        std::chrono::high_resolution_clock::now();

    matmulOptimized(
        A,
        B,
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
}

int main() {

    const int blockSize = 32;

    std::cout
        << "TensorC Loop-Optimized Matrix Multiplication Benchmark\n\n";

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