#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

void matmulBlocked(
    const std::vector<double>& A,
    const std::vector<double>& B,
    std::vector<double>& C,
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

                        double sum =
                            C[i * N + j];

                        for (int k = kk; k < kEnd; ++k) {

                            sum +=
                                A[i * N + k] *
                                B[k * N + j];
                        }

                        C[i * N + j] = sum;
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

    matmulBlocked(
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
        << "TensorC Blocked Matrix Multiplication Benchmark\n\n";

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