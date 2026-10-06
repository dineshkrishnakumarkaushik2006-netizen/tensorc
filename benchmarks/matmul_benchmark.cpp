#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

void matmul(
    const std::vector<double>& A,
    const std::vector<double>& B,
    std::vector<double>& C,
    int N
) {
    for (int i = 0; i < N; ++i) {

        for (int j = 0; j < N; ++j) {

            double sum = 0.0;

            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] *
                       B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

void benchmark(int N) {

    std::vector<double> A(N * N, 1.0);
    std::vector<double> B(N * N, 1.0);
    std::vector<double> C(N * N, 0.0);

    auto start =
        std::chrono::high_resolution_clock::now();

    matmul(A, B, C, N);

    auto end =
        std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed =
        end - start;

    double seconds =
        elapsed.count();

    double operations =
        2.0 * N * N * N;

    double gflops =
        operations / seconds / 1e9;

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
        << (seconds * 1000.0)
        << " ms    ";

    std::cout
        << std::setprecision(3)
        << gflops
        << " GFLOPS\n";
}

int main() {

    std::cout
        << "TensorC Matrix Multiplication Benchmark\n\n";

    std::cout
        << "Size          Time          Performance\n";

    benchmark(128);
    benchmark(256);
    benchmark(512);
    benchmark(1024);

    return 0;
}
