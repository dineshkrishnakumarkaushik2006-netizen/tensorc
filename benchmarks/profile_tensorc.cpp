#include "avx2_backend.h"
#include "tensor.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

int main() {
    const int N = 1024;

    std::cout << "TensorC Profiling Benchmark\n";
    std::cout << "Matrix: " << N << "x" << N << "\n";

    std::vector<double> A(N * N);
    std::vector<double> B(N * N);

    std::mt19937 generator(42);
    std::uniform_real_distribution<double> distribution(0.0, 1.0);

    for (double& value : A) {
        value = distribution(generator);
    }

    for (double& value : B) {
        value = distribution(generator);
    }

    Tensor tensorA = Tensor::fromMatrix(
        std::vector<std::vector<double>>(
            N,
            std::vector<double>(N)
        )
    );

    Tensor tensorB = Tensor::fromMatrix(
        std::vector<std::vector<double>>(
            N,
            std::vector<double>(N)
        )
    );

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            tensorA.set(i, j, A[i * N + j]);
            tensorB.set(i, j, B[i * N + j]);
        }
    }

    // Warm-up
    Tensor warmup = AVX2Backend::matmul(tensorA, tensorB);
    (void)warmup;

    constexpr int runs = 10;

    double totalMilliseconds = 0.0;

    for (int run = 0; run < runs; ++run) {
        auto start = std::chrono::high_resolution_clock::now();

        Tensor C = AVX2Backend::matmul(tensorA, tensorB);

        auto end = std::chrono::high_resolution_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        totalMilliseconds += milliseconds;

        // Prevent the compiler from treating the result as unused.
        volatile double check = C.get(0, 0);
        (void)check;
    }

    double averageMilliseconds =
        totalMilliseconds / runs;

    double operations = 2.0 * N * N * N;

    double gflops =
        operations /
        (averageMilliseconds / 1000.0) /
        1e9;

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "Average time: "
              << averageMilliseconds
              << " ms\n";

    std::cout << "Performance: "
              << gflops
              << " GFLOPS\n";

    return 0;
}