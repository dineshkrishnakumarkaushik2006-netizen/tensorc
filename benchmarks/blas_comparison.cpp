#include "avx2_backend.h"
#include "tensor.h"

#include <cblas.h>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>

using Clock = std::chrono::high_resolution_clock;

struct BenchmarkResult {
    double milliseconds;
    double gflops;
};

BenchmarkResult benchmarkTensorC(
    const std::vector<double>& A,
    const std::vector<double>& B,
    int N
) {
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

    double bestTime = 1e100;

    for (int run = 0; run < 3; ++run) {

        auto start = Clock::now();

        Tensor C =
            AVX2Backend::matmul(tensorA, tensorB);

        auto end = Clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        bestTime =
            std::min(bestTime, milliseconds);

        (void)C;
    }

    double operations =
        2.0 * N * N * N;

    double gflops =
        operations /
        (bestTime / 1000.0) /
        1e9;

    return {
        bestTime,
        gflops
    };
}


BenchmarkResult benchmarkOpenBLAS(
    const std::vector<double>& A,
    const std::vector<double>& B,
    int N
) {
    std::vector<double> C(
        N * N,
        0.0
    );

    // Warm-up
    cblas_dgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        N,
        N,
        N,
        1.0,
        A.data(),
        N,
        B.data(),
        N,
        0.0,
        C.data(),
        N
    );

    double bestTime = 1e100;

    for (int run = 0; run < 3; ++run) {

        std::fill(
            C.begin(),
            C.end(),
            0.0
        );

        auto start = Clock::now();

        cblas_dgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasNoTrans,
            N,
            N,
            N,
            1.0,
            A.data(),
            N,
            B.data(),
            N,
            0.0,
            C.data(),
            N
        );

        auto end = Clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        bestTime =
            std::min(bestTime, milliseconds);
    }

    double operations =
        2.0 * N * N * N;

    double gflops =
        operations /
        (bestTime / 1000.0) /
        1e9;

    return {
        bestTime,
        gflops
    };
}


bool verifyResults(
    const std::vector<double>& A,
    const std::vector<double>& B,
    int N
) {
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

    Tensor tensorC =
        AVX2Backend::matmul(
            tensorA,
            tensorB
        );

    std::vector<double> blasC(
        N * N,
        0.0
    );

    cblas_dgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasNoTrans,
        N,
        N,
        N,
        1.0,
        A.data(),
        N,
        B.data(),
        N,
        0.0,
        blasC.data(),
        N
    );

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {

            double tensorValue =
                tensorC.get(i, j);

            double blasValue =
                blasC[i * N + j];

            if (std::abs(
                    tensorValue - blasValue
                ) > 1e-9) {

                return false;
            }
        }
    }

    return true;
}


int main() {

    std::cout
        << "============================================\n";

    std::cout
        << "TensorC vs OpenBLAS Benchmark\n";

    std::cout
        << "============================================\n\n";

    std::vector<int> sizes = {
        128,
        256,
        512,
        1024
    };

    std::mt19937 generator(42);

    std::uniform_real_distribution<double> distribution(
        0.0,
        1.0
    );

    std::cout
        << std::left
        << std::setw(10) << "Matrix"
        << std::setw(18) << "TensorC ms"
        << std::setw(18) << "TensorC GFLOPS"
        << std::setw(18) << "OpenBLAS ms"
        << std::setw(18) << "OpenBLAS GFLOPS"
        << std::setw(12) << "Ratio"
        << "Check\n";

    std::cout
        << "-------------------------------------------------------------------------------\n";

    for (int N : sizes) {

        std::vector<double> A(
            N * N
        );

        std::vector<double> B(
            N * N
        );

        for (double& value : A) {
            value = distribution(generator);
        }

        for (double& value : B) {
            value = distribution(generator);
        }

        BenchmarkResult tensorC =
            benchmarkTensorC(
                A,
                B,
                N
            );

        BenchmarkResult openBLAS =
            benchmarkOpenBLAS(
                A,
                B,
                N
            );

        bool correct =
            verifyResults(
                A,
                B,
                N
            );

        double ratio =
            tensorC.gflops /
            openBLAS.gflops *
            100.0;

        std::cout
            << std::fixed
            << std::setprecision(3)

            << std::left
            << std::setw(10)
            << (std::to_string(N) + "x" +
                std::to_string(N))

            << std::setw(18)
            << tensorC.milliseconds

            << std::setw(18)
            << tensorC.gflops

            << std::setw(18)
            << openBLAS.milliseconds

            << std::setw(18)
            << openBLAS.gflops

            << std::setw(12)
            << ratio

            << (correct ? "PASS" : "FAIL")

            << "\n";
    }

    std::cout
        << "\n============================================\n";

    std::cout
        << "Benchmark completed.\n";

    std::cout
        << "============================================\n";

    return 0;
}