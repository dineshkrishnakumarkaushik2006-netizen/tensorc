#include <iostream>

#include "avx2_backend.h"
#include "tensor.h"

int main() {

    Tensor A(2, 2);
    Tensor B(2, 2);

    A.set(0, 0, 1);
    A.set(0, 1, 2);
    A.set(1, 0, 3);
    A.set(1, 1, 4);

    B.set(0, 0, 5);
    B.set(0, 1, 6);
    B.set(1, 0, 7);
    B.set(1, 1, 8);

    Tensor C =
        AVX2Backend::matmul(A, B);

    std::cout
        << "AVX2 Backend Result:\n";

    C.print();

    return 0;
}