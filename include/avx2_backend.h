#ifndef TENSORC_AVX2_BACKEND_H
#define TENSORC_AVX2_BACKEND_H

#include "backend.h"

class AVX2Backend : public Backend {
public:
    static Tensor matmul(
        const Tensor& A,
        const Tensor& B
    );

    void execute(
        IRProgram& program,
        std::unordered_map<std::string, Tensor>& variables
    ) override;
};

#endif