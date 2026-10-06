#ifndef TENSORC_BACKEND_H
#define TENSORC_BACKEND_H

#include "ir.h"
#include "tensor.h"

#include <string>
#include <unordered_map>

class Backend {
public:
    virtual ~Backend() = default;

    virtual void execute(
        IRProgram& program,
        std::unordered_map<std::string, Tensor>& variables
    ) = 0;
};

#endif