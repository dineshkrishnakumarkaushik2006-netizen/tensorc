#ifndef TENSORC_PASS_MANAGER_H
#define TENSORC_PASS_MANAGER_H

#include "ir.h"
#include "constant_folding.h"
#include "operator_fusion.h"

class PassManager {
public:
    void run(IRProgram& program);
};

#endif