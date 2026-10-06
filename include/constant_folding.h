#ifndef TENSORC_CONSTANT_FOLDING_H
#define TENSORC_CONSTANT_FOLDING_H

#include "ir.h"

class ConstantFolding {
public:
    void run(IRProgram& program);
};

#endif