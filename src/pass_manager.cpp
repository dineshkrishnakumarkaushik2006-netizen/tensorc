#include "pass_manager.h"

void PassManager::run(
    IRProgram& program
) {
    ConstantFolding constantFolding;

    constantFolding.run(program);

    OperatorFusion operatorFusion;

    operatorFusion.run(program);
}