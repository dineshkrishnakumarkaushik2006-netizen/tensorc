#ifndef TENSORC_IR_GENERATOR_H
#define TENSORC_IR_GENERATOR_H

#include "ast.h"
#include "ir.h"

#include <string>
#include <vector>

class IRGenerator {
public:
    IRProgram generate(
        const std::vector<std::unique_ptr<ASTNode>>& ast
    );

private:
    IRProgram program;
    int temporaryCounter = 0;

    std::string newTemporary();

    std::string generateExpression(
        const ASTNode* node
    );

    void generateStatement(
        const ASTNode* node
    );
};

#endif