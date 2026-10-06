#ifndef TENSORC_INTERPRETER_H
#define TENSORC_INTERPRETER_H

#include "ast.h"
#include "tensor.h"

#include <string>
#include <unordered_map>
#include <vector>

class Interpreter {
public:
    void execute(
        const std::vector<std::unique_ptr<ASTNode>>& ast
    );

private:
    std::unordered_map<std::string, Tensor> variables;

    Tensor evaluate(
        const ASTNode* node
    );
};

#endif