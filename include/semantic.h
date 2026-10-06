#ifndef TENSORC_SEMANTIC_H
#define TENSORC_SEMANTIC_H

#include "ast.h"
#include "type.h"

#include <string>
#include <unordered_map>
#include <vector>

class SemanticAnalyzer {
public:
    void analyze(
        const std::vector<std::unique_ptr<ASTNode>>& nodes
    );

private:
    std::unordered_map<std::string, Type> variables;

    void analyzeStatement(const ASTNode* node);

    Type analyzeExpression(const ASTNode* node);
};

#endif