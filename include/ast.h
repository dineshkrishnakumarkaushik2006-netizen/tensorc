#ifndef TENSORC_AST_H
#define TENSORC_AST_H

#include <memory>
#include <string>
#include <vector>

enum class ASTNodeType {
    Number,
    Identifier,
    TensorLiteral,
    BinaryExpression,
    FunctionCall,
    Assignment,
    PrintStatement
};

struct ASTNode {

    ASTNodeType type;

    explicit ASTNode(
        ASTNodeType type
    )
        : type(type) {
    }

    virtual ~ASTNode() = default;
};


struct NumberNode : ASTNode {

    double value;

    explicit NumberNode(
        double value
    )
        : ASTNode(ASTNodeType::Number),
          value(value) {
    }
};


struct IdentifierNode : ASTNode {

    std::string name;

    explicit IdentifierNode(
        const std::string& name
    )
        : ASTNode(ASTNodeType::Identifier),
          name(name) {
    }
};


struct TensorLiteralNode : ASTNode {

    std::vector<std::vector<double>> values;

    explicit TensorLiteralNode(
        const std::vector<std::vector<double>>& values
    )
        : ASTNode(ASTNodeType::TensorLiteral),
          values(values) {
    }
};


struct BinaryExpressionNode : ASTNode {

    std::unique_ptr<ASTNode> left;

    std::unique_ptr<ASTNode> right;

    char operatorSymbol;

    BinaryExpressionNode(
        std::unique_ptr<ASTNode> left,
        char operatorSymbol,
        std::unique_ptr<ASTNode> right
    )
        : ASTNode(ASTNodeType::BinaryExpression),
          left(std::move(left)),
          right(std::move(right)),
          operatorSymbol(operatorSymbol) {
    }
};


struct FunctionCallNode : ASTNode {

    std::string functionName;

    std::unique_ptr<ASTNode> argument;

    FunctionCallNode(
        const std::string& functionName,
        std::unique_ptr<ASTNode> argument
    )
        : ASTNode(ASTNodeType::FunctionCall),
          functionName(functionName),
          argument(std::move(argument)) {
    }
};


struct AssignmentNode : ASTNode {

    std::string variableName;

    std::unique_ptr<ASTNode> expression;

    AssignmentNode(
        const std::string& variableName,
        std::unique_ptr<ASTNode> expression
    )
        : ASTNode(ASTNodeType::Assignment),
          variableName(variableName),
          expression(std::move(expression)) {
    }
};


struct PrintStatementNode : ASTNode {

    std::unique_ptr<ASTNode> expression;

    explicit PrintStatementNode(
        std::unique_ptr<ASTNode> expression
    )
        : ASTNode(ASTNodeType::PrintStatement),
          expression(std::move(expression)) {
    }
};

#endif
