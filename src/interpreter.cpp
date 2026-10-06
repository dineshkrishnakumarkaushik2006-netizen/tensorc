#include "interpreter.h"

#include <iostream>
#include <stdexcept>

void Interpreter::execute(
    const std::vector<std::unique_ptr<ASTNode>>& ast
) {
    for (const auto& node : ast) {

        if (node->type == ASTNodeType::Assignment) {

            const auto* assignment =
                static_cast<const AssignmentNode*>(node.get());

            Tensor value =
                evaluate(assignment->expression.get());

            variables.insert_or_assign(
    
                assignment->variableName,
    
                std::move(value)
);
        }

        else if (node->type == ASTNodeType::PrintStatement) {

            const auto* print =
                static_cast<const PrintStatementNode*>(node.get());

            Tensor value =
                evaluate(print->expression.get());

            value.print();
        }
    }
}

Tensor Interpreter::evaluate(
    const ASTNode* node
) {

    // Variable
    if (node->type == ASTNodeType::Identifier) {

        const auto* identifier =
            static_cast<const IdentifierNode*>(node);

        auto it = variables.find(identifier->name);

        if (it == variables.end()) {
            throw std::runtime_error(
                "Variable '" +
                identifier->name +
                "' not defined"
            );
        }

        return it->second;
    }

    // Tensor literal
    if (node->type == ASTNodeType::TensorLiteral) {

        const auto* tensor =
            static_cast<const TensorLiteralNode*>(node);

        return Tensor::fromMatrix(
            tensor->values
        );
    }

    // Binary operation
    if (node->type == ASTNodeType::BinaryExpression) {

        const auto* binary =
            static_cast<const BinaryExpressionNode*>(node);

        Tensor left =
            evaluate(binary->left.get());

        Tensor right =
            evaluate(binary->right.get());

        if (binary->operatorSymbol == '@') {
            return Tensor::matmul(left, right);
        }

        throw std::runtime_error(
            "Unsupported tensor operation"
        );
    }

    throw std::runtime_error(
        "Unsupported AST node during execution"
    );
}