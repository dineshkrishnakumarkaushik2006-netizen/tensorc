#include "semantic.h"

#include <stdexcept>
#include <string>

void SemanticAnalyzer::analyze(
    const std::vector<std::unique_ptr<ASTNode>>& nodes
) {
    variables.clear();

    for (const auto& node : nodes) {
        analyzeStatement(node.get());
    }
}

void SemanticAnalyzer::analyzeStatement(
    const ASTNode* node
) {

    if (node->type == ASTNodeType::Assignment) {

        const auto* assignment =
            static_cast<const AssignmentNode*>(node);

        if (variables.find(assignment->variableName)
            != variables.end()) {

            throw std::runtime_error(
                "Semantic error: variable '" +
                assignment->variableName +
                "' is already defined"
            );
        }

        Type expressionType =
            analyzeExpression(
                assignment->expression.get()
            );

        variables.insert_or_assign(
            assignment->variableName,
            expressionType
        );

        return;
    }

    if (node->type == ASTNodeType::PrintStatement) {

        const auto* print =
            static_cast<const PrintStatementNode*>(node);

        analyzeExpression(
            print->expression.get()
        );

        return;
    }

    throw std::runtime_error(
        "Semantic error: unsupported statement"
    );
}


Type SemanticAnalyzer::analyzeExpression(
    const ASTNode* node
) {

    // Number
    if (node->type == ASTNodeType::Number) {

        return Type(BaseType::F64);
    }


    // Identifier
    if (node->type == ASTNodeType::Identifier) {

        const auto* identifier =
            static_cast<const IdentifierNode*>(node);

        auto it =
            variables.find(identifier->name);

        if (it == variables.end()) {

            throw std::runtime_error(
                "Semantic error: variable '" +
                identifier->name +
                "' is not defined"
            );
        }

        return it->second;
    }


    // Tensor literal
    if (node->type == ASTNodeType::TensorLiteral) {

        const auto* tensor =
            static_cast<const TensorLiteralNode*>(node);

        if (tensor->values.empty()) {

            throw std::runtime_error(
                "Semantic error: tensor cannot be empty"
            );
        }

        std::size_t columns =
            tensor->values[0].size();

        if (columns == 0) {

            throw std::runtime_error(
                "Semantic error: tensor cannot contain empty rows"
            );
        }

        for (const auto& row :
             tensor->values) {

            if (row.size() != columns) {

                throw std::runtime_error(
                    "Semantic error: tensor rows must have the same size"
                );
            }
        }

        Shape shape(
            tensor->values.size(),
            columns
        );

        return Type(
            BaseType::F64,
            shape
        );
    }


    // Binary expression
    if (node->type ==
        ASTNodeType::BinaryExpression) {

        const auto* binary =
            static_cast<
                const BinaryExpressionNode*
            >(node);

        Type leftType =
            analyzeExpression(
                binary->left.get()
            );

        Type rightType =
            analyzeExpression(
                binary->right.get()
            );

        if (!leftType.isTensor() ||
            !rightType.isTensor()) {

            throw std::runtime_error(
                "Semantic error: tensor operation requires tensors"
            );
        }

        const Shape& leftShape =
            leftType.getShape();

        const Shape& rightShape =
            rightType.getShape();

        char op =
            binary->operatorSymbol;


        // Matrix multiplication
        if (op == '@') {

            if (!leftShape.canMultiply(
                    rightShape)) {

                throw std::runtime_error(
                    "Semantic error: cannot multiply tensors with shapes (" +
                    std::to_string(
                        leftShape.rows()
                    ) +
                    "," +
                    std::to_string(
                        leftShape.columns()
                    ) +
                    ") and (" +
                    std::to_string(
                        rightShape.rows()
                    ) +
                    "," +
                    std::to_string(
                        rightShape.columns()
                    ) +
                    ")"
                );
            }

            Shape resultShape =
                leftShape.multiply(
                    rightShape
                );

            return Type(
                BaseType::F64,
                resultShape
            );
        }


        // Element-wise operations
        if (op == '+' ||
            op == '-' ||
            op == '*') {

            if (leftShape.rows() !=
                    rightShape.rows() ||
                leftShape.columns() !=
                    rightShape.columns()) {

                throw std::runtime_error(
                    "Semantic error: operator '" +
                    std::string(1, op) +
                    "' requires tensors with the same shape, but got (" +
                    std::to_string(
                        leftShape.rows()
                    ) +
                    "," +
                    std::to_string(
                        leftShape.columns()
                    ) +
                    ") and (" +
                    std::to_string(
                        rightShape.rows()
                    ) +
                    "," +
                    std::to_string(
                        rightShape.columns()
                    ) +
                    ")"
                );
            }

            return leftType;
        }


        throw std::runtime_error(
            "Semantic error: unsupported operator '" +
            std::string(1, op) +
            "'"
        );
    }


    // Function call
    if (node->type ==
        ASTNodeType::FunctionCall) {

        const auto* call =
            static_cast<
                const FunctionCallNode*
            >(node);

        if (call->functionName == "relu") {

            Type argumentType =
                analyzeExpression(
                    call->argument.get()
                );

            if (!argumentType.isTensor()) {

                throw std::runtime_error(
                    "Semantic error: relu() requires a tensor"
                );
            }

            return argumentType;
        }

        throw std::runtime_error(
            "Semantic error: unknown function '" +
            call->functionName +
            "'"
        );
    }


    throw std::runtime_error(
        "Semantic error: unsupported expression"
    );
}