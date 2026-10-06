#include "ir_generator.h"

#include <stdexcept>

IRProgram IRGenerator::generate(
    const std::vector<std::unique_ptr<ASTNode>>& ast
) {
    program = IRProgram();
    temporaryCounter = 0;

    for (const auto& node : ast) {
        generateStatement(node.get());
    }

    return program;
}

std::string IRGenerator::newTemporary() {

    return "%" +
           std::to_string(temporaryCounter++);
}

void IRGenerator::generateStatement(
    const ASTNode* node
) {

    // Assignment:
    // C = A @ B
    if (node->type == ASTNodeType::Assignment) {

        const auto* assignment =
            static_cast<const AssignmentNode*>(node);

        std::string result =
            generateExpression(
                assignment->expression.get()
            );

        program.addInstruction({
            IROpcode::Store,
            result,
            "",
            "",
            assignment->variableName
        });

        return;
    }

    // print C
    if (node->type == ASTNodeType::PrintStatement) {

        const auto* print =
            static_cast<const PrintStatementNode*>(node);

        std::string result =
            generateExpression(
                print->expression.get()
            );

        program.addInstruction({
            IROpcode::Store,
            result,
            "",
            "",
            "__print__"
        });

        return;
    }

    throw std::runtime_error(
        "Unsupported statement during IR generation"
    );
}

std::string IRGenerator::generateExpression(
    const ASTNode* node
) {

    // Variable
    if (node->type == ASTNodeType::Identifier) {

        const auto* identifier =
            static_cast<const IdentifierNode*>(node);

        std::string temporary =
            newTemporary();

        program.addInstruction({
            IROpcode::Load,
            temporary,
            "",
            "",
            identifier->name
        });

        return temporary;
    }

    if (node->type == ASTNodeType::TensorLiteral) {

    const auto* tensor =
        static_cast<const TensorLiteralNode*>(node);

    std::string temporary =
        newTemporary();

    IRInstruction instruction;

    instruction.opcode =
        IROpcode::Load;

    instruction.result =
        temporary;

    instruction.operand1 =
        "";

    instruction.operand2 =
        "";

    instruction.variable =
        "<tensor_literal>";

    instruction.tensorValue =
        tensor->values;

    program.addInstruction(
        instruction
    );

    return temporary;
}
    if (node->type == ASTNodeType::FunctionCall) {

        const auto* call =
            static_cast<const FunctionCallNode*>(node);

        if (call->functionName == "relu") {

            std::string argument =
                generateExpression(
                    call->argument.get()
                );

            std::string result =
                newTemporary();

            program.addInstruction({
                IROpcode::Relu,
                result,
                argument,
                "",
                ""
            });

            return result;
        }

        throw std::runtime_error(
            "Unknown function during IR generation"
        );
    }

    // Binary expression
    if (node->type == ASTNodeType::BinaryExpression) {

        const auto* binary =
            static_cast<const BinaryExpressionNode*>(node);

        std::string left =
            generateExpression(
                binary->left.get()
            );

        std::string right =
            generateExpression(
                binary->right.get()
            );

        std::string result =
            newTemporary();

        IROpcode opcode;

        switch (binary->operatorSymbol) {

            case '@':
                opcode = IROpcode::Matmul;
                break;

            case '+':
                opcode = IROpcode::Add;
                break;

            case '-':
                opcode = IROpcode::Subtract;
                break;

            case '*':
                opcode = IROpcode::Multiply;
                break;

            default:
                throw std::runtime_error(
                    "Unknown operator during IR generation"
                );
        }

        program.addInstruction({
            opcode,
            result,
            left,
            right,
            ""
        });

        return result;
    }

    throw std::runtime_error(
        "Unsupported expression during IR generation"
    );
}