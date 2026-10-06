#include "ir.h"

#include <iostream>

void IRProgram::addInstruction(
    const IRInstruction& instruction
) {
    instructions.push_back(instruction);
}

std::vector<IRInstruction>&
IRProgram::getInstructions() {
    return instructions;
}

void IRProgram::print() const {

    for (const auto& instruction : instructions) {

        switch (instruction.opcode) {

            case IROpcode::Constant:
                std::cout
                    << instruction.result
                    << " = constant "
                    << instruction.variable
                    << "\n";
                break;

            case IROpcode::Load:
                std::cout
                    << instruction.result
                    << " = load "
                    << instruction.variable
                    << "\n";
                break;

            case IROpcode::Store:
                std::cout
                    << "store "
                    << instruction.result
                    << ", "
                    << instruction.variable
                    << "\n";
                break;

            case IROpcode::Matmul:
                std::cout
                    << instruction.result
                    << " = matmul "
                    << instruction.operand1
                    << ", "
                    << instruction.operand2
                    << "\n";
                break;

            case IROpcode::Add:
                std::cout
                    << instruction.result
                    << " = add "
                    << instruction.operand1
                    << ", "
                    << instruction.operand2
                    << "\n";
                break;

            case IROpcode::Multiply:
                std::cout
                    << instruction.result
                    << " = multiply "
                    << instruction.operand1
                    << ", "
                    << instruction.operand2
                    << "\n";
                break;

            case IROpcode::Subtract:
                std::cout
                    << instruction.result
                    << " = subtract "
                    << instruction.operand1
                    << ", "
                    << instruction.operand2
                    << "\n";
                break;
                        case IROpcode::Relu:
                std::cout
                    << instruction.result
                    << " = relu "
                    << instruction.operand1
                    << "\n";
                break;

            case IROpcode::FusedMatmulAddRelu:
                std::cout
                    << instruction.result
                    << " = fused_matmul_add_relu "
                    << instruction.operand1
                    << ", "
                    << instruction.operand2
                    << ", "
                    << instruction.variable
                    << "\n";
                break;
        }
    }
}