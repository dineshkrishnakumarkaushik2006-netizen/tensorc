#include "constant_folding.h"

#include <unordered_map>
#include <string>
#include <cstdlib>

void ConstantFolding::run(
    IRProgram& program
) {

    auto& instructions =
        program.getInstructions();

    std::unordered_map<
        std::string,
        double
    > constants;

    for (auto& instruction : instructions) {

        // Remember constant values.
        if (instruction.opcode ==
            IROpcode::Constant) {

            constants[instruction.result] =
                std::stod(instruction.variable);

            continue;
        }

        // Try to fold addition.
        if (instruction.opcode ==
            IROpcode::Add) {

            auto left =
                constants.find(
                    instruction.operand1
                );

            auto right =
                constants.find(
                    instruction.operand2
                );

            if (left != constants.end() &&
                right != constants.end()) {

                double result =
                    left->second +
                    right->second;

                instruction.opcode =
                    IROpcode::Constant;

                instruction.variable =
                    std::to_string(result);

                instruction.operand1 = "";
                instruction.operand2 = "";

                constants[instruction.result] =
                    result;
            }

            continue;
        }

        // Try to fold subtraction.
        if (instruction.opcode ==
            IROpcode::Subtract) {

            auto left =
                constants.find(
                    instruction.operand1
                );

            auto right =
                constants.find(
                    instruction.operand2
                );

            if (left != constants.end() &&
                right != constants.end()) {

                double result =
                    left->second -
                    right->second;

                instruction.opcode =
                    IROpcode::Constant;

                instruction.variable =
                    std::to_string(result);

                instruction.operand1 = "";
                instruction.operand2 = "";

                constants[instruction.result] =
                    result;
            }

            continue;
        }

        // Try to fold multiplication.
        if (instruction.opcode ==
            IROpcode::Multiply) {

            auto left =
                constants.find(
                    instruction.operand1
                );

            auto right =
                constants.find(
                    instruction.operand2
                );

            if (left != constants.end() &&
                right != constants.end()) {

                double result =
                    left->second *
                    right->second;

                instruction.opcode =
                    IROpcode::Constant;

                instruction.variable =
                    std::to_string(result);

                instruction.operand1 = "";
                instruction.operand2 = "";

                constants[instruction.result] =
                    result;
            }

            continue;
        }
    }
}