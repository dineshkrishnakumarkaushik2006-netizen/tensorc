#include "operator_fusion.h"

#include <string>
#include <vector>

void OperatorFusion::run(IRProgram& program) {

    auto& instructions = program.getInstructions();

    std::vector<IRInstruction> optimized;

    std::size_t i = 0;

    while (i < instructions.size()) {

        // ------------------------------------------------------------
        // Look for this pattern:
        //
        // %5 = matmul %3, %4
        // store %5, C
        // %6 = load C
        // %7 = load bias
        // %8 = add %6, %7
        // store %8, D
        // %9 = load D
        // %10 = relu %9
        //
        // This represents:
        //
        // D = relu(C + bias)
        // C = A @ B
        //
        // Therefore:
        //
        // E = relu((A @ B) + bias)
        //
        // can become:
        //
        // E = fused_matmul_add_relu(A, B, bias)
        // ------------------------------------------------------------

        if (i + 7 < instructions.size() &&
            instructions[i].opcode ==
                IROpcode::Matmul &&

            instructions[i + 1].opcode ==
                IROpcode::Store &&

            instructions[i + 2].opcode ==
                IROpcode::Load &&

            instructions[i + 3].opcode ==
                IROpcode::Load &&

            instructions[i + 4].opcode ==
                IROpcode::Add &&

            instructions[i + 5].opcode ==
                IROpcode::Store &&

            instructions[i + 6].opcode ==
                IROpcode::Load &&

            instructions[i + 7].opcode ==
                IROpcode::Relu) {

            const auto& matmul =
                instructions[i];

            const auto& storeC =
                instructions[i + 1];

            const auto& loadC =
                instructions[i + 2];

            const auto& loadBias =
                instructions[i + 3];

            const auto& add =
                instructions[i + 4];

            const auto& storeD =
                instructions[i + 5];

            const auto& loadD =
                instructions[i + 6];

            const auto& relu =
                instructions[i + 7];

            // --------------------------------------------------------
            // Verify that:
            //
            // store %matmulResult, C
            // load C
            //
            // are connected.
            // --------------------------------------------------------

            bool matmulStoreMatches =
                storeC.result ==
                matmul.result;

            bool loadCMatchesStore =
                loadC.variable ==
                storeC.variable;

            bool loadCResultMatchesAdd =
                add.operand1 ==
                loadC.result ||
                add.operand2 ==
                loadC.result;

            bool loadBiasIsOtherAddOperand =
                add.operand1 ==
                    loadBias.result ||
                add.operand2 ==
                    loadBias.result;

            bool addStoreMatches =
                storeD.result ==
                add.result;

            bool loadDMatchesStore =
                loadD.variable ==
                storeD.variable;

            bool reluMatchesLoadD =
                relu.operand1 ==
                loadD.result;

            if (matmulStoreMatches &&
                loadCMatchesStore &&
                loadCResultMatchesAdd &&
                loadBiasIsOtherAddOperand &&
                addStoreMatches &&
                loadDMatchesStore &&
                reluMatchesLoadD) {

                // ----------------------------------------------------
                // Determine which ADD operand is the bias.
                // ----------------------------------------------------

                std::string biasVariable =
                    loadBias.variable;

                // ----------------------------------------------------
                // Create fused operation.
                //
                // %10 = fused_matmul_add_relu %3, %4, bias
                // ----------------------------------------------------

                IRInstruction fused;

                fused.opcode =
                    IROpcode::FusedMatmulAddRelu;

                fused.result =
                    relu.result;

                fused.operand1 =
                    matmul.operand1;

                fused.operand2 =
                    matmul.operand2;

                fused.variable =
                    biasVariable;

                optimized.push_back(
                    fused
                );

                // Skip the complete original chain.
                i += 8;

                continue;
            }
        }

        // ------------------------------------------------------------
        // No fusion.
        // Keep the original instruction.
        // ------------------------------------------------------------

        optimized.push_back(
            instructions[i]
        );

        ++i;
    }

    instructions =
        std::move(optimized);
}