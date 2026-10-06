#ifndef TENSORC_IR_H
#define TENSORC_IR_H

#include <string>
#include <vector>

enum class IROpcode {
    Constant,
    Load,
    Store,
    Matmul,
    Add,
    Multiply,
    Subtract,
    Relu,
    FusedMatmulAddRelu
};

struct IRInstruction {
    IROpcode opcode;

    std::string result;
    std::string operand1;
    std::string operand2;

    std::string variable;

    std::vector<std::vector<double>> tensorValue;
};

class IRProgram {
public:
    void addInstruction(
        const IRInstruction& instruction
    );

    void print() const;

    std::vector<IRInstruction>& getInstructions();

private:
    std::vector<IRInstruction> instructions;
};

#endif