#include "lexer.h"
#include "parser.h"
#include "semantic.h"

#include <iostream>
#include <string>

void testProgram(
    const std::string& name,
    const std::string& source
) {
    std::cout << "\n--- " << name << " ---\n";

    try {

        Lexer lexer(source);
        auto tokens = lexer.tokenize();

        Parser parser(tokens);
        auto ast = parser.parse();

        SemanticAnalyzer semanticAnalyzer;
        semanticAnalyzer.analyze(ast);

        std::cout << "No errors detected.\n";

    } catch (const std::exception& error) {

        std::cout << error.what() << "\n";
    }
}

int main() {

    std::cout << "TensorC Compiler Diagnostics Test\n";

    testProgram(
        "Undefined variable",
        "print X\n"
    );

    testProgram(
        "Shape mismatch",
        "let A = [[1, 2], [3, 4]]\n"
        "let B = [[1, 2, 3], [4, 5, 6]]\n"
        "let C = A + B\n"
    );

    testProgram(
    "Invalid matrix multiplication",
    "let A = [[1, 2, 3], [4, 5, 6]]\n"
    "let B = [[1, 2], [3, 4]]\n"
    "let C = A @ B\n"
);

    testProgram(
        "Invalid ReLU",
        "let A = 5\n"
        "let B = relu(A)\n"
    );

    testProgram(
        "Duplicate variable",
        "let A = [[1, 2], [3, 4]]\n"
        "let A = [[5, 6], [7, 8]]\n"
    );

    testProgram(
        "Valid program",
        "let A = [[1, 2], [3, 4]]\n"
        "let B = [[5, 6], [7, 8]]\n"
        "let C = A @ B\n"
        "print C\n"
    );

    return 0;
}