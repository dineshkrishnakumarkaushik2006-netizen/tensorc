#include "lexer.h"
#include "parser.h"
#include "semantic.h"
#include "tensor.h"
#include "shape.h"
#include "ir.h"
#include "ir_generator.h"
#include "constant_folding.h"
#include "operator_fusion.h"
#include "avx2_backend.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

int testsPassed = 0;
int testsFailed = 0;

void check(bool condition, const std::string& name) {

    if (condition) {
        std::cout << "[PASS] " << name << "\n";
        ++testsPassed;
    }
    else {
        std::cout << "[FAIL] " << name << "\n";
        ++testsFailed;
    }
}


// ------------------------------------------------------------
// Lexer tests
// ------------------------------------------------------------

void testLexer() {

    try {

        std::string source =
            "let A = [[1, 2], [3, 4]]\n"
            "let B = [[5, 6], [7, 8]]\n"
            "let C = A @ B\n"
            "print C\n";

        Lexer lexer(source);
        auto tokens = lexer.tokenize();

        check(
            !tokens.empty(),
            "Lexer produces tokens"
        );

        bool foundLet = false;
        bool foundAt = false;
        bool foundPrint = false;

        for (const auto& token : tokens) {

            if (token.type == TokenType::Let)
                foundLet = true;

            if (token.type == TokenType::At)
                foundAt = true;

            if (token.type == TokenType::Print)
                foundPrint = true;
        }

        check(
            foundLet,
            "Lexer recognizes let"
        );

        check(
            foundAt,
            "Lexer recognizes matrix multiplication"
        );

        check(
            foundPrint,
            "Lexer recognizes print"
        );

    }
    catch (...) {

        check(
            false,
            "Lexer test does not throw"
        );
    }
}


// ------------------------------------------------------------
// Parser tests
// ------------------------------------------------------------

void testParser() {

    try {

        std::string source =
            "let A = [[1, 2], [3, 4]]\n"
            "let B = [[5, 6], [7, 8]]\n"
            "let C = A @ B\n"
            "print C\n";

        Lexer lexer(source);
        auto tokens = lexer.tokenize();

        Parser parser(tokens);
        auto ast = parser.parse();

        check(
            ast.size() == 4,
            "Parser creates correct number of statements"
        );

        check(
            ast[0]->type == ASTNodeType::Assignment,
            "Parser recognizes assignment"
        );

        check(
            ast[2]->type == ASTNodeType::Assignment,
            "Parser recognizes expression assignment"
        );

        check(
            ast[3]->type == ASTNodeType::PrintStatement,
            "Parser recognizes print statement"
        );

    }
    catch (...) {

        check(
            false,
            "Parser test does not throw"
        );
    }
}


// ------------------------------------------------------------
// Semantic tests
// ------------------------------------------------------------

void testSemantic() {

    // Valid program
    try {

        std::string source =
            "let A = [[1, 2], [3, 4]]\n"
            "let B = [[5, 6], [7, 8]]\n"
            "let C = A @ B\n"
            "print C\n";

        Lexer lexer(source);
        auto tokens = lexer.tokenize();

        Parser parser(tokens);
        auto ast = parser.parse();

        SemanticAnalyzer semantic;
        semantic.analyze(ast);

        check(
            true,
            "Semantic analyzer accepts valid program"
        );

    }
    catch (...) {

        check(
            false,
            "Semantic analyzer accepts valid program"
        );
    }


    // Undefined variable
    try {

        std::string source =
            "print X\n";

        Lexer lexer(source);
        auto tokens = lexer.tokenize();

        Parser parser(tokens);
        auto ast = parser.parse();

        SemanticAnalyzer semantic;
        semantic.analyze(ast);

        check(
            false,
            "Semantic analyzer rejects undefined variable"
        );

    }
    catch (...) {

        check(
            true,
            "Semantic analyzer rejects undefined variable"
        );
    }


    // Shape mismatch
    try {

        std::string source =
            "let A = [[1, 2], [3, 4]]\n"
            "let B = [[1, 2, 3], [4, 5, 6]]\n"
            "let C = A + B\n";

        Lexer lexer(source);
        auto tokens = lexer.tokenize();

        Parser parser(tokens);
        auto ast = parser.parse();

        SemanticAnalyzer semantic;
        semantic.analyze(ast);

        check(
            false,
            "Semantic analyzer rejects shape mismatch"
        );

    }
    catch (...) {

        check(
            true,
            "Semantic analyzer rejects shape mismatch"
        );
    }


    // Invalid matrix multiplication
    try {

        std::string source =
            "let A = [[1, 2, 3], [4, 5, 6]]\n"
            "let B = [[1, 2], [3, 4]]\n"
            "let C = A @ B\n";

        Lexer lexer(source);
        auto tokens = lexer.tokenize();

        Parser parser(tokens);
        auto ast = parser.parse();

        SemanticAnalyzer semantic;
        semantic.analyze(ast);

        check(
            false,
            "Semantic analyzer rejects invalid matrix multiplication"
        );

    }
    catch (...) {

        check(
            true,
            "Semantic analyzer rejects invalid matrix multiplication"
        );
    }
}


// ------------------------------------------------------------
// Tensor tests
// ------------------------------------------------------------

void testTensor() {

    Tensor A =
        Tensor::fromMatrix({
            {1, 2},
            {3, 4}
        });

    Tensor B =
        Tensor::fromMatrix({
            {5, 6},
            {7, 8}
        });

    Tensor C =
        Tensor::matmul(A, B);

    check(
        C.rows() == 2 &&
        C.columns() == 2,
        "Tensor matrix multiplication shape"
    );

    check(
        C.get(0, 0) == 19 &&
        C.get(0, 1) == 22 &&
        C.get(1, 0) == 43 &&
        C.get(1, 1) == 50,
        "Tensor matrix multiplication result"
    );
}


// ------------------------------------------------------------
// Shape tests
// ------------------------------------------------------------

void testShape() {

    Shape A(2, 3);
    Shape B(3, 4);
    Shape C(2, 2);

    check(
        A.canMultiply(B),
        "Shape accepts valid matrix multiplication"
    );

    check(
        !A.canMultiply(C),
        "Shape rejects invalid matrix multiplication"
    );

    Shape result =
        A.multiply(B);

    check(
        result.rows() == 2 &&
        result.columns() == 4,
        "Shape produces correct multiplication result"
    );
}


// ------------------------------------------------------------
// IR tests
// ------------------------------------------------------------

void testIR() {

    std::string source =
        "let A = [[1, 2], [3, 4]]\n"
        "let B = [[5, 6], [7, 8]]\n"
        "let C = A @ B\n";

    Lexer lexer(source);
    auto tokens = lexer.tokenize();

    Parser parser(tokens);
    auto ast = parser.parse();

    IRGenerator generator;
    IRProgram program =
        generator.generate(ast);

    auto& instructions =
        program.getInstructions();

    bool foundMatmul = false;

    for (const auto& instruction :
         instructions) {

        if (instruction.opcode ==
            IROpcode::Matmul) {

            foundMatmul = true;
        }
    }

    check(
        foundMatmul,
        "IR contains MATMUL instruction"
    );
}


// ------------------------------------------------------------
// AVX2 backend test
// ------------------------------------------------------------

void testAVX2() {

    Tensor A =
        Tensor::fromMatrix({
            {1, 2},
            {3, 4}
        });

    Tensor B =
        Tensor::fromMatrix({
            {5, 6},
            {7, 8}
        });

    Tensor C =
        AVX2Backend::matmul(A, B);

    check(
        C.get(0, 0) == 19 &&
        C.get(0, 1) == 22 &&
        C.get(1, 0) == 43 &&
        C.get(1, 1) == 50,
        "AVX2 backend matrix multiplication"
    );
}


// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main() {

    std::cout
        << "TensorC Automated Test Suite\n\n";

    testLexer();
    testParser();
    testSemantic();
    testTensor();
    testShape();
    testIR();
    testAVX2();

    std::cout
        << "\n============================\n";

    std::cout
        << "Tests passed: "
        << testsPassed
        << "\n";

    std::cout
        << "Tests failed: "
        << testsFailed
        << "\n";

    std::cout
        << "============================\n";

    if (testsFailed == 0) {

        std::cout
            << "ALL TESTS PASSED\n";

        return 0;
    }

    std::cout
        << "SOME TESTS FAILED\n";

    return 1;
}