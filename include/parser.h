#ifndef TENSORC_PARSER_H
#define TENSORC_PARSER_H

#include "lexer.h"
#include "ast.h"

class Parser {
public:
    explicit Parser(const std::vector<Token>& tokens);

    std::vector<std::unique_ptr<ASTNode>> parse();

private:
    const std::vector<Token>& tokens;
    std::size_t position = 0;

    std::unique_ptr<ASTNode> parseStatement();
    std::unique_ptr<ASTNode> parseExpression();

    std::unique_ptr<ASTNode> parseAddition();
    std::unique_ptr<ASTNode> parseMultiplication();
    std::unique_ptr<ASTNode> parseMatmul();
    std::unique_ptr<ASTNode> parsePrimary();

    std::unique_ptr<ASTNode> parsePrintStatement();
};

#endif