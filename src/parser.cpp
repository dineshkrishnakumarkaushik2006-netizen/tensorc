#include "parser.h"

#include <stdexcept>

Parser::Parser(const std::vector<Token>& tokens)
    : tokens(tokens) {
}

std::vector<std::unique_ptr<ASTNode>> Parser::parse() {
    std::vector<std::unique_ptr<ASTNode>> nodes;

    while (tokens[position].type != TokenType::End) {
        nodes.push_back(parseStatement());
    }

    return nodes;
}

std::unique_ptr<ASTNode> Parser::parseStatement() {

    // let A = expression
    if (tokens[position].type == TokenType::Let) {
        position++;

        if (tokens[position].type != TokenType::Identifier) {
            throw std::runtime_error("Expected variable name");
        }

        std::string variableName = tokens[position].value;
        position++;

        if (tokens[position].type != TokenType::Equal) {
            throw std::runtime_error("Expected '='");
        }

        position++;

        auto expression = parseExpression();

        return std::make_unique<AssignmentNode>(
            variableName,
            std::move(expression)
        );
    }

    // C = expression
    if (tokens[position].type == TokenType::Identifier &&
        position + 1 < tokens.size() &&
        tokens[position + 1].type == TokenType::Equal) {

        std::string variableName = tokens[position].value;

        position += 2;

        auto expression = parseExpression();

        return std::make_unique<AssignmentNode>(
            variableName,
            std::move(expression)
        );
    }

    // print expression
    if (tokens[position].type == TokenType::Print) {
        return parsePrintStatement();
    }

    throw std::runtime_error(
        "Expected 'let', assignment, or 'print'"
    );
}

std::unique_ptr<ASTNode> Parser::parseExpression() {
    return parseAddition();
}

std::unique_ptr<ASTNode> Parser::parseAddition() {
    auto left = parseMultiplication();

    while (tokens[position].type == TokenType::Plus ||
           tokens[position].type == TokenType::Minus) {

        char operatorSymbol =
            tokens[position].type == TokenType::Plus
                ? '+'
                : '-';

        position++;

        auto right = parseMultiplication();

        left = std::make_unique<BinaryExpressionNode>(
            std::move(left),
            operatorSymbol,
            std::move(right)
        );
    }

    return left;
}

std::unique_ptr<ASTNode> Parser::parseMultiplication() {
    auto left = parseMatmul();

    while (tokens[position].type == TokenType::Multiply) {
        position++;

        auto right = parseMatmul();

        left = std::make_unique<BinaryExpressionNode>(
            std::move(left),
            '*',
            std::move(right)
        );
    }

    return left;
}

std::unique_ptr<ASTNode> Parser::parseMatmul() {
    auto left = parsePrimary();

    while (tokens[position].type == TokenType::At) {
        position++;

        auto right = parsePrimary();

        left = std::make_unique<BinaryExpressionNode>(
            std::move(left),
            '@',
            std::move(right)
        );
    }

    return left;
}

std::unique_ptr<ASTNode> Parser::parsePrimary() {

    if (tokens[position].type == TokenType::Identifier) {

    std::string name =
        tokens[position].value;

    position++;

    // Recognize function calls such as relu(D).
    if (tokens[position].type ==
        TokenType::LeftParen) {

        position++;

        auto argument =
            parseExpression();

        if (tokens[position].type !=
            TokenType::RightParen) {

            throw std::runtime_error(
                "Expected ')' after function argument"
            );
        }

        position++;

        if (name != "relu") {

            throw std::runtime_error(
                "Unknown function: " + name
            );
        }

        return std::make_unique<FunctionCallNode>(
            name,
            std::move(argument)
        );
    }

    return std::make_unique<IdentifierNode>(
        name
    );
}

    // Number
    if (tokens[position].type == TokenType::Number) {
        double value = std::stod(tokens[position].value);
        position++;

        return std::make_unique<NumberNode>(value);
    }

    // Parenthesized expression
    if (tokens[position].type == TokenType::LeftParen) {
        position++;

        auto expression = parseExpression();

        if (tokens[position].type != TokenType::RightParen) {
            throw std::runtime_error("Expected ')'");
        }

        position++;

        return expression;
    }

    // Tensor literal
    if (tokens[position].type == TokenType::LeftBracket) {
        position++;

        std::vector<std::vector<double>> values;

        if (tokens[position].type != TokenType::LeftBracket) {
            throw std::runtime_error(
                "Expected '[' at beginning of tensor row"
            );
        }

        while (true) {
            position++;

            std::vector<double> row;

            while (tokens[position].type == TokenType::Number) {
                row.push_back(
                    std::stod(tokens[position].value)
                );

                position++;

                if (tokens[position].type == TokenType::Comma) {
                    position++;
                } else {
                    break;
                }
            }

            if (row.empty()) {
                throw std::runtime_error(
                    "Expected number inside tensor"
                );
            }

            if (tokens[position].type != TokenType::RightBracket) {
                throw std::runtime_error(
                    "Expected ']' after tensor row"
                );
            }

            position++;

            values.push_back(row);

            if (tokens[position].type == TokenType::Comma) {
                position++;

                if (tokens[position].type != TokenType::LeftBracket) {
                    throw std::runtime_error(
                        "Expected '[' for next tensor row"
                    );
                }

                continue;
            }

            break;
        }

        if (tokens[position].type != TokenType::RightBracket) {
            throw std::runtime_error(
                "Expected ']' after tensor"
            );
        }

        position++;

        // Make sure every row has the same number of elements.
        std::size_t columnCount = values[0].size();

        for (const auto& row : values) {
            if (row.size() != columnCount) {
                throw std::runtime_error(
                    "Tensor rows must have equal length"
                );
            }
        }

        return std::make_unique<TensorLiteralNode>(values);
    }

    throw std::runtime_error(
        "Expected identifier, number, tensor, or '('"
    );
}

std::unique_ptr<ASTNode> Parser::parsePrintStatement() {
    position++;

    auto expression = parseExpression();

    return std::make_unique<PrintStatementNode>(
        std::move(expression)
    );
}