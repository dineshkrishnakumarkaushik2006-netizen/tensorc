#include "lexer.h"

#include <cctype>
#include <stdexcept>

Lexer::Lexer(const std::string& source)
    : source(source) {
}

std::vector<Token> Lexer::tokenize() {
    std::vector<Token> tokens;

    while (position < source.length()) {
        char current = source[position];

        // Ignore whitespace
        if (std::isspace(static_cast<unsigned char>(current))) {
            position++;
            continue;
        }

        // Identifiers and keywords
        if (std::isalpha(static_cast<unsigned char>(current))) {
            std::string word;

            while (position < source.length() &&
                   std::isalnum(static_cast<unsigned char>(source[position]))) {
                word += source[position];
                position++;
            }

            if (word == "let") {
                tokens.push_back({TokenType::Let, word});
            } else if (word == "print") {
                tokens.push_back({TokenType::Print, word});
            } else {
                tokens.push_back({TokenType::Identifier, word});
            }

            continue;
        }

        // Numbers
        if (std::isdigit(static_cast<unsigned char>(current))) {
            std::string number;

            while (position < source.length() &&
                   (std::isdigit(static_cast<unsigned char>(source[position])) ||
                    source[position] == '.')) {
                number += source[position];
                position++;
            }

            tokens.push_back({TokenType::Number, number});
            continue;
        }

        // Single-character tokens
        switch (current) {
            case '=':
                tokens.push_back({TokenType::Equal, "="});
                break;

            case '+':
                tokens.push_back({TokenType::Plus, "+"});
                break;

            case '-':
                tokens.push_back({TokenType::Minus, "-"});
                break;

            case '*':
                tokens.push_back({TokenType::Multiply, "*"});
                break;

            case '@':
                tokens.push_back({TokenType::At, "@"});
                break;

            case '(':
                tokens.push_back({TokenType::LeftParen, "("});
                break;

            case ')':
                tokens.push_back({TokenType::RightParen, ")"});
                break;

            case '[':
                tokens.push_back({TokenType::LeftBracket, "["});
                break;

            case ']':
                tokens.push_back({TokenType::RightBracket, "]"});
                break;

            case ',':
                tokens.push_back({TokenType::Comma, ","});
                break;

            default:
                throw std::runtime_error(
                    std::string("Unknown character: ") + current
                );
        }

        position++;
    }

    tokens.push_back({TokenType::End, ""});

    return tokens;
}