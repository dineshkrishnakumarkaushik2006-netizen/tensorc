#ifndef TENSORC_LEXER_H
#define TENSORC_LEXER_H

#include <string>
#include <vector>

enum class TokenType {
    Let,
    Print,

    Identifier,
    Number,

    Equal,
    Plus,
    Minus,
    Multiply,
    At,

    LeftParen,
    RightParen,

    LeftBracket,
    RightBracket,
    Comma,

    End
};

struct Token {
    TokenType type;
    std::string value;
};

class Lexer {
public:
    explicit Lexer(const std::string& source);

    std::vector<Token> tokenize();

private:
    std::string source;
    std::size_t position = 0;
};

#endif