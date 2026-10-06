#ifndef TENSORC_SHAPE_H
#define TENSORC_SHAPE_H

#include <cstddef>

class Shape {
public:
    Shape(std::size_t rows, std::size_t columns);

    std::size_t rows() const;
    std::size_t columns() const;

    bool canMultiply(const Shape& other) const;
    Shape multiply(const Shape& other) const;

private:
    std::size_t rowCount;
    std::size_t columnCount;
};

#endif

