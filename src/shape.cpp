#include "shape.h"

#include <stdexcept>

Shape::Shape(std::size_t rows, std::size_t columns)
    : rowCount(rows),
      columnCount(columns) {
}

std::size_t Shape::rows() const {
    return rowCount;
}

std::size_t Shape::columns() const {
    return columnCount;
}

bool Shape::canMultiply(const Shape& other) const {
    return columnCount == other.rowCount;
}

Shape Shape::multiply(const Shape& other) const {
    if (!canMultiply(other)) {
        throw std::invalid_argument(
            "Invalid shapes for matrix multiplication"
        );
    }

    return Shape(rowCount, other.columnCount);
}