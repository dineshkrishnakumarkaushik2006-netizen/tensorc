#include "tensor.h"

#include <iostream>
#include <stdexcept>

Tensor::Tensor(
    std::size_t rows,
    std::size_t columns
)
    : rowCount(rows),
      columnCount(columns),
      data(rows * columns, 0.0) {
}

std::size_t Tensor::rows() const {
    return rowCount;
}

std::size_t Tensor::columns() const {
    return columnCount;
}

double Tensor::get(
    std::size_t row,
    std::size_t column
) const {

    if (row >= rowCount || column >= columnCount) {
        throw std::out_of_range(
            "Tensor index out of range"
        );
    }

    return data[row * columnCount + column];
}

void Tensor::set(
    std::size_t row,
    std::size_t column,
    double value
) {

    if (row >= rowCount || column >= columnCount) {
        throw std::out_of_range(
            "Tensor index out of range"
        );
    }

    data[row * columnCount + column] = value;
}

void Tensor::print() const {

    for (std::size_t i = 0; i < rowCount; ++i) {

        for (std::size_t j = 0; j < columnCount; ++j) {

            std::cout << get(i, j);

            if (j + 1 < columnCount) {
                std::cout << " ";
            }
        }

        std::cout << "\n";
    }
}

Tensor Tensor::fromMatrix(
    const std::vector<std::vector<double>>& values
) {
    if (values.empty()) {
        throw std::invalid_argument(
            "Tensor cannot be empty"
        );
    }

    std::size_t rows = values.size();
    std::size_t columns = values[0].size();

    Tensor result(rows, columns);

    for (std::size_t i = 0; i < rows; ++i) {

        if (values[i].size() != columns) {
            throw std::invalid_argument(
                "Tensor rows have different sizes"
            );
        }

        for (std::size_t j = 0; j < columns; ++j) {
            result.set(i, j, values[i][j]);
        }
    }

    return result;
}

Tensor Tensor::matmul(
    const Tensor& A,
    const Tensor& B
) {
    if (A.columns() != B.rows()) {
        throw std::invalid_argument(
            "Invalid dimensions for matrix multiplication"
        );
    }

    Tensor result(
        A.rows(),
        B.columns()
    );

    for (std::size_t i = 0; i < A.rows(); ++i) {

        for (std::size_t j = 0; j < B.columns(); ++j) {

            double sum = 0.0;

            for (std::size_t k = 0; k < A.columns(); ++k) {
                sum += A.get(i, k) * B.get(k, j);
            }

            result.set(i, j, sum);
        }
    }

    return result;
}