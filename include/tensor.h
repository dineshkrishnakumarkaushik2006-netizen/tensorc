#ifndef TENSORC_TENSOR_H
#define TENSORC_TENSOR_H

#include <cstddef>
#include <vector>

class Tensor {
public:
    Tensor(std::size_t rows, std::size_t columns);

    std::size_t rows() const;
    std::size_t columns() const;

    double get(std::size_t row, std::size_t column) const;
    void set(std::size_t row, std::size_t column, double value);

    void print() const;

    static Tensor fromMatrix(
        const std::vector<std::vector<double>>& values
    );

    static Tensor matmul(
        const Tensor& A,
        const Tensor& B
    );

private:
    std::size_t rowCount;
    std::size_t columnCount;

    std::vector<double> data;
};

#endif