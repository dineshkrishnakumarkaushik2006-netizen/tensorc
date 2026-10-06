#ifndef TENSORC_TYPE_H
#define TENSORC_TYPE_H

#include "shape.h"

#include <string>

enum class BaseType {
    I32,
    F32,
    F64
};

class Type {
public:
    Type(BaseType baseType);

    Type(BaseType baseType, const Shape& shape);

    bool isTensor() const;

    BaseType getBaseType() const;

    const Shape& getShape() const;

    std::string toString() const;

private:
    BaseType baseType;
    bool tensor;
    Shape shape;
};

#endif