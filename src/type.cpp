#include "type.h"

#include <string>

Type::Type(BaseType baseType)
    : baseType(baseType),
      tensor(false),
      shape(0, 0) {
}

Type::Type(
    BaseType baseType,
    const Shape& shape
)
    : baseType(baseType),
      tensor(true),
      shape(shape) {
}

bool Type::isTensor() const {
    return tensor;
}

BaseType Type::getBaseType() const {
    return baseType;
}

const Shape& Type::getShape() const {
    return shape;
}

std::string Type::toString() const {

    std::string result;

    switch (baseType) {

        case BaseType::I32:
            result = "i32";
            break;

        case BaseType::F32:
            result = "f32";
            break;

        case BaseType::F64:
            result = "f64";
            break;
    }

    if (tensor) {

        result += "[" +
                  std::to_string(shape.rows()) +
                  "x" +
                  std::to_string(shape.columns()) +
                  "]";
    }

    return result;
}