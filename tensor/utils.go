package tensor

import (
    "slices"

    "github.com/chewxy/math32"
)

func inf[F Float](sign int) F {
    switch any(*new(F)).(type) {
    case float64:
        return F(math32.Inf(sign))
    case float32:
        return F(math32.Inf(sign))
    default:
        panic("unsupported type")
    }
}

func makeStride(shape []int) []int {
    n := len(shape)
    stride := make([]int, n)
    acc := 1
    for i := n - 1; i >= 0; i-- {
        stride[i] = acc
        acc *= shape[i]
    }
    return stride
}

func size(shape []int) int {
    out := 1
    for _, s := range shape {
        out *= s
    }
    return out
}

func equalShapes[F Float](tensors ...*Tensor[F]) (shape []int, ok bool) {
    if len(tensors) == 0 {
        return nil, true
    }

    for _, t := range tensors {
        if !slices.Equal(tensors[0].Shape, t.Shape) {
            return nil, false
        }
    }

    return tensors[0].Shape, true
}

func dtype[F Float]() string {
    switch any(*new(F)).(type) {
    case float64:
        return "float64"
    case float32:
        return "float32"
    default:
        panic("unsupported type")
    }
}

func bytesPer[F Float]() int {
    switch any(*new(F)).(type) {
    case float64:
        return 8
    case float32:
        return 4
    default:
        panic("unsupported type")
    }
}
