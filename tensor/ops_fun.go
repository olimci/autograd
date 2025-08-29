package tensor

import (
    "slices"
)

func Apply[F Float](t *Tensor[F], fn func(F) F) *Tensor[F] {
    return t.Clone().Apply(fn)
}

func Apply2[F Float](a, b *Tensor[F], fn func(F, F) F) *Tensor[F] {
    if !slices.Equal(a.Shape, b.Shape) {
        panic("Apply2: shapes are not equal")
    }

    return a.Clone().Apply2(b, fn)
}

func Neg[F Float](t *Tensor[F]) *Tensor[F] {
    return t.Clone().Neg()
}

func Add[F Float](tensors ...*Tensor[F]) *Tensor[F] {
    if len(tensors) == 0 {
        panic("Add: no tensors")
    }

    shape, ok := equalShapes(tensors...)
    if !ok {
        panic("Add: shapes are not equal")
    }

    return Zeros[F](shape...).Add(tensors...)
}

func Mul[F Float](tensors ...*Tensor[F]) *Tensor[F] {
    if len(tensors) == 0 {
        panic("Mul: no tensors")
    }

    shape, ok := equalShapes(tensors...)
    if !ok {
        panic("Mul: shapes are not equal")
    }

    return Ones[F](shape...).Mul(tensors...)
}

func Sub[F Float](a, b *Tensor[F]) *Tensor[F] {
    if !slices.Equal(a.Shape, b.Shape) {
        panic("Sub: shapes are not equal")
    }

    return a.Clone().Sub(b)
}

func Div[F Float](a, b *Tensor[F]) *Tensor[F] {
    if !slices.Equal(a.Shape, b.Shape) {
        panic("Div: shapes are not equal")
    }

    return a.Clone().Div(b)
}

func AddS[F Float](t *Tensor[F], f F) *Tensor[F] {
    return t.Clone().AddS(f)
}

func MulS[F Float](t *Tensor[F], f F) *Tensor[F] {
    return t.Clone().MulS(f)
}

func SubS[F Float](t *Tensor[F], f F) *Tensor[F] {
    return t.Clone().SubS(f)
}

func DivS[F Float](t *Tensor[F], f F) *Tensor[F] {
    return t.Clone().DivS(f)
}

func MatMul[F Float](a, b *Tensor[F]) *Tensor[F] {
    if len(a.Shape) != 2 || len(b.Shape) != 2 {
        panic("MatMul: inputs must be 2D")
    }

    m, k1 := a.Shape[0], a.Shape[1]
    k2, n := b.Shape[0], b.Shape[1]
    if k1 != k2 {
        panic("MatMul: inner dimensions do not match")
    }

    return Zeros[F](m, n).MatMul(a, b)
}
