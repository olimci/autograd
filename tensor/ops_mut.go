package tensor

import (
    "slices"
)

func (t *Tensor[F]) Apply(fn func(F) F) *Tensor[F] {
    for i, f := range t.Data {
        t.Data[i] = fn(f)
    }

    return t
}

func (t *Tensor[F]) Apply2(s *Tensor[F], fn func(F, F) F) *Tensor[F] {
    if !slices.Equal(t.Shape, s.Shape) {
        panic("Tensor.Apply2: shapes are not equal")
    }

    for i := NewIterMulti(t, s); i.Done(); i.Next() {
        offs := i.Offsets()
        t.Data[offs[0]] = fn(t.Data[offs[0]], s.Data[offs[1]])
    }

    return t
}

func (t *Tensor[F]) Neg() *Tensor[F] {
    for i := range t.Data {
        t.Data[i] = -t.Data[i]
    }
    return t
}

func (t *Tensor[F]) Add(tensors ...*Tensor[F]) *Tensor[F] {
    shape, ok := equalShapes(tensors...)
    if !ok {
        panic("Tensor.Add: shapes are not equal")
    }

    if shape == nil {
        return t
    }

    if !slices.Equal(t.Shape, shape) {
        panic("Tensor.Add: receiver shape does not match expected shape of result")
    }

    for i := newIterMultiWith(t, tensors...); i.Done(); i.Next() {
        offs := i.Offsets()
        for j, s := range tensors {
            t.Data[offs[0]] += s.Data[offs[j+1]]
        }
    }

    return t
}

func (t *Tensor[F]) Mul(tensors ...*Tensor[F]) *Tensor[F] {
    shape, ok := equalShapes(tensors...)
    if !ok {
        panic("Tensor.Mul: shapes are not equal")
    }

    if shape == nil {
        return t
    }

    if !slices.Equal(t.Shape, shape) {
        panic("Tensor.Mul: receiver shape does not match expected shape of result")
    }

    for i := newIterMultiWith(t, tensors...); i.Done(); i.Next() {
        offs := i.Offsets()
        for j, s := range tensors {
            t.Data[offs[0]] *= s.Data[offs[j+1]]
        }
    }

    return t
}

func (t *Tensor[F]) Sub(s *Tensor[F]) *Tensor[F] {
    if !slices.Equal(t.Shape, s.Shape) {
        panic("Tensor.Sub: shapes are not equal")
    }

    for i := NewIterMulti(t, s); i.Done(); i.Next() {
        offs := i.Offsets()
        t.Data[offs[0]] -= s.Data[offs[1]]
    }

    return t
}

func (t *Tensor[F]) Div(s *Tensor[F]) *Tensor[F] {
    if !slices.Equal(t.Shape, s.Shape) {
        panic("Tensor.Div: shapes are not equal")
    }

    for i := NewIterMulti(t, s); i.Done(); i.Next() {
        offs := i.Offsets()
        t.Data[offs[0]] /= s.Data[offs[1]]
    }

    return t
}

func (t *Tensor[F]) AddS(f F) *Tensor[F] {
    for i := range t.Data {
        t.Data[i] += f
    }

    return t
}

func (t *Tensor[F]) MulS(f F) *Tensor[F] {
    for i := range t.Data {
        t.Data[i] *= f
    }

    return t
}

func (t *Tensor[F]) SubS(f F) *Tensor[F] {
    for i := range t.Data {
        t.Data[i] -= f
    }

    return t
}

func (t *Tensor[F]) DivS(f F) *Tensor[F] {
    for i := range t.Data {
        t.Data[i] /= f
    }

    return t
}

func (t *Tensor[F]) MaskLE(f F) *Tensor[F] {
    for i := range t.Data {
        if t.Data[i] <= f {
            t.Data[i] = 0
        } else {
            t.Data[i] = 1
        }
    }

    return t
}

func (t *Tensor[F]) MaskGE(f F) *Tensor[F] {
    for i := range t.Data {
        if t.Data[i] >= f {
            t.Data[i] = 0
        } else {
            t.Data[i] = 1
        }
    }

    return t
}

func (t *Tensor[F]) MatMul(a, b *Tensor[F]) *Tensor[F] {
    if len(a.Shape) != 2 || len(b.Shape) != 2 {
        panic("Tensor.MatMul: inputs must be 2D")
    }

    m, k1 := a.Shape[0], a.Shape[1]
    k2, n := b.Shape[0], b.Shape[1]
    if k1 != k2 {
        panic("Tensor.MatMul: inner dimensions do not match")
    }
    if !slices.Equal(t.Shape, []int{m, n}) {
        panic("Tensor.MatMul: receiver shape does not match [m,n]")
    }

    clear(t.Data)

    aRowStride, aColStride := a.Stride[0], a.Stride[1]
    bRowStride, bColStride := b.Stride[0], b.Stride[1]
    tRowStride, tColStride := t.Stride[0], t.Stride[1]

    for i := 0; i < m; i++ {
        for j := 0; j < n; j++ {
            sum := F(0)
            for k := 0; k < k1; k++ {
                ai := i*aRowStride + k*aColStride
                bi := k*bRowStride + j*bColStride
                sum += a.Data[ai] * b.Data[bi]
            }
            t.Data[i*tRowStride+j*tColStride] = sum
        }
    }

    return t
}
