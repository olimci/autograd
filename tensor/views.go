package tensor

func (t *Tensor[F]) Reshape(shape ...int) *Tensor[F] {
    if size(shape) != size(t.Shape) {
        panic("Reshape: new shape does not match tensor size")
    }

    out := make([]F, size(shape))

    for i := t.IterStride(); i.Done(); i.Next() {
        out[i.Count()] = t.Data[i.Offset()]
    }

    return New(out, shape...)
}

func (t *Tensor[F]) Flatten() *Tensor[F] {
    return t.Reshape(size(t.Shape), 1)
}

func (t *Tensor[F]) Permute(axes ...int) *Tensor[F] {
    if len(axes) != len(t.Shape) {
        panic("Permute: number of axes does not match tensor rank")
    }

    newShape := make([]int, len(axes))
    newStride := make([]int, len(axes))
    for i, ax := range axes {
        if ax < 0 || ax >= len(t.Shape) {
            panic("Permute: invalid axis")
        }
        newShape[i] = t.Shape[ax]
        newStride[i] = t.Stride[ax]
    }

    return &Tensor[F]{
        Data:   t.Data,
        Shape:  newShape,
        Stride: newStride,
    }
}

func (t *Tensor[F]) T() *Tensor[F] {
    return t.Permute(1, 0)
}

func (t *Tensor[F]) Pad(pads [][2]int, with F) *Tensor[F] {
    if len(pads) != len(t.Shape) {
        panic("Pad: pads must match rank")
    }

    newShape := make([]int, len(t.Shape))
    for i := range t.Shape {
        newShape[i] = pads[i][0] + t.Shape[i] + pads[i][1]
    }

    out := Fs(with, newShape...)

    for it := t.IterStride(); it.Done(); it.Next() {
        offsIn := it.Offset()
        idx := it.Index()
        offsOut := 0
        for ax, v := range idx {
            offsOut += (v + pads[ax][0]) * out.Stride[ax]
        }
        out.Data[offsOut] = t.Data[offsIn]
    }

    return out
}

func (t *Tensor[F]) Pad2D(u, d, l, r int, with F) *Tensor[F] {
    if len(t.Shape) != 2 {
        panic("Pad2D: tensor must be 2D")
    }

    return t.Pad([][2]int{
        {u, r},
        {d, l},
    }, with)
}

func (t *Tensor[F]) ReverseAxes(axes ...int) *Tensor[F] {
    r := len(t.Shape)
    mask := make([]bool, r)
    for _, ax := range axes {
        if ax < 0 {
            ax += r
        }
        if ax < 0 || ax >= r {
            panic("ReverseAxes: axis out of range")
        }
        mask[ax] = true
    }

    out := Zeros[F](append([]int(nil), t.Shape...)...)
    for i := t.IterStride(); i.Done(); i.Next() {
        inOff := i.Offset()
        idx := i.Index()
        outOff := 0
        for d, i := range idx {
            v := i
            if mask[d] {
                v = t.Shape[d] - 1 - i
            }
            outOff += v * out.Stride[d]
        }
        out.Data[outOff] = t.Data[inOff]
    }
    return out
}
