package tensor

func (t *Tensor[F]) Sum() F {
    var out F

    for i := t.IterStride(); i.Done(); i.Next() {
        out += t.Data[i.Offset()]
    }

    return out
}

func (t *Tensor[F]) Prod() F {
    var out F

    for i := t.IterStride(); i.Done(); i.Next() {
        out *= t.Data[i.Offset()]
    }

    return out
}

func (t *Tensor[F]) Mean() F {
    return t.Sum() / F(t.Size())
}

func (t *Tensor[F]) Var() F {
    mean := t.Mean()
    var out F

    for i := t.IterStride(); i.Done(); i.Next() {
        out += (t.Data[i.Offset()] - mean) * (t.Data[i.Offset()] - mean)
    }

    return out / F(t.Size())
}

func (t *Tensor[F]) Max() F {
    var out F
    for i := t.IterStride(); i.Done(); i.Next() {
        if t.Data[i.Offset()] > out {
            out = t.Data[i.Offset()]
        }
    }

    return out
}

func (t *Tensor[F]) Min() F {
    var out F
    for i := t.IterStride(); i.Done(); i.Next() {
        if t.Data[i.Offset()] < out {
            out = t.Data[i.Offset()]
        }
    }

    return out
}

func (t *Tensor[F]) ArgMax() (F, []int) {
    var out = inf[F](-1)
    var outIdx []int
    for i := t.IterStride(); i.Done(); i.Next() {
        if t.Data[i.Offset()] > out {
            out = t.Data[i.Offset()]
            outIdx = i.Index()
        }
    }

    return out, outIdx
}

func (t *Tensor[F]) ArgMin() (F, []int) {
    var out = inf[F](1)
    var outIdx []int
    for i := t.IterStride(); i.Done(); i.Next() {
        if t.Data[i.Offset()] < out {
            out = t.Data[i.Offset()]
            outIdx = i.Index()
        }
    }
    return out, outIdx
}

func (t *Tensor[F]) SumAxes(axes ...int) *Tensor[F] {
    if len(axes) == 0 {

        var sum F
        for _, v := range t.Data {
            sum += v
        }
        return &Tensor[F]{
            Data:   []F{sum},
            Shape:  []int{},
            Stride: []int{},
        }
    }

    r := len(t.Shape)
    mask := make([]bool, r)
    for _, ax := range axes {
        if ax < 0 {
            ax += r
        }
        if ax < 0 || ax >= r {
            panic("SumAlongAxes: axis out of range")
        }
        mask[ax] = true
    }

    outShape := make([]int, 0, r)
    mapInToOut := make([]int, r)
    for i := 0; i < r; i++ {
        if mask[i] {
            mapInToOut[i] = -1
        } else {
            mapInToOut[i] = len(outShape)
            outShape = append(outShape, t.Shape[i])
        }
    }
    if len(outShape) == 0 {
        outShape = []int{}
    }

    out := Zeros[F](outShape...)
    outStride := out.Stride

    for i := t.IterStride(); i.Done(); i.Next() {
        inOff := i.Offset()
        idx := i.Index()

        outOff := 0
        for dim, iv := range idx {
            j := mapInToOut[dim]
            if j >= 0 {
                outOff += iv * outStride[j]
            }
        }
        out.Data[outOff] += t.Data[inOff]
    }

    return out
}
