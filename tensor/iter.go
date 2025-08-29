package tensor

import "slices"

type IterND struct {
    shape  []int
    stride []int
    index  []int
    offset int
    total  int
    count  int
}

func newIterND(shape, stride []int) *IterND {
    return &IterND{
        shape:  append([]int(nil), shape...),
        stride: append([]int(nil), stride...),
        index:  make([]int, len(shape)),
        total:  size(shape),
    }
}

func (it *IterND) Done() bool {
    return it.count < it.total
}

func (it *IterND) Next() {
    if !it.Done() {
        return
    }
    n := len(it.shape)
    for dim := n - 1; dim >= 0; dim-- {
        it.index[dim]++
        it.offset += it.stride[dim]
        if it.index[dim] < it.shape[dim] {
            break
        }

        it.offset -= it.index[dim] * it.stride[dim]
        it.index[dim] = 0
    }
    it.count++
}

func (it *IterND) Offset() int {
    return it.offset
}

func (it *IterND) Index() []int {
    return it.index
}

type IterStride struct {
    shape  []int
    stride []int

    index  []int
    offset int
    total  int
    count  int
}

func newIterStride(shape, stride []int) *IterStride {
    total := 1
    for _, d := range shape {
        total *= d
    }
    return &IterStride{
        shape:  append([]int(nil), shape...),
        stride: append([]int(nil), stride...),
        index:  make([]int, len(shape)),
        total:  total,
    }
}

func (it *IterStride) Done() bool {
    return it.count < it.total
}

func (it *IterStride) Next() {
    if !it.Done() {
        return
    }
    n := len(it.shape)
    for dim := n - 1; dim >= 0; dim-- {
        it.index[dim]++
        it.offset += it.stride[dim]
        if it.index[dim] < it.shape[dim] {
            break
        }

        it.offset -= it.index[dim] * it.stride[dim]
        it.index[dim] = 0
    }
    it.count++
}

func (it *IterStride) Offset() int {
    return it.offset
}

func (it *IterStride) Index() []int {
    return it.index
}

func (it *IterStride) Count() int {
    return it.count
}

type IterMulti struct {
    shape   []int
    strides [][]int
    offsets []int
    index   []int
    total   int
    count   int
}

func newIterMultiWith[F Float](tensor *Tensor[F], tensors ...*Tensor[F]) *IterMulti {
    args := append([]*Tensor[F]{tensor}, tensors...)
    return NewIterMulti(args...)
}

func NewIterMulti[F Float](tensors ...*Tensor[F]) *IterMulti {
    if len(tensors) == 0 {
        panic("NewIterMulti: no tensors")
    }

    strides := make([][]int, len(tensors))

    for i, t := range tensors {
        if !slices.Equal(tensors[0].Shape, t.Shape) {
            panic("NewIterMulti: different shapes")
        }

        strides[i] = slices.Clone(t.Stride)
    }

    return newIterMulti(tensors[0].Shape, strides)
}

func newIterMulti(shape []int, strides [][]int) *IterMulti {
    total := 1
    for _, d := range shape {
        total *= d
    }
    return &IterMulti{
        shape:   append([]int(nil), shape...),
        strides: strides,
        offsets: make([]int, len(strides)),
        index:   make([]int, len(shape)),
        total:   total,
    }
}

func (it *IterMulti) Done() bool { return it.count < it.total }

func (it *IterMulti) Next() {
    if !it.Done() {
        return
    }
    n := len(it.shape)
    for dim := n - 1; dim >= 0; dim-- {
        it.index[dim]++
        for t := range it.strides {
            it.offsets[t] += it.strides[t][dim]
        }
        if it.index[dim] < it.shape[dim] {
            break
        }

        for t := range it.strides {
            it.offsets[t] -= it.index[dim] * it.strides[t][dim]
        }
        it.index[dim] = 0
    }
    it.count++
}

func (it *IterMulti) Offsets() []int { return it.offsets }

func (it *IterMulti) Index() []int { return it.index }
