package tensor

import "math/rand/v2"

func Fs[F Float](f F, shape ...int) *Tensor[F] {
    data := make([]F, size(shape))
    for i := range data {
        data[i] = f
    }
    return New(data, shape...)
}

func Ones[F Float](shape ...int) *Tensor[F] {
    return Fs[F](1, shape...)
}

func Zeros[F Float](shape ...int) *Tensor[F] {
    return New(make([]F, size(shape)), shape...)
}

func Rand[F Float](shape ...int) *Tensor[F] {
    return FromGen0[F](func() F {
        return F(rand.Float64())
    }, shape...)
}

func FsLike[F Float](f F, t *Tensor[F]) *Tensor[F] {
    return Fs(f, t.Shape...)
}

func OnesLike[F Float](t *Tensor[F]) *Tensor[F] {
    return FsLike(1, t)
}

func ZerosLike[F Float](t *Tensor[F]) *Tensor[F] {
    return New(make([]F, len(t.Data)), t.Shape...)
}

func RandLike[F Float](t *Tensor[F]) *Tensor[F] {
    return FromGen0[F](func() F {
        return F(rand.Float64())
    }, t.Shape...)
}

func FromGen0[F Float](gen func() F, shape ...int) *Tensor[F] {
    data := make([]F, size(shape))
    for i := range data {
        data[i] = gen()
    }
    return New(data, shape...)
}

func FromGen1[F Float](gen func(i int) F, shape ...int) *Tensor[F] {
    data := make([]F, size(shape))
    for i := range data {
        data[i] = gen(i)
    }
    return New(data, shape...)
}

func FromGen[F Float](gen func(i ...int) F, shape ...int) *Tensor[F] {
    out := Zeros[F](shape...)
    for i := out.IterND(); i.Done(); i.Next() {
        out.Data[i.Offset()] = gen(i.Index()...)
    }
    return out
}
