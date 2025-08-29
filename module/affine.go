package module

import (
    "github.com/olimci/autograd"
    "github.com/olimci/autograd/tensor"
)

func Affine(i, o int) *AffineModule {
    return &AffineModule{
        W: autograd.Param(tensor.Rand[float32](o, i)),
        B: autograd.Param(tensor.Rand[float32](o, 1)),
    }
}

type AffineModule struct {
    W, B *autograd.Node
}

func (a *AffineModule) SetState(m map[string]*tensor.Tensor[float32]) {
    w, ok := m["W"]
    if !ok {
        panic("AffineModule.SetState: missing W")
    }
    b, ok := m["B"]
    if !ok {
        panic("AffineModule.SetState: missing B")
    }

    a.W = autograd.Param(w)
    a.B = autograd.Param(b)
}

func (a *AffineModule) GetState() map[string]*tensor.Tensor[float32] {
    return map[string]*tensor.Tensor[float32]{
        "W": a.W.Val,
        "B": a.B.Val,
    }
}

func (a *AffineModule) Params() []*autograd.Node {
    return []*autograd.Node{a.W, a.B}
}

func (a *AffineModule) Forward(x *autograd.Node) *autograd.Node {
    return autograd.Add(autograd.MatMul(a.W, x), a.B)
}

func (a *AffineModule) InitKaiming() *AffineModule {
    kaiming(a.W.Val)
    a.B.Val = tensor.ZerosLike(a.B.Val)
    return a
}

func (a *AffineModule) InitXavier() *AffineModule {
    xavier(a.W.Val)
    a.B.Val = tensor.ZerosLike(a.B.Val)
    return a
}

func (a *AffineModule) InitHe() *AffineModule {
    heNormal(a.W.Val)
    a.B.Val = tensor.ZerosLike(a.B.Val)
    return a
}
