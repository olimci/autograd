package module

import (
    "github.com/olimci/autograd"
    "github.com/olimci/autograd/tensor"
)

func Conv2D(
    cin, cout,
    kh, kw,
    sH, sW,
    pH, pW int,
) *Conv2DModule {
    w := autograd.Param(tensor.Rand[float32](kh, kw, cin, cout))
    b := autograd.Param(tensor.Rand[float32](cout))

    return &Conv2DModule{
        W:       w,
        B:       b,
        StrideH: sH,
        StrideW: sW,
        PadH:    pH,
        PadW:    pW,
    }
}

type Conv2DModule struct {
    W       *autograd.Node
    B       *autograd.Node
    StrideH int
    StrideW int
    PadH    int
    PadW    int
}

func (c *Conv2DModule) SetState(m map[string]*tensor.Tensor[float32]) {
    w, ok := m["W"]
    if !ok {
        panic("Conv2DModule.SetState: missing W")
    }
    b, ok := m["B"]
    if !ok {
        panic("Conv2DModule.SetState: missing B")
    }

    c.W = autograd.Param(w)
    c.B = autograd.Param(b)
}

func (c *Conv2DModule) GetState() map[string]*tensor.Tensor[float32] {
    return map[string]*tensor.Tensor[float32]{
        "W": c.W.Val,
        "B": c.B.Val,
    }
}

func (c *Conv2DModule) Params() []*autograd.Node {
    if c.B != nil {
        return []*autograd.Node{c.W, c.B}
    }
    return []*autograd.Node{c.W}
}

func (c *Conv2DModule) Forward(x *autograd.Node) *autograd.Node {
    return autograd.Conv(x, c.W, c.B, c.StrideH, c.StrideW, c.PadH, c.PadW)
}

func (c *Conv2DModule) InitKaiming() *Conv2DModule {
    kaiming(c.W.Val)
    c.B.Val = tensor.ZerosLike(c.B.Val)
    return c
}

func (c *Conv2DModule) InitXavier() *Conv2DModule {
    xavier(c.W.Val)
    c.B.Val = tensor.ZerosLike(c.B.Val)
    return c
}

func (c *Conv2DModule) InitHe() *Conv2DModule {
    heNormal(c.W.Val)
    c.B.Val = tensor.ZerosLike(c.B.Val)
    return c
}
