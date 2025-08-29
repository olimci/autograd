package module

import (
    "github.com/chewxy/math32"
    "github.com/olimci/autograd"
    "github.com/olimci/autograd/tensor"
)

func Activation(
    f func(x float32) float32,
    g func(x, dy float32) float32,
) Func {
    return func(n *autograd.Node) *autograd.Node {
        val := tensor.Apply(n.Val, f)
        out := &autograd.Node{
            Val:       val,
            WantsGrad: n.WantsGrad,
        }

        out.AddEdge(n, func(dy *tensor.Tensor[float32]) {
            n.Grad.Add(tensor.Apply2(n.Val, dy, g))
        })

        return out
    }
}

func _ReLU(x float32) float32 {
    if x >= 0 {
        return x
    }
    return 0
}

func _ReLUGrad(x, dy float32) float32 {
    if x >= 0 {
        return dy
    }
    return 0
}

func _Tanh(x float32) float32 {
    return math32.Tanh(x)
}

func _TanhGrad(x, dy float32) float32 {
    return dy * (1 - math32.Tanh(x)*math32.Tanh(x))
}

func _Sigmoid(x float32) float32 {
    return 1 / (1 + math32.Exp(-x))
}

func _SigmoidGrad(x, dy float32) float32 {
    return dy * _Sigmoid(x) * (1 - _Sigmoid(x))
}

var ReLU = Activation(_ReLU, _ReLUGrad)

var Tanh = Activation(_Tanh, _TanhGrad)

var Sigmoid = Activation(_Sigmoid, _SigmoidGrad)

func LeakyReLU(alpha float32) Func {
    _LeakyReLU := func(x float32) float32 {
        if x >= 0 {
            return x
        }
        return x * alpha
    }
    _LeakyReLUGrad := func(x, dy float32) float32 {
        if x >= 0 {
            return dy
        }

        return dy * alpha
    }

    return Activation(_LeakyReLU, _LeakyReLUGrad)
}
