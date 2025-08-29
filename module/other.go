package module

import (
    "fmt"
    "strings"

    "github.com/olimci/autograd"
    "github.com/olimci/autograd/tensor"
)

var Softmax Func = func(logits *autograd.Node) *autograd.Node {
    exp := autograd.Exp(autograd.Sub(
        logits,
        autograd.FillLike(autograd.Max(logits), logits),
    ))
    dist := autograd.Div(
        exp,
        autograd.FillLike(autograd.Sum(exp), exp),
    )

    return dist
}

func Dropout(p float32, eval *bool) Func {
    return func(x *autograd.Node) *autograd.Node {
        if *eval {
            return x
        }

        mask := autograd.Const(tensor.RandLike(x.Val).MaskLE(p).MulS(1 - p))
        return autograd.Mul(x, mask)
    }
}

var Flatten Func = func(x *autograd.Node) *autograd.Node {
    val := x.Val.Flatten()
    out := autograd.MakeResult(val, x)

    out.AddEdge(x, func(dy *tensor.Tensor[float32]) {

        g := tensor.ZerosLike(x.Grad)

        for i := x.Grad.IterStride(); i.Done(); i.Next() {
            g.Data[i.Offset()] = dy.Data[i.Count()]
        }

        x.Grad.Add(g)
    })

    return out
}

func Branch(cond *bool, _true, _false Module) *BranchModule {
    return &BranchModule{
        When:  cond,
        True:  _true,
        False: _false,
    }
}

func DoWhen(when *bool, what Module) *BranchModule {
    return &BranchModule{
        When: when,
        True: what,
    }
}

func SkipWhen(when *bool, what Module) *BranchModule {
    return &BranchModule{
        When:  when,
        False: what,
    }
}

type BranchModule struct {
    When  *bool
    True  Module
    False Module
}

func (b *BranchModule) SetState(m map[string]*tensor.Tensor[float32]) {
    trueStates := make(map[string]*tensor.Tensor[float32])
    falseStates := make(map[string]*tensor.Tensor[float32])

    for k, v := range m {
        if strings.HasPrefix(k, "true.") {
            tail := strings.TrimPrefix(k, "true.")
            trueStates[tail] = v
        } else if strings.HasPrefix(k, "false.") {
            tail := strings.TrimPrefix(k, "false.")
            falseStates[tail] = v
        } else {
            panic(fmt.Sprintf("BranchModule.SetState: invalid key: %s", k))
        }
    }

    if b.True != nil {
        b.True.SetState(trueStates)
    }

    if b.False != nil {
        b.False.SetState(falseStates)
    }
}

func (b *BranchModule) GetState() map[string]*tensor.Tensor[float32] {
    state := make(map[string]*tensor.Tensor[float32])

    if b.True != nil {
        temp := b.True.GetState()
        if temp != nil {
            for k, v := range temp {
                state[fmt.Sprintf("true.%s", k)] = v
            }
        }
    }

    if b.False != nil {
        temp := b.False.GetState()
        if temp != nil {
            for k, v := range temp {
                state[fmt.Sprintf("false.%s", k)] = v
            }
        }
    }

    return state
}

func (b *BranchModule) Params() []*autograd.Node {
    params := []*autograd.Node{}
    if b.True != nil {
        params = append(params, b.True.Params()...)
    }
    if b.False != nil {
        params = append(params, b.False.Params()...)
    }
    return params
}

func (b *BranchModule) Forward(node *autograd.Node) *autograd.Node {
    if *b.When {
        if b.True == nil {
            return node
        }
        return b.True.Forward(node)
    } else {
        if b.False == nil {
            return node
        }

        return b.False.Forward(node)
    }
}
