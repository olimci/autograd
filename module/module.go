package module

import (
    "fmt"
    "strconv"
    "strings"

    "github.com/olimci/autograd"
    "github.com/olimci/autograd/tensor"
)

type Module interface {
    Params() []*autograd.Node
    Forward(*autograd.Node) *autograd.Node
    GetState() map[string]*tensor.Tensor[float32]
    SetState(map[string]*tensor.Tensor[float32])
}
type Func func(*autograd.Node) *autograd.Node

func (f Func) SetState(map[string]*tensor.Tensor[float32]) {

}

func (f Func) GetState() map[string]*tensor.Tensor[float32] {
    return nil
}

func (f Func) Forward(x *autograd.Node) *autograd.Node {
    return f(x)
}

func (f Func) Params() []*autograd.Node {
    return nil
}

type Sequential []Module

func (s Sequential) SetState(m map[string]*tensor.Tensor[float32]) {
    states := make([]map[string]*tensor.Tensor[float32], len(s))

    for k, v := range m {
        parts := strings.Split(k, ".")
        if len(parts) < 2 {
            panic(fmt.Sprintf("SetState: invalid key: %s (state dict too shallow)", k))
        }
        head, err := strconv.Atoi(parts[0])
        if err != nil {
            panic(fmt.Sprintf("SetState: invalid key: %s (not an integer)", k))
        }

        if head < 0 || head >= len(s) {
            panic(fmt.Sprintf("SetState: key out of range: %s (expected [0, %d))", k, len(s)))
        }

        tail := strings.Join(parts[1:], ".")

        if states[head] == nil {
            states[head] = make(map[string]*tensor.Tensor[float32])
        }

        states[head][tail] = v
    }

    for i, module := range s {
        if states[i] == nil {
            continue
        }

        module.SetState(states[i])
    }
}

func (s Sequential) GetState() map[string]*tensor.Tensor[float32] {
    state := make(map[string]*tensor.Tensor[float32])

    for i, module := range s {
        temp := module.GetState()
        if temp == nil {
            continue
        }

        for k, v := range temp {
            state[fmt.Sprintf("%d.%s", i, k)] = v
        }
    }

    return state
}

func (s Sequential) Forward(x *autograd.Node) *autograd.Node {
    for _, module := range s {
        x = module.Forward(x)
    }

    return x
}

func (s Sequential) Params() []*autograd.Node {
    var params []*autograd.Node
    for _, module := range s {
        params = append(params, module.Params()...)
    }

    return params
}
