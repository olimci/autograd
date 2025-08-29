package autograd

import (
	"github.com/olimci/autograd/tensor"
)

func Vec(data ...float32) *Node {
	return Const(tensor.New(data, len(data), 1))
}

func Const(v *tensor.Tensor[float32]) *Node {
	return &Node{
		Val:       v,
		WantsGrad: false,
	}
}

func Param(v *tensor.Tensor[float32]) *Node {
	return &Node{
		Val:       v,
		WantsGrad: true,
	}
}

type Node struct {
	Val       *tensor.Tensor[float32]
	Grad      *tensor.Tensor[float32]
	WantsGrad bool
	Parents   []*Edge
}

type Edge struct {
	Parent   *Node
	Backward func(dy *tensor.Tensor[float32])
}

func (n *Node) AddEdge(parent *Node, backward func(dy *tensor.Tensor[float32])) {
	if parent == nil || !parent.WantsGrad {
		return
	}

	n.Parents = append(n.Parents, &Edge{
		Parent: parent,
		Backward: func(dy *tensor.Tensor[float32]) {
			if parent.Grad == nil {
				parent.Grad = tensor.ZerosLike(parent.Val)
			}

			backward(dy)
		},
	})
}

func topoSort(root *Node) []*Node {
	order := make([]*Node, 0, 64)
	visited := make(map[*Node]bool)
	temp := make(map[*Node]bool)

	var dfs func(n *Node)
	dfs = func(n *Node) {
		if visited[n] {
			return
		}
		if temp[n] {
			panic("cycle detected in graph")
		}
		temp[n] = true
		for _, e := range n.Parents {
			dfs(e.Parent)
		}
		temp[n] = false
		visited[n] = true

		order = append(order, n)
	}

	dfs(root)
	return order
}

func Backward(root *Node) {
	if !root.WantsGrad {
		return
	}

	root.Grad = tensor.OnesLike(root.Val)

	topo := topoSort(root)
	for i := len(topo) - 1; i >= 0; i-- {
		n := topo[i]
		if n.Grad == nil {
			continue
		}

		for _, e := range n.Parents {
			if e.Parent.WantsGrad {
				e.Backward(n.Grad)
			}
		}
	}
}

func SGD(params []*Node, lr float32) {
	for _, p := range params {
		if p.WantsGrad && p.Grad != nil {
			p.Val.Sub(tensor.MulS(p.Grad, lr))
		}
	}
}

func ZeroGrads(params []*Node) {
	for _, p := range params {
		p.Grad = nil
	}
}
