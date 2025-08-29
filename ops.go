package autograd

import (
	"github.com/chewxy/math32"
	"github.com/olimci/autograd/tensor"
)

func MakeResult(val *tensor.Tensor[float32], deps ...*Node) *Node {
	var wantsGrad bool
	for _, dep := range deps {
		if dep != nil && dep.WantsGrad {
			wantsGrad = true
			break
		}
	}

	return &Node{
		Val:       val,
		WantsGrad: wantsGrad,
	}
}

func Neg(x *Node) *Node {
	val := tensor.Neg(x.Val)
	out := MakeResult(val, x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		x.Grad.Sub(dy)
	})

	return out
}

func Add(a, b *Node) *Node {
	val := tensor.Add(a.Val, b.Val)
	out := MakeResult(val, a, b)

	out.AddEdge(a, func(dy *tensor.Tensor[float32]) {
		a.Grad.Add(dy)
	})

	out.AddEdge(b, func(dy *tensor.Tensor[float32]) {
		b.Grad.Add(dy)
	})

	return out
}

func Mul(a, b *Node) *Node {
	val := tensor.Mul(a.Val, b.Val)
	out := MakeResult(val, a, b)

	out.AddEdge(a, func(dy *tensor.Tensor[float32]) {
		a.Grad.Add(tensor.Mul(b.Val, dy))
	})

	out.AddEdge(b, func(dy *tensor.Tensor[float32]) {
		b.Grad.Add(tensor.Mul(a.Val, dy))
	})

	return out
}

func Sub(a, b *Node) *Node {
	val := tensor.Sub(a.Val, b.Val)
	out := MakeResult(val, a, b)

	out.AddEdge(a, func(dy *tensor.Tensor[float32]) {
		a.Grad.Add(dy)
	})

	out.AddEdge(b, func(dy *tensor.Tensor[float32]) {
		b.Grad.Sub(dy)
	})

	return out
}

func Exp(x *Node) *Node {
	val := tensor.Apply(x.Val, math32.Exp)
	out := MakeResult(val, x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		x.Grad.Add(tensor.Mul(dy, val))
	})

	return out
}

func Div(a, b *Node) *Node {
	val := tensor.Div(a.Val, b.Val)
	out := MakeResult(val, a, b)

	out.AddEdge(a, func(dy *tensor.Tensor[float32]) {
		a.Grad.Add(tensor.Div(dy, b.Val))
	})

	out.AddEdge(b, func(dy *tensor.Tensor[float32]) {
		b.Grad.Sub(tensor.Mul(a.Val, dy).Div(tensor.Mul(b.Val, b.Val)))
	})

	return out
}

func Log(x *Node) *Node {
	val := tensor.Apply(x.Val, math32.Log)
	out := MakeResult(val, x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		x.Grad.Add(tensor.Div(dy, x.Val))
	})

	return out
}

func Sum(x *Node) *Node {
	val := tensor.Fs(x.Val.Sum(), 1)
	out := MakeResult(val, x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		fill := tensor.FsLike(dy.Data[0], x.Val)
		x.Grad.Add(fill)
	})

	return out
}

func Mean(x *Node) *Node {
	elems := float32(x.Val.Size())
	val := tensor.Fs(x.Val.Sum()/elems, 1)
	out := MakeResult(val, x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		fill := tensor.FsLike(dy.Data[0]/elems, x.Val)
		x.Grad.Add(fill)
	})

	return out
}

func Max(x *Node) *Node {
	val, idx := x.Val.ArgMax()
	out := MakeResult(tensor.Fs(val, 1), x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		fill := tensor.ZerosLike(x.Val)
		fill.Set(dy.Data[0], idx...)
		x.Grad.Add(fill)
	})

	return out
}

func Min(x *Node) *Node {
	val, idx := x.Val.ArgMin()
	out := MakeResult(tensor.Fs(val, 1), x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		fill := tensor.ZerosLike(x.Val)
		fill.Set(dy.Data[0], idx...)
		x.Grad.Add(fill)
	})

	return out
}

func Fill(x *Node, shape ...int) *Node {
	val := tensor.Fs(x.Val.Data[0], shape...)
	out := MakeResult(val, x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		delta := tensor.FsLike(dy.Sum(), x.Val)
		x.Grad.Add(delta)
	})

	return out
}

func FillLike(x *Node, target *Node) *Node {
	val := tensor.FsLike(x.Val.Data[0], target.Val)
	out := MakeResult(val, x)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {
		delta := tensor.FsLike(dy.Sum(), x.Val)
		x.Grad.Add(delta)
	})

	return out
}

func MatMul(a, b *Node) *Node {
	val := tensor.MatMul(a.Val, b.Val)
	out := MakeResult(val, a, b)

	out.AddEdge(a, func(dy *tensor.Tensor[float32]) {
		a.Grad.Add(tensor.MatMul(dy, b.Val.T()))
	})

	out.AddEdge(b, func(dy *tensor.Tensor[float32]) {
		b.Grad.Add(tensor.MatMul(a.Val.T(), dy))
	})

	return out
}

func Conv(
	x, w, b *Node,
	sH, sW, pH, pW int,
) *Node {
	val := tensor.Conv(
		x.Val, w.Val, b.Val,
		sH, sW, pH, pW,
	)
	out := MakeResult(val, x, w, b)

	out.AddEdge(x, func(dy *tensor.Tensor[float32]) {

		wdx := w.Val.
			ReverseAxes(0, 1).
			Permute(0, 1, 3, 2)

		var dyEff *tensor.Tensor[float32]
		var padH, padW int
		Kh := w.Val.Shape[0]
		Kw := w.Val.Shape[1]

		if sH == 1 && sW == 1 {
			dyEff = dy
		} else {
			dyEff = upsample2D(dy, sH, sW)
		}

		padH = Kh - 1 - pH
		padW = Kw - 1 - pW

		x.Grad.Add(tensor.Conv(
			dyEff, wdx, nil,
			1, 1, padH, padW,
		))
	})

	out.AddEdge(w, func(dy *tensor.Tensor[float32]) {
		Kh := w.Val.Shape[0]
		Kw := w.Val.Shape[1]
		w.Grad.Add(convWeightGrad(
			x.Val, dy,
			Kh, Kw,
			sH, sW, pH, pW,
		))
	})

	out.AddEdge(b, func(dy *tensor.Tensor[float32]) {

		b.Grad.Add(dy.SumAxes(0, 1))
	})

	return out
}
