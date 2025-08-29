package autograd

import "github.com/olimci/autograd/tensor"

func upsample2D(dY *tensor.Tensor[float32], sH, sW int) *tensor.Tensor[float32] {
	Hout, Wout, Cout := dY.Shape[0], dY.Shape[1], dY.Shape[2]
	Hup := (Hout-1)*sH + 1
	Wup := (Wout-1)*sW + 1

	out := tensor.Zeros[float32](Hup, Wup, Cout)
	for ho := 0; ho < Hout; ho++ {
		hu := ho * sH
		for wo := 0; wo < Wout; wo++ {
			wu := wo * sW
			for co := 0; co < Cout; co++ {
				val := dY.Data[ho*dY.Stride[0]+wo*dY.Stride[1]+co*dY.Stride[2]]
				out.Data[hu*out.Stride[0]+wu*out.Stride[1]+co*out.Stride[2]] = val
			}
		}
	}
	return out
}

func convWeightGrad(
	x *tensor.Tensor[float32],
	dY *tensor.Tensor[float32],
	Kh, Kw int,
	sH, sW, pH, pW int,
) *tensor.Tensor[float32] {
	Hin, Win, Cin := x.Shape[0], x.Shape[1], x.Shape[2]
	Hout, Wout, Cout := dY.Shape[0], dY.Shape[1], dY.Shape[2]

	dw := tensor.Zeros[float32](Kh, Kw, Cin, Cout)

	for kh := 0; kh < Kh; kh++ {
		for kw := 0; kw < Kw; kw++ {
			for ci := 0; ci < Cin; ci++ {
				for co := 0; co < Cout; co++ {
					var sum float32
					for ho := 0; ho < Hout; ho++ {
						hi := ho*sH - pH + kh
						if hi < 0 || hi >= Hin {
							continue
						}
						for wo := 0; wo < Wout; wo++ {
							wi := wo*sW - pW + kw
							if wi < 0 || wi >= Win {
								continue
							}
							xoff := hi*x.Stride[0] + wi*x.Stride[1] + ci*x.Stride[2]
							yoff := ho*dY.Stride[0] + wo*dY.Stride[1] + co*dY.Stride[2]
							sum += x.Data[xoff] * dY.Data[yoff]
						}
					}
					dw.Data[kh*dw.Stride[0]+kw*dw.Stride[1]+ci*dw.Stride[2]+co*dw.Stride[3]] = sum
				}
			}
		}
	}
	return dw
}
