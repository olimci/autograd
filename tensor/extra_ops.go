package tensor

import (
    "slices"
)

func Conv[F Float](
    x, w *Tensor[F],
    bias *Tensor[F],
    sH, sW, pH, pW int,
) *Tensor[F] {
    Hin, Win, Cin := x.Shape[0], x.Shape[1], x.Shape[2]
    Kh, Kw, CinW, Cout := w.Shape[0], w.Shape[1], w.Shape[2], w.Shape[3]

    if Cin != CinW {
        panic("Conv2D(HWC): input channel mismatch")
    }
    if bias != nil && !slices.Equal(bias.Shape, []int{Cout}) {
        panic("Conv2D(HWC): bias shape mismatch (want [Cout])")
    }

    Hout := (Hin+2*pH-Kh)/sH + 1
    Wout := (Win+2*pW-Kw)/sW + 1
    out := Zeros[F](Hout, Wout, Cout)

    for ho := 0; ho < Hout; ho++ {
        for wo := 0; wo < Wout; wo++ {
            for co := 0; co < Cout; co++ {
                var sum F
                for kh := 0; kh < Kh; kh++ {
                    hi := ho*sH - pH + kh
                    if hi < 0 || hi >= Hin {
                        continue
                    }
                    for kw := 0; kw < Kw; kw++ {
                        wi := wo*sW - pW + kw
                        if wi < 0 || wi >= Win {
                            continue
                        }
                        for ci := 0; ci < Cin; ci++ {
                            xoff := hi*x.Stride[0] + wi*x.Stride[1] + ci*x.Stride[2]
                            woff := kh*w.Stride[0] + kw*w.Stride[1] + ci*w.Stride[2] + co*w.Stride[3]
                            sum += x.Data[xoff] * w.Data[woff]
                        }
                    }
                }
                if bias != nil {
                    sum += bias.Data[co*bias.Stride[0]]
                }
                out.Data[ho*out.Stride[0]+wo*out.Stride[1]+co*out.Stride[2]] = sum
            }
        }
    }
    return out
}
