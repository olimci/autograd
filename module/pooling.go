package module

import (
    "github.com/chewxy/math32"
    "github.com/olimci/autograd"
    "github.com/olimci/autograd/tensor"
)

func cropHWC(x *tensor.Tensor[float32], h0, h1, w0, w1 int) *tensor.Tensor[float32] {
    C := x.Shape[2]
    out := tensor.Zeros[float32](h1-h0, w1-w0, C)

    for hi := h0; hi < h1; hi++ {
        for wi := w0; wi < w1; wi++ {
            for ci := 0; ci < C; ci++ {
                val := x.Data[hi*x.Stride[0]+wi*x.Stride[1]+ci*x.Stride[2]]
                out.Data[(hi-h0)*out.Stride[0]+(wi-w0)*out.Stride[1]+ci*out.Stride[2]] = val
            }
        }
    }
    return out
}

func poolPad(x *tensor.Tensor[float32], kH, kW, sH, sW int) *tensor.Tensor[float32] {
    H, W := x.Shape[0], x.Shape[1]

    needH := max(H, kH)
    rh := (needH - kH) % sH
    if rh < 0 {
        rh += sH
    }
    addH := (sH - rh) % sH
    Hp := needH + addH
    padB := Hp - H

    needW := max(W, kW)
    rw := (needW - kW) % sW
    if rw < 0 {
        rw += sW
    }
    addW := (sW - rw) % sW
    Wp := needW + addW
    padR := Wp - W

    padT := padB / 2
    padB -= padT
    padL := padR / 2
    padR -= padL

    if padB > 0 || padR > 0 {
        pads := [][2]int{
            {padT, padB},
            {padL, padR},
            {0, 0},
        }
        x = x.Pad(pads, math32.Inf(-1))
    } else {
        Hp, Wp = H, W
    }

    return x
}

func maxPool2D(
    x *tensor.Tensor[float32], kH, kW, sH, sW int,
) (*tensor.Tensor[float32], *tensor.Tensor[float32]) {
    x = poolPad(x, kH, kW, sH, sW)
    H, W, C := x.Shape[0], x.Shape[1], x.Shape[2]

    outH := (H-kH)/sH + 1
    outW := (W-kW)/sW + 1

    y := tensor.Zeros[float32](outH, outW, C)
    m := tensor.ZerosLike(x)

    xsH, xsW, xsC := x.Stride[0], x.Stride[1], x.Stride[2]
    ysH, ysW, ysC := y.Stride[0], y.Stride[1], y.Stride[2]
    msH, msW, msC := m.Stride[0], m.Stride[1], m.Stride[2]

    for c := 0; c < C; c++ {
        xcOff := c * xsC
        ycOff := c * ysC

        for oh := 0; oh < outH; oh++ {
            h0 := oh * sH
            for ow := 0; ow < outW; ow++ {
                w0 := ow * sW

                bestVal := math32.Inf(-1)
                bestH, bestW := 0, 0

                base := xcOff + h0*xsH + w0*xsW
                for kh := 0; kh < kH; kh++ {
                    rowOff := base + kh*xsH
                    for kw := 0; kw < kW; kw++ {
                        v := x.Data[rowOff+kw*xsW]
                        if v > bestVal {
                            bestVal = v
                            bestH = h0 + kh
                            bestW = w0 + kw
                        }
                    }
                }

                y.Data[ycOff+oh*ysH+ow*ysW] = bestVal

                if bestH < H && bestW < W {
                    m.Data[bestH*msH+bestW*msW+c*msC] = 1
                }
            }
        }
    }

    return y, m
}

func MaxPool2D(kH, kW, sH, sW int) Func {
    return func(x *autograd.Node) *autograd.Node {

        y, m := maxPool2D(x.Val, kH, kW, sH, sW)
        out := autograd.MakeResult(y, x)

        out.AddEdge(x, func(dy *tensor.Tensor[float32]) {

            H, W, C := x.Val.Shape[0], x.Val.Shape[1], x.Val.Shape[2]
            Hp, Wp := m.Shape[0], m.Shape[1]
            Hout, Wout, Cout := dy.Shape[0], dy.Shape[1], dy.Shape[2]
            if Cout != C {
                panic("MaxPool2D backward: channel mismatch")
            }

            gxPad := tensor.Zeros[float32](Hp, Wp, C)

            for ho := 0; ho < Hout; ho++ {
                h0 := ho * sH
                for wo := 0; wo < Wout; wo++ {
                    w0 := wo * sW

                    for kh := 0; kh < kH; kh++ {
                        h := h0 + kh
                        for kw := 0; kw < kW; kw++ {
                            w := w0 + kw

                            for c := 0; c < C; c++ {
                                mval := m.Data[h*m.Stride[0]+w*m.Stride[1]+c*m.Stride[2]]
                                if mval == 0 {
                                    continue
                                }
                                dyval := dy.Data[ho*dy.Stride[0]+wo*dy.Stride[1]+c*dy.Stride[2]]
                                gxPad.Data[h*gxPad.Stride[0]+w*gxPad.Stride[1]+c*gxPad.Stride[2]] += mval * dyval
                            }
                        }
                    }
                }
            }

            padT := (Hp - H) / 2
            padL := (Wp - W) / 2
            gx := cropHWC(gxPad, padT, padT+H, padL, padL+W)
            x.Grad.Add(gx)
        })

        return out
    }
}
