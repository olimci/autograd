package module

import (
    "fmt"
    "math/rand/v2"

    "github.com/chewxy/math32"
    "github.com/olimci/autograd/tensor"
)

func calcFanIn(shape []int) int {
    switch len(shape) {
    case 2:

        return shape[1]
    case 4:

        inChannels := shape[1]
        kH := shape[2]
        kW := shape[3]
        return inChannels * kH * kW
    default:
        panic(fmt.Sprintf("calcFanIn: unsupported weight shape %v", shape))
    }
}

func kaiming(data *tensor.Tensor[float32]) {
    fanIn := calcFanIn(data.Shape)
    scale := math32.Sqrt(2.0 / float32(fanIn))

    data.Apply(func(_ float32) float32 {
        return float32(rand.NormFloat64()) * scale
    })
}

func xavier(data *tensor.Tensor[float32]) {
    fanIn := calcFanIn(data.Shape)
    fanOut := data.Shape[1]
    limit := math32.Sqrt(6.0 / float32(fanIn+fanOut))

    data.Apply(func(_ float32) float32 {
        return float32(rand.NormFloat64()) * limit
    })
}

func heNormal(data *tensor.Tensor[float32]) {
    fanIn := calcFanIn(data.Shape)

    scale := math32.Sqrt(2.0 / float32(fanIn))
    data.Apply(func(_ float32) float32 {
        return float32(rand.NormFloat64()) * scale
    })
}
