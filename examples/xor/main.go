package main

import (
    "fmt"
    "image"
    "image/color"
    "image/gif"
    "math/rand/v2"
    "os"
    "time"

    "github.com/olimci/autograd"
    "github.com/olimci/autograd/module"
)

var grayPalette = makePalette()

func xor(a, b float32) float32 {
    if a >= 0 && b >= 0 {
        return 0
    } else if a < 0 && b < 0 {
        return 0
    }
    return 1
}

func test(model module.Module) *image.Paletted {
    img := image.NewPaletted(image.Rect(0, 0, 200, 200), grayPalette)

    for i := 0; i < 200; i++ {
        for j := 0; j < 200; j++ {
            x := float32(i)/100 - 1
            y := float32(j)/100 - 1

            data := autograd.Vec(x, y)
            out := model.Forward(data)

            v := uint8(out.Val.Data[0] * 255)

            img.Set(i, j, color.RGBA{R: v, G: v, B: v, A: 255})
        }
    }

    return img
}

func main() {
    var eval bool
    model := module.Sequential{
        module.Affine(2, 20).InitXavier(),
        module.Tanh,
        module.Affine(20, 20).InitXavier(),
        module.Tanh,
        module.Affine(20, 20).InitXavier(),
        module.Tanh,
        module.Affine(20, 2).InitXavier(),
        module.DoWhen(&eval, module.Softmax),
    }

    var (
        iterations int     = 5_000
        testEvery  int     = 250
        lr         float32 = 0.01
    )

    images := make([]*image.Paletted, 0, iterations/testEvery)

    fmt.Printf("Training xor for %d iterations with learning rate %f\n", iterations, lr)

    var lossAcc float32

    start := time.Now()

    for i := 1; i <= iterations; i++ {
        a := rand.Float32()*2 - 1
        b := rand.Float32()*2 - 1
        o := xor(a, b)

        data := autograd.Vec(a, b)
        target := autograd.Vec(o, 1-o)

        logits := model.Forward(data)

        loss := module.FusedCrossEntropy(logits, target)
        lossAcc += loss.Val.Data[0]

        if i%testEvery == 0 {
            lossItem := lossAcc / float32(testEvery)
            lossAcc = 0
            fmt.Printf("iteration: %5d loss: %f\n", i, lossItem)

            eval = true
            images = append(images, test(model))
            eval = false
        }

        autograd.Backward(loss)
        autograd.SGD(model.Params(), lr)
        autograd.ZeroGrads(model.Params())
    }

    fmt.Printf("Done in %s!\n", time.Since(start))

    saveGIF("xor.gif", images)
}

func makePalette() color.Palette {
    var grayPalette color.Palette
    for i := 0; i < 256; i++ {
        grayPalette = append(grayPalette, color.Gray{uint8(i)})
    }

    return grayPalette
}

func saveGIF(path string, images []*image.Paletted) {
    delay := make([]int, len(images))
    for i := range delay {
        delay[i] = 10
    }

    img := gif.GIF{
        Image:     images,
        Delay:     delay,
        LoopCount: 0,
    }

    file, err := os.Create(path)
    if err != nil {
        panic(err)
    }
    defer file.Close()

    err = gif.EncodeAll(file, &img)
    if err != nil {
        panic(err)
    }
}
