package main

import (
    "archive/zip"
    "bytes"
    "encoding/binary"
    "encoding/json"
    "fmt"
    "io"
    "math/rand/v2"
    "os"
    "path"
    "strings"
    "time"

    "github.com/chewxy/math32"
    "github.com/olimci/autograd"
    "github.com/olimci/autograd/module"
    "github.com/olimci/autograd/tensor"
)

func getPred(t *tensor.Tensor[float32]) int {
    maxP := math32.Inf(-1)
    idx := -1

    for i := t.IterStride(); i.Done(); i.Next() {
        if t.Data[i.Offset()] > maxP {
            maxP = t.Data[i.Offset()]
            idx = i.Index()[0]
        }
    }

    return idx
}

func test(model module.Module, dataset *Dataset) float64 {
    var (
        iterations int = 100
    )

    succ := 0

    for i := 0; i < iterations; i++ {
        idx := rand.IntN(len(dataset.TestImages))
        x := autograd.Const(dataset.TestImages[idx])

        pred := model.Forward(x)

        if int(dataset.TestLabels[idx]) == getPred(pred.Val) {
            succ++
        }
    }

    return float64(succ) / float64(iterations)
}

func main() {
    var eval bool
    model := module.Sequential{
        module.Conv2D(1, 32, 3, 3, 1, 1, 1, 1).InitHe(),
        module.ReLU,
        module.Conv2D(32, 64, 3, 3, 1, 1, 1, 1).InitHe(),
        module.ReLU,
        module.MaxPool2D(2, 2, 2, 2),

        module.Conv2D(64, 128, 3, 3, 1, 1, 1, 1).InitHe(),
        module.ReLU,
        module.MaxPool2D(2, 2, 2, 2),

        module.Flatten,
        module.Affine(128*7*7, 256).InitHe(),
        module.ReLU,

        module.Affine(256, 10).InitXavier(),
        module.DoWhen(&eval, module.Softmax),
    }

    dataset, err := LoadMNIST()
    if err != nil {
        panic(err)
    }

    var (
        iterations  int     = 10_000
        reportEvery int     = 25
        testEvery   int     = 1000
        lr          float32 = 0.01
    )

    var lossAcc float32

    start := time.Now()

    for i := 1; i <= iterations; i++ {
        idx := rand.IntN(len(dataset.TrainImages))
        x := autograd.Const(dataset.TrainImages[idx])
        y := autograd.Const(make1hot(int(dataset.TrainLabels[idx]), 10))

        logits := model.Forward(x)

        loss := module.FusedCrossEntropy(logits, y)
        lossAcc += loss.Val.Sum()

        if i%reportEvery == 0 {
            lossItem := lossAcc / float32(reportEvery)
            lossAcc = 0
            fmt.Printf("iteration: %7d loss: %f\n", i, lossItem)
        }

        if i%testEvery == 0 {
            eval = true
            score := test(model, dataset)
            fmt.Printf("-> TEST: %.2f%%\n", score*100)
            eval = false
        }

        autograd.Backward(loss)
        autograd.SGD(model.Params(), lr)
        autograd.ZeroGrads(model.Params())
    }

    fmt.Printf("Done in %s!\n", time.Since(start))

    state := model.GetState()
    file, err := os.Create("mnist_state.json")
    if err != nil {
        panic(err)
    }

    err = json.NewEncoder(file).Encode(state)
    if err != nil {
        panic(err)
    }
}

type Dataset struct {
    TrainImages []*tensor.Tensor[float32]
    TrainLabels []uint8
    TestImages  []*tensor.Tensor[float32]
    TestLabels  []uint8
}

func LoadMNIST() (*Dataset, error) {
    const zipPath = "mnist.zip"

    if _, err := os.Stat(zipPath); os.IsNotExist(err) {
        return nil, fmt.Errorf("file %s not found. you can download it from www.kaggle.com/datasets/hojjatk/mnist-dataset", zipPath)
    }

    blob, err := os.ReadFile(zipPath)
    if err != nil {
        return nil, fmt.Errorf("read %s: %w", zipPath, err)
    }
    zr, err := zip.NewReader(bytes.NewReader(blob), int64(len(blob)))
    if err != nil {
        return nil, fmt.Errorf("open zip: %w", err)
    }

    want := map[string][]byte{
        "train-images-idx3-ubyte": nil,
        "train-labels-idx1-ubyte": nil,
        "t10k-images-idx3-ubyte":  nil,
        "t10k-labels-idx1-ubyte":  nil,
    }

    for _, f := range zr.File {

        if f.FileInfo().IsDir() {
            continue
        }
        base := path.Base(f.Name)
        norm := strings.ReplaceAll(base, ".", "-")
        if _, ok := want[norm]; !ok || want[norm] != nil {
            continue
        }
        rc, err := f.Open()
        if err != nil {
            return nil, fmt.Errorf("open %s in zip: %w", f.Name, err)
        }
        data, err := io.ReadAll(rc)
        _ = rc.Close()
        if err != nil {
            return nil, fmt.Errorf("read %s: %w", f.Name, err)
        }
        want[norm] = data
    }

    for name, b := range want {
        if b == nil {
            return nil, fmt.Errorf("zip missing required entry %q (accepts dotted or hyphenated variants)", name)
        }
    }

    trainImgsBytes, rows, cols, err := parseIDXImages(want["train-images-idx3-ubyte"])
    if err != nil {
        return nil, fmt.Errorf("parse train images: %w", err)
    }
    trainLabels, err := parseIDXLabels(want["train-labels-idx1-ubyte"])
    if err != nil {
        return nil, fmt.Errorf("parse train labels: %w", err)
    }
    testImgsBytes, rows2, cols2, err := parseIDXImages(want["t10k-images-idx3-ubyte"])
    if err != nil {
        return nil, fmt.Errorf("parse test images: %w", err)
    }
    testLabels, err := parseIDXLabels(want["t10k-labels-idx1-ubyte"])
    if err != nil {
        return nil, fmt.Errorf("parse test labels: %w", err)
    }

    if rows != 28 || cols != 28 || rows2 != 28 || cols2 != 28 {
        return nil, fmt.Errorf("unexpected image size: train %dx%d test %dx%d", rows, cols, rows2, cols2)
    }
    if len(trainImgsBytes) != len(trainLabels) || len(testImgsBytes) != len(testLabels) {
        return nil, fmt.Errorf("image/label length mismatch: train %d/%d test %d/%d",
            len(trainImgsBytes), len(trainLabels), len(testImgsBytes), len(testLabels))
    }

    toTensors := func(imgs [][]uint8) []*tensor.Tensor[float32] {
        out := make([]*tensor.Tensor[float32], len(imgs))
        for i, img := range imgs {
            buf := make([]float32, len(img))
            for j, v := range img {
                buf[j] = float32(v) / 255.0
            }
            out[i] = tensor.New[float32](buf, rows, cols, 1)
        }
        return out
    }

    return &Dataset{
        TrainImages: toTensors(trainImgsBytes),
        TrainLabels: trainLabels,
        TestImages:  toTensors(testImgsBytes),
        TestLabels:  testLabels,
    }, nil
}

func parseIDXImages(b []byte) ([][]uint8, int, int, error) {
    r := bytes.NewReader(b)
    var magic, n, rows, cols int32
    if err := binary.Read(r, binary.BigEndian, &magic); err != nil {
        return nil, 0, 0, err
    }
    if magic != 2051 {
        return nil, 0, 0, fmt.Errorf("bad images magic %d", magic)
    }
    for _, p := range []*int32{&n, &rows, &cols} {
        if err := binary.Read(r, binary.BigEndian, p); err != nil {
            return nil, 0, 0, err
        }
    }
    if n <= 0 || rows <= 0 || cols <= 0 {
        return nil, 0, 0, fmt.Errorf("invalid dims n=%d rows=%d cols=%d", n, rows, cols)
    }
    imgSize := int(rows * cols)
    out := make([][]uint8, int(n))
    for i := 0; i < int(n); i++ {
        buf := make([]byte, imgSize)
        if _, err := io.ReadFull(r, buf); err != nil {
            return nil, 0, 0, err
        }
        out[i] = buf
    }
    return out, int(rows), int(cols), nil
}

func parseIDXLabels(b []byte) ([]uint8, error) {
    r := bytes.NewReader(b)
    var magic, n int32
    if err := binary.Read(r, binary.BigEndian, &magic); err != nil {
        return nil, err
    }
    if magic != 2049 {
        return nil, fmt.Errorf("bad labels magic %d", magic)
    }
    if err := binary.Read(r, binary.BigEndian, &n); err != nil {
        return nil, err
    }
    if n <= 0 {
        return nil, fmt.Errorf("invalid label count %d", n)
    }
    labels := make([]uint8, int(n))
    if _, err := io.ReadFull(r, labels); err != nil {
        return nil, err
    }
    return labels, nil
}

func make1hot(idx int, n int) *tensor.Tensor[float32] {
    out := make([]float32, n)
    out[idx] = 1.0
    return tensor.New(out, n, 1)
}
