package tensor

import (
    "bytes"
    "encoding/base64"
    "encoding/binary"
    "encoding/json"
    "fmt"
    "slices"
    "strings"
)

type Float interface {
    ~float32 | ~float64
}

func New[F Float](data []F, shape ...int) *Tensor[F] {
    if len(data) != size(shape) {
        panic("New: data length does not match shape")
    }

    return &Tensor[F]{
        Data:   data,
        Shape:  shape,
        Stride: makeStride(shape),
    }
}

type Tensor[F Float] struct {
    Data   []F
    Shape  []int
    Stride []int
}

func (t *Tensor[F]) Get(index ...int) F {
    idx := 0
    for i, s := range t.Stride {
        idx += index[i] * s
    }

    return t.Data[idx]
}

func (t *Tensor[F]) Set(f F, index ...int) {
    idx := 0
    for i, s := range t.Stride {
        idx += index[i] * s
    }

    t.Data[idx] = f
}

func (t *Tensor[F]) Size() int {
    return size(t.Shape)
}

func (t *Tensor[F]) IterND() *IterND {
    return newIterND(t.Shape, t.Stride)
}

func (t *Tensor[F]) IterStride() *IterStride {
    return newIterStride(t.Shape, t.Stride)
}

func (t *Tensor[F]) Clone() *Tensor[F] {
    return &Tensor[F]{
        Data:   slices.Clone(t.Data),
        Shape:  slices.Clone(t.Shape),
        Stride: slices.Clone(t.Stride),
    }
}

func (t *Tensor[F]) Copy(to *Tensor[F]) *Tensor[F] {
    to.Data = slices.Clone(t.Data)
    to.Shape = slices.Clone(t.Shape)
    to.Stride = slices.Clone(t.Stride)

    return to
}

func (t *Tensor[F]) String() string {

    if len(t.Shape) == 0 {
        if len(t.Data) == 0 {
            return "[]"
        }
        return fmt.Sprintf("%v", t.Data[0])
    }

    var build func(dim, off int) string

    build = func(dim, off int) string {
        last := len(t.Shape) - 1

        if dim == last {
            n := t.Shape[dim]
            items := make([]string, n)
            step := t.Stride[dim]
            for i := 0; i < n; i++ {
                items[i] = fmt.Sprintf("%.4f", t.Data[off+i*step])
            }
            return "[" + strings.Join(items, ", ") + "]"
        }

        n := t.Shape[dim]
        step := t.Stride[dim]
        children := make([]string, n)
        for i := 0; i < n; i++ {
            children[i] = build(dim+1, off+i*step)
        }

        indent := strings.Repeat(" ", 2*dim+1)

        if n == 0 {
            return "[]"
        }

        var b strings.Builder
        b.WriteByte('[')
        b.WriteString(children[0])
        for i := 1; i < n; i++ {
            b.WriteString(",\n")
            b.WriteString(indent)
            b.WriteString(children[i])
        }
        b.WriteByte(']')
        return b.String()
    }

    return build(0, 0)
}

type tensorJSON struct {
    DType  string `json:"dtype"`
    Shape  []int  `json:"shape"`
    Stride []int  `json:"stride"`
    Data   string `json:"data"`
}

func (t *Tensor[F]) MarshalJSON() ([]byte, error) {
    if t == nil {
        return []byte("null"), nil
    }

    var buf bytes.Buffer
    for _, v := range t.Data {
        if err := binary.Write(&buf, binary.LittleEndian, v); err != nil {
            return nil, err
        }
    }

    payload := tensorJSON{
        DType:  dtype[F](),
        Shape:  t.Shape,
        Stride: t.Stride,
        Data:   base64.StdEncoding.EncodeToString(buf.Bytes()),
    }

    return json.Marshal(payload)
}
func (t *Tensor[F]) UnmarshalJSON(b []byte) error {
    if slices.Equal(b, []byte("null")) {
        return nil
    }

    tj := tensorJSON{}
    if err := json.Unmarshal(b, &tj); err != nil {
        return err
    }

    if want := tj.DType; want != dtype[F]() {
        return fmt.Errorf("tensorJSON: dtype mismatch: want %s, got %s", want, tj.DType)
    }

    raw, err := base64.StdEncoding.DecodeString(tj.Data)
    if err != nil {
        return err
    }

    reader := bytes.NewReader(raw)
    buf := make([]F, len(raw)/bytesPer[F]())
    if err := binary.Read(reader, binary.LittleEndian, &buf); err != nil {
        return err
    }

    t.Data = buf
    t.Shape = tj.Shape
    t.Stride = tj.Stride

    return nil
}
