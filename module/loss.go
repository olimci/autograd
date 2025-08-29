package module

import "github.com/olimci/autograd"

func MSE(dist, target *autograd.Node) *autograd.Node {
    diff := autograd.Sub(dist, target)
    loss := autograd.Mean(autograd.Mul(diff, diff))

    return loss
}

func CrossEntropy(dist, target *autograd.Node) *autograd.Node {
    loss := autograd.Neg(autograd.Mean(autograd.Mul(
        target, autograd.Log(dist),
    )))

    return loss
}

func FusedCrossEntropy(logits, target *autograd.Node) *autograd.Node {
    shifted := autograd.Sub(
        logits,
        autograd.FillLike(autograd.Max(logits), logits),
    )

    logZ := autograd.Log(autograd.Sum(autograd.Exp(shifted)))

    logProbs := autograd.Sub(
        shifted,
        autograd.FillLike(logZ, shifted),
    )

    loss := autograd.Neg(autograd.Mean(autograd.Mul(target, logProbs)))

    return loss
}
