# Dot product and matrix x vector

**In one line:** multiply matching pairs, then add them up.

## Words
- **Vector:** a list of numbers, shape `[n]`. You can draw it as an arrow.
- **Matrix:** a grid of numbers, shape `[rows, n]`.

## Dot product
```
a = [3, 1]
b = [2, 2]
a · b = 3×2 + 1×2 = 8
```
    a · b = Σ aᵢ bᵢ = |a| |b| cos(angle)

- Positive: the arrows lean the same way
- Zero: right angle
- Negative: opposite ways

## Matrix x vector
One dot product per row.
```
     M [2,3]         x [3]      out [2]
 [ 1   0   2 ]       [ 1 ]      [ 7 ]
 [ 0   1   1 ]   ×   [ 2 ]  =   [ 5 ]
                     [ 3 ]
```
`M`'s column count must equal `x`'s length.

## What can run at the same time
- Different rows: yes
- Multiplications within a row: yes
- Adding within a row: has to wait, but can be done in pairs

```
●  ●  ●  ●  ●  ●  ●  ●
└●┘   └●┘   └●┘   └●┘     round 1
  └──●──┘     └──●──┘     round 2
      └───●───┘           round 3 = log₂(8)
```
This is a **reduction**. 896 numbers take 10 rounds instead of 895 steps.

## Why it matters
Most of the arithmetic in an LLM is this.

## Check yourself
1. What is `[1, 2] · [3, -1]`?
2. `M` is `[896, 896]`, `x` is `[896]`. What shape comes out, and how many multiplications?

<details><summary>Answers</summary>

1. 1
2. `[896]`, and 802,816 multiplications
</details>

## What each piece does, and where it's used

| Piece | What it does | Where in an LLM |
|---|---|---|
| Vector | Holds one thing as a list of numbers | Each token is one (896 long in Qwen2.5-0.5B) |
| Dot product | One score: how much two vectors line up | Attention: how relevant one token is to another |
| Matrix x vector | Many dot products; turns a vector into a new one | Making Q, K, V; the feed-forward layers; scoring every possible next token |
| Reduction | Combines many numbers into one | Adding inside every dot product |

**For inference speed:** matrix multiplication is where most of the compute goes, so it's
what we'll write fast versions of in phases 3 (CPU) and 4 (GPU).

## Read next
- [3Blue1Brown: linear algebra](https://www.3blue1brown.com/topics/linear-algebra): start here, very visual
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): section 3.2 shows dot products in attention
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115): the model family we'll run
- [BLAS](https://www.netlib.org/blas/): the standard library interface for fast matrix maths (reference, later)

## In my words
-
