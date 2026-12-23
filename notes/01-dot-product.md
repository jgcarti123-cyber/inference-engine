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

## In my words
-
