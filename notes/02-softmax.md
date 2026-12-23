# Softmax

**In one line:** turns any scores into positive shares that add up to 1.

    softmax(x)ᵢ = e^(xᵢ − c) / Σ e^(xⱼ − c),    c = largest score

## Why not just divide by the total?
`[3, -1]` gives 150% and -50%. `[1, -1]` divides by zero.

## Why e^x
It's always positive and keeps the order. Each +1 multiplies by about 2.7.

## The steps
```
scores      [  3      -1   ]
c = 3          the largest        reduction (wait)
score − c   [  0      -4   ]      parallel
e^          [ 1.00   0.018 ]      parallel
total         1.018               reduction (wait)
shares      [ 0.982  0.018 ]      parallel
```

## Only the gaps matter
`[1000, 999]` and `[1, 0]` both give 73% / 27%. Shifting every score by the same `c`
multiplies top and bottom by the same `e^−c`, which cancels.

## Why subtract the largest
e^1000 is too big to store. The limit is about e^709 for Python floats and e^11 for FP16.
After subtracting the largest, nothing is above e^0 = 1.

## Mistakes I made
- Used the position `i` instead of the value `scores[i]`. Nothing crashed and the shares
  still added to 1. Only the reference check caught it.
- Tried `score[i] − score[i+1]` as `c`. It has to be one number for the whole list.

## Why it matters
Attention uses it to share out focus between tokens. The last layer uses it to get
next-token probabilities.

## Check yourself
1. Which is bigger, the top share of `[7, 5]` or of `[2, 0]`?
2. What is softmax of `[4, 4]`?

<details><summary>Answers</summary>

1. Neither, both are 88%: the gap is 2 in both
2. `[0.5, 0.5]`
</details>

## What each step does

| Step | What it does |
|---|---|
| Find the largest score | Picks the shift that prevents overflow |
| Subtract it | Makes every score 0 or below; shares don't change |
| e^ | Makes everything positive and widens the gaps |
| Add up | Gets the total (a reduction) |
| Divide | Turns each value into a share of 1 |

## Where it's used
- **Attention:** turns relevance scores into how much of each token to mix in
- **Final layer:** turns a score for every token in the vocabulary into probabilities
- **Sampling:** temperature divides the scores before softmax. Below 1 sharpens the
  choice, above 1 flattens it

**For inference speed:** it needs a max and a sum over the whole list, so it has waiting
points. Fast attention kernels work on it in chunks.

## Read next
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): section 3.2.1, softmax in attention
- [Accurately computing the log-sum-exp and softmax functions](https://eprints.maths.manchester.ac.uk/2765/): the overflow problem, properly
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867): max and total in one pass (short)
- [FlashAttention](https://arxiv.org/abs/2205.14135): for phase 4; your RTX 2060 can't run version 2, but the idea still applies

## In my words
-
