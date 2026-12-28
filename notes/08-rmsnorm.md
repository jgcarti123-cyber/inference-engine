# RMSNorm

**In one line:** bring each word back to a standard size, so every layer's weights see the same scale.

The name read backwards: **S**quare, **M**ean, **R**oot, then divide.
```
x = [1, 7]
square      [1, 49]
mean        50 / 2 = 25          (Qwen adds 0.000001 here)
root        5
divide      [0.2, 1.4]
× weight    [3, 0.5]  →  [0.6, 0.7]
```
[2, 14] gives [0.2, 1.4] too: the size is thrown away, the pattern is kept.

## Where
```
x ─┬─► RMSNorm ──► attention ─────► add to x
   └─► RMSNorm ──► feed-forward ──► add to x
```
Twice per layer, plus once at the end: 24 × 2 + 1 = 49. It makes a rescaled copy; the add uses the original x.

## Why
- Every layer adds to x, so its size drifts: "bank" goes from 0.02 (layer 1) to 2.93 (layer 24).
- √d and softmax work on the scores. RMSNorm works on the word itself, and feed-forward has no √d or softmax.

## Easy to mix up
- "Mean" already includes the divide. Do not divide by 896 again.
- Square first, or [-5, 5] would average to 0.
- The tiny 0.000001 stops a divide by 0. It only shows when a word is very small.

## Check yourself
1. How many learned numbers does one RMSNorm have in Qwen?
2. Does one word's RMSNorm depend on another word?

<details><summary>Answers</summary>

1. 896, one per position, shared by all words.
2. No.
</details>

## In my words

