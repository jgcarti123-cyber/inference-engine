# RoPE: how attention knows word order

**In one line:** turn each Q and K by its position, so the score depends on how far apart two words are.

## The problem
```
I    saw   the   dog   chase   the   cat
0     1     2     3      4      5     6
```
In layer 1 both "the"s have the same vector, so the same K and the same score. "cat" cannot tell which one is beside it.

## The idea, in small numbers
Treat Q and K as arrows. Turn = position × 10°. Both start as [1, 0].

| Word | Position | Turn | After |
|---|---|---|---|
| cat (Q) | 6 | 60° | [0.50, 0.87] |
| near "the" (K) | 5 | 50° | [0.64, 0.77] |
| far "the" (K) | 2 | 20° | [0.94, 0.34] |

```
cat · near the = 0.98    gap 10°
cat · far the  = 0.77    gap 40°
```
**position → turn → gap → score.** A dot product is length × length × cos(gap). Turning keeps the lengths and changes only the gap.

## The rule for turning
```
[a, b]  ──►  [a × cos - b × sin,   a × sin + b × cos]
```

## In Qwen
- 896 numbers ÷ 14 heads = 64 per head = 32 arrows. Numbers 1 and 33 are arrow 1, 2 and 34 are arrow 2, ...
- Speed of arrow i = 1,000,000 ^ (-(i - 1) / 32) radians per word: 57.3°, 37.2°, 24.2°, ... Fixed, not learned.
- Fast arrows separate close words. Slow ones separate near from far, because a fast arrow soon goes all the way round and repeats.
- Every token, every head, every layer. Q and K only; never V, never x. No shape changes.

## Real example: "cat", layer 1, head 14
Arrow 1:

| | Position | Before | Turn | After |
|---|---|---|---|---|
| Q cat | 6 | [-0.248, -0.217] | 343.8° | [-0.299, -0.139] |
| K near "the" | 5 | [-11.966, -48.683] | 286.5° | [-50.077, -2.335] |
| K far "the" | 2 | [-11.966, -48.683] | 114.6° | [49.247, 9.379] |

```
             arrow 1   arrow 2   arrow 3   the other 29     sum       ÷ √64
near "the"     15.3      10.2       7.3       1167.6       1200.4    150.05
far  "the"    -16.0      -5.0       4.0       1169.2       1152.2    144.03
```

| Token | Score without RoPE | Share | Score with RoPE | Share |
|---|---|---|---|---|
| I | 147.35 | 4.7% | 144.23 | 0.3% |
| saw | 147.75 | 7.0% | 143.07 | 0.1% |
| the (far) | 149.26 | 31.9% | 144.03 | 0.2% |
| dog | 147.86 | 7.9% | 144.30 | 0.3% |
| chase | 147.90 | 8.2% | 147.17 | 4.7% |
| **the (near)** | 149.26 | 31.9% | 150.05 | **84.5%** |
| cat | 147.91 | 8.3% | 147.91 | 10.0% |

Then the shares mix the V's (not turned), the 14 heads are joined and mixed, and the result is added to x.
This head was picked because it shows the effect clearly; other heads use distance differently.

## Rerun it
| Script in `lessons/08_rope/` | Shows |
|---|---|
| `cat.py` | the example above, every step |
| `two_the.py` | both "the"s in all 14 heads |
| `see.py` | same words, different positions; attention with and without RoPE |
| `one_pair.py` | one arrow in full, then all 32 |

## Easy to mix up
- The model never works out "1 apart". The distance shows up in the dot product by itself.
- Both Q and K must turn. Turning only K would tie the score to K's place in the text.
- Real arrows do not start in the same direction. Training sets the starting gap; RoPE adds to it.

Paper: [RoFormer](https://arxiv.org/abs/2104.09864)

## In my words

