# Attention

**In one line:** each token takes a weighted mix of every token's value.

    attention(Q, K, V) = softmax(Q Kᵀ / √d) V

## Q, K, V
| Vector | Meaning |
|---|---|
| Q (query) | What am I looking for? |
| K (key) | What do I contain? |
| V (value) | What I hand over |

Computed for every token: `Q = W_q x`, `K = W_k x`, `V = W_v x`. The `W` matrices are
learned and fixed; Q, K and V are calculated from the input each time.

## One token, by hand
"the cat sat", Q of "sat" = [2, 0]
```
          K          V
the     [1, 0]    [10,  0]
cat     [0, 1]    [ 0, 10]
sat     [1, 1]    [ 5,  5]

scores    [2,    0,    2   ]     Q · each K       who matters
÷ √2      [1.41, 0,    1.41]
softmax   [0.45, 0.11, 0.45]
mix V's   [6.69, 3.31]           share × V, added what "sat" learns
```

## Shapes
`Q [tokens, d]`, `K [tokens, d]`, `V [tokens, d]` → scores `[tokens, tokens]` → out `[tokens, d]`

## Why
- The scores only say who matters. Mixing V brings in the information.
- √d stops long vectors from giving huge scores, where one token takes almost everything.
- All tokens can run in parallel: none waits for another's new vector.

**What it's actually for:** see [layers and steps](05-layers.md).

## Not covered yet
In real models the mix is added to the token's old vector, and a token may only look at
itself and earlier tokens.

## Where it's used
Every layer of the model. Its cost grows with tokens², which is why long chats get slow
and why the KV cache (phase 1) matters.

## Read next
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): section 3.2
- [FlashAttention](https://arxiv.org/abs/2205.14135): later, for speed

## Check yourself
1. If all scores are equal, what is the new vector?
2. 10 tokens: what shape are the scores?

<details><summary>Answers</summary>

1. The plain average of the V's
2. `[10, 10]`
</details>

## In my words
-
