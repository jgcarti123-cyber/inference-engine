# Inside Qwen: layers, heads, feed-forward

**In one line:** in each layer, heads bring a token information from earlier tokens, then
feed-forward works on each token alone; 24 layers later the last vector picks the next word.

Real model, Qwen2.5-0.5B: "We fished from the river bank and caught a big" → " fish" (42.4%)

## The whole trip
```
text → 11 tokens → table 11 × 896 → 24 layers → last vector → 151,936 scores → softmax → " fish"
```
"fished" is split into "f" + "ished": a token is a piece of a word.

## One layer
```
x ─► attention (14 heads) ─► add to x ─► feed-forward ─► add to x ─► next layer
     tokens share                        each token alone
```
```python
for layer in layers:                    # 24, one after another
    x = x + attention(rescale(x))
    x = x + feed_forward(rescale(x))    # rescale = RMSNorm
```

## One attention head
1. Make Q (question), K (label), V (content) from each token, using learned tables
2. score = Q · K / √64
3. softmax → shares
4. new information = shares × V, added to the token

Steps 1 to 3 only decide where to look. **Step 4 is what changes the token.**

"bank", layer 2, head 1:

| token | score | share |
|---|---|---|
| river | 14.16 | 95.2% |
| We | 10.07 | 1.6% |
| the | 10.04 | 1.6% |
| bank | 9.89 | 1.3% |

- Every token does this at the same time, not only "bank"
- A token sees itself and earlier tokens, never later ones (**causal mask**)
- Shapes: Q is [14, 11, 64]; K and V are [2, 11, 64] (7 heads share each set)

## Head vs layer
**Heads run side by side. Layers run one after another.**

Habits seen on this sentence:

| head | habit |
|---|---|
| layer 1, head 2 | looks at itself |
| layer 9, head 8 | looks at the previous token |
| layer 12, head 14 | looks at the first token |
| layer 2, head 1 | mostly the previous token |

No one programmed these. They came out of training.

## Feed-forward
Each token alone: `896 → 4,864 → filter → 896`, added back.
Think of 4,864 questions, each a dot product; the ones that fire add something.
The filter is SwiGLU, more like a dimmer than an on/off switch.

It holds most of a layer's numbers: 13.1 million of 14.9 million (attention: 1.8 million).

## The guess, if we stop early ("logit lens")
| after layer | top guess | share of " fish" |
|---|---|---|
| 1 to 20 | mostly junk | 0% |
| 21 | " amount" | 18% |
| 22 | " fish" | 29% |
| 23 | " fish" | 67% |
| 24 | " fish" | 42% |

Junk does not mean those layers are idle: the output step was built to read layer 24.

## Two surprises
- The first token "We" gets 58% of attention from later tokens on average, "river" 4%.
  Heads with nothing to find park there (**attention sink**).
- "bank → river 95%" is mostly because "river" is the previous token. One head is not proof
  that the model understood "river bank".

## Where you'll meet these again
| Piece | Why it matters for the engine |
|---|---|
| K and V of earlier tokens | saved and reused: KV cache, paged cache, prefix caching |
| 2 K/V sets, not 14 | the KV cache is 7 times smaller |
| Feed-forward | most of a layer's arithmetic: kernels and quantization speed it up |
| 151,936 scores | where sampling (temperature, top-k, top-p) happens |

## Check yourself
1. If attention were switched off, could "bank" find out that "river" came before it?
2. Why can the 14 heads run together, while the 24 layers cannot?

<details><summary>Answers</summary>

1. No. Feed-forward works on each token alone, so nothing moves between tokens.
2. No head needs another head's result from the same layer. Each layer needs the output of
   the one before it.
</details>

## Reading
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): the original design
- [Feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913): what feed-forward stores
- [GLU variants](https://arxiv.org/abs/2002.05202): SwiGLU
- [Attention sinks](https://arxiv.org/abs/2309.17453): the first-token effect
- [RoPE](https://arxiv.org/abs/2104.09864): how position gets into Q and K
- [Grouped-query attention](https://arxiv.org/abs/2305.13245): why only 2 K/V sets

Run it yourself: `.venv/bin/python lessons/05_inside_qwen/look.py`

## In my words
> inside layers are [heads] which calculates the scores of attention with respect to each
> word then feed forward tries to understand the meaning then it goes to the next layer
