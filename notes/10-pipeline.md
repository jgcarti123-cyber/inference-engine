# The whole pipeline: from text to next word

Qwen2.5-0.5B, one pass.

```
"We fished from the river bank and caught a big"
        │
        ▼
look up each token's vector ──► x  (896 numbers per token)
        │
┌───────┼───────────────── one layer, repeated 24 times ──────┐
│       ▼                                                     │
│  RMSNorm (a copy of x)                                      │
│       ▼                                                     │
│  14 heads, each one:                                        │
│       make Q, K, V                                          │
│       ★ RoPE turns Q and K ★                                │
│       scores = Q · K ÷ √64                                  │
│       mask the future tokens                                │
│       softmax, then mix the V's                             │
│       ▼                                                     │
│  join the 14 results, mix them ──► ADD to x                 │
│       ▼                                                     │
│  RMSNorm (a copy of the new x)                              │
│       ▼                                                     │
│  feed-forward ───────────────────► ADD to x                 │
└───────┼─────────────────────────────────────────────────────┘
        ▼
last RMSNorm ──► score every possible next token ──► softmax ──► " fish"
```

## Easy to mix up
- RMSNorm happens **twice** per layer: before the heads and before feed-forward.
- The heads and feed-forward read the rescaled copy. Their results are added to the original x.
- RoPE turns only Q and K. Never V, and never x.
- Each head has its own Q weights, but groups of 7 heads share the same K and V.

More on each part: [attention](03-attention.md), [feed-forward](07-feed-forward.md), [RMSNorm](08-rmsnorm.md).

## In my words

