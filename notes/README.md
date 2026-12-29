# Notes

Short notes to reread, one file per concept. Written with Claude; the "In my words" part is mine.

1. [Dot product and matrix x vector](01-dot-product.md)
2. [Softmax](02-softmax.md)
3. [Attention](03-attention.md)
4. [Matrix multiplication](04-matmul.md)
5. [What attention is for: layers and steps](05-layers.md)
6. [Inside Qwen: layers, heads, feed-forward](06-inside-qwen.md)
7. [Feed-forward](07-feed-forward.md)
8. [RMSNorm](08-rmsnorm.md)
9. [Feed-forward: one real example](09-feed-forward-real-example.md)
10. [The whole pipeline](10-pipeline.md)
11. [RoPE](11-rope.md)
12. [KV cache](12-kv-cache.md)

## Where these fit
```
token vectors → matrix x vector → Q, K, V → Q · K → softmax → mix V → ... → softmax → next token
                (lesson 1)                  (lesson 1) (lesson 2)          (lesson 2)
```

## Papers for later
- [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864): phase 1
- [RMSNorm](https://arxiv.org/abs/1910.07467): phase 1
- [Grouped-query attention](https://arxiv.org/abs/2305.13245): phase 1
