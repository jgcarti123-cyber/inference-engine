# KV cache: not working out the same thing twice

**In one line:** save every token's K and V in every layer, so each new word only sends one token through the model.

## Where the loop is
One run through the 24 layers takes all the tokens together and gives **one** next word. Each new word needs another run.
```
run 1    I saw the dog chase the cat         ──► next word
run 2    I saw the dog chase the cat up      ──► next word
```
Layers run one after another. The 14 heads work side by side. Only the last token's vector picks the next word.

## K and V are different in every layer
```
layer 1    x from the lookup table     × layer 1's weights   ──► K, V for layer 1
layer 2    x after layer 1 added to it × layer 2's weights   ──► K, V for layer 2
```
So the cache is a cabinet with 24 drawers, one per layer. Layer 5 only ever opens drawer 5.

## Run 1: prefill
All 7 tokens go through. Each layer saves its K and V.

## Run 2 onwards: decode
Only the new word goes through. In each layer it:
```
1. makes its own Q, K, V
2. adds its K and V to that layer's drawer     (now 8 tokens)
3. compares its Q with all 8 K's, mixes all 8 V's
4. goes through feed-forward, then on to the next layer
```

## Why the saved ones are still right
Later words are masked, so an old token never sees the new word. Its x stays the same in every layer, and so do its K and V.
RoPE is fine too: a token keeps its position, so its K is saved already turned.

Q is not saved. A token's Q asks only its own question, once. Its K and V are used by every later word.

## The price: memory
```
24 layers × 2 (K and V) × 2 sets × 64 numbers = 6,144 numbers per token = 12 KB in FP16
```
It grows with every word.

## Checked on Qwen2.5-0.5B
`.venv/bin/python lessons/09_kv_cache/see.py`

| "I saw the dog chase the cat up" | Next word |
|---|---|
| all 8 tokens again | " the" 27.5% |
| 1 new token + cache | " the" 27.5% |

The old tokens' K and V match with and without the new word, down to rounding.

## In my words

