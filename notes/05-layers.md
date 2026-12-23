# What attention is for: layers and steps

**In one line:** attention lets a word gather clues from earlier words; many layers build
clues on clues; the last word's vector picks the next word.

Example: "We fished from the river bank and caught a ___"

## One layer: how "bank" becomes a river bank
Toy vectors are [water, money]. Real ones are much longer and their numbers have no labels.
"bank" starts as [2, 2], unsure. Only three words are shown. Q of bank = [2, 0].
```
          K         V
the     [0, 0]    [0, 0]
river   [2, 0]    [4, 0]
bank    [1, 1]    [1, 1]

                      the     river    bank
1. Q · K              0       4        2
2. ÷ √2               0       2.83     1.41
3. softmax            5%      77%      19%       (rounded)
4. share × V, add     [3.26, 0.19]
5. add to old bank    [2, 2] + [3.26, 0.19] = [5.26, 2.19]   mostly water
```

## Layers
```
table of token vectors → layer 1 → layer 2 → ... → layer 24 → score every token → softmax
                         each layer: attention (share), then feed-forward (process)
```
- Qwen2.5-0.5B has 24 layers, whatever the sentence length
- Same recipe in each, with its own learned matrices
- A longer sentence means more vectors and more attention scores (tokens²), not more layers

## Flow 1: reading the prompt
All words go through together, one layer at a time. Each looks only backwards.
The last word, "a", collects clues and its final vector predicts "fish".

## Flow 2: writing
One new token per step, and each goes through all the layers.
```
[... caught a]       → 24 layers → "fish"
[... caught a fish]  → 24 layers → next
```
Earlier tokens don't change, so their K and V are saved and reused: the **KV cache**.

**Layer vs step:** across layers the meaning gets richer; across steps the sentence gets longer.

## Learned or calculated?
| Learned in training, then frozen | Calculated for every sentence |
|---|---|
| Table of token vectors | Q, K, V |
| W_q, W_k, W_v, feed-forward weights | Attention shares and updated vectors |

## Questions I asked
- Does "cat" differ after layer 1 between "the cat sat" and "the cat ran"? **No.** It only
  sees "the" and itself. (Models like BERT look both ways, so there it would.)
- Does layer 1 predict a word? **No.** Only the output after the last layer does.

## Check yourself
1. In "the cat sat", change "the" to "a". Which vectors change after layer 1?
2. A 2,000-token prompt: how many layers does it go through?

<details><summary>Answers</summary>

1. All three, because every token looks back at the first one
2. 24, the same as a 2-token prompt
</details>

## In my words
-
