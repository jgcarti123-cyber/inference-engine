# Feed-forward

**In one line:** each word, alone, is asked many questions; the "yes" answers each add their note to the word.

```
x ──► ask questions ──► filter ──► write back ──► add to x
[11, 896]  [11, 4864]  [11, 4864]  [11, 896]      [11, 896]
```

| Move | Maths |
|---|---|
| 1. Ask | dot product of the word with every question; questions are [4864, 896] |
| 2. Filter | ReLU: `max(0, answer)`. Qwen uses a softer one, SwiGLU |
| 3. Write back | each answer × its question's note, added up; notes are [4864, 896] |
| 4. Add | the result is added to x, so it must have x's shape |

## By hand
```
x = [2, 1]    questions [1,0] [1,-1] [-1,1]    notes [1,0] [0,2] [-1,1]

ask     [2, 1, -1]
filter  [2, 1, 0]
write   2×[1,0] + 1×[0,2] + 0×[-1,1] = [2, 2]
add     [2, 1] + [2, 2] = [4, 3]
```

## Qwen's real filter: SwiGLU
```
word ──► gate questions  ──► SiLU ──┐
                                    × ──► final answers ──► write back ──► add to x
word ──► value questions ───────────┘
```
- **SiLU** = answer × 1 / (1 + e^(-answer)). A dimmer: big yes stays, big no is almost 0, near zero is in between.
- **Gate** = how open the slot is. **Value** = what goes through. Closed gate (0) blocks any value.
- A negative final answer **subtracts** the note. SiLU alone can hardly do that (never below about -0.28).
- Three tables, each [4864, 896]: gate, value, notes.

```
gate, after SiLU  [1.76,  0.73, 0]
value             [1,    -2,    5]
final answers     [1.76, -1.46, 0]
```
Real Qwen, "bank", layer 2, slot 554: SiLU(1.182) = 0.905, and 0.905 × 2.139 = 1.936.

## Easy to mix up
- The questions belong to the **layer**, not the word. Same for every word in a layer, different in each layer.
- Each word gets all 4,864 answers, so 11 words give [11, 4864].
- Write back uses the **notes**, not the questions again. Both fit in shape, so nothing crashes, but Qwen's next word turns from " fish" into junk. Right shapes do not prove right logic.

## Check yourself
1. Does token 5's result depend on token 4 in this step?
2. Why must write back end at 896 numbers?
3. What is a dead ReLU?

<details><summary>Answers</summary>

1. No. Words only share in attention.
2. It is added to x.
3. A question that says "no" to every word, so it always outputs 0 and gets no signal to improve.
</details>

## In my words

