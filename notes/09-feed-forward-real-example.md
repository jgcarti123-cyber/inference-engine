# Feed-forward: one real example

"bank" from "We fished from the river bank and caught a big", in layer 2 of Qwen2.5-0.5B.
Numbers are rounded, so the last digit can be off by one.
Rerun it: `.venv/bin/python lessons/07_rmsnorm/pipeline.py` (change `WORD` or `SLOT` at the top).

## Where the vectors come from
| Vector | Source | Changes with the sentence? |
|---|---|---|
| bank | worked out as the sentence runs, then RMSNorm | yes |
| gate, value, note rows | the model file, learned in training | no |

In the file: `gate_proj` = gate, `up_proj` = value, `down_proj` = notes (stored sideways, [896, 4864]).

## 1. RMSNorm
```
x                 [1.122, 0.139, -0.498, ...]
squares added     52.495
÷ 896             0.0586
root              0.2421
÷ 0.2421          [4.636, 0.572, -2.057, ...]
× learned weight  [0.422, 0.938,  0.566, ...]
= rescaled bank   [1.956, 0.536, -1.165, ...]
```

## 2. Ask: slot 3387
The same bank and the same method, with a different row for gate and value.
```
position     bank   ×  gate row  =  product       ×  value row  =  product
1            1.956     -0.0062      -0.0122           0.0117        0.0228
2            0.536     -0.0188      -0.0101          -0.0128       -0.0069
3           -1.165      0.0364      -0.0424           0.0339       -0.0395
4 to 896     the other 893 products  1.6112                        -1.3469
                                    -------                        -------
                            gate  =  1.5466                value = -1.3705
```

## 3. SwiGLU, then write
```
SiLU     1.5466 × 0.8244 (brightness)  =  1.2750
answer   1.2750 × (-1.3705)            = -1.7474   negative: subtract the note
writes   -1.7474 × [-0.0344, 0.0113, -0.0110, ...] = [0.0602, -0.0197, 0.0192, ...]
```

## More slots
| Slot | Gate | Brightness | SiLU | Value | Answer |
|---|---|---|---|---|---|
| 0 | -0.722 | 0.327 | -0.236 | -0.428 | 0.101 |
| 1 | -0.521 | 0.373 | -0.194 | -0.764 | 0.148 |
| 17 | -3.106 | 0.043 | -0.133 | 0.804 | -0.107 |
| 554 | 1.182 | 0.765 | 0.905 | 2.139 | **1.936**, the strongest |
| 3387 | 1.547 | 0.824 | 1.275 | -1.371 | -1.747 |
| 4863 | -0.400 | 0.401 | -0.160 | -0.642 | 0.103 |

Slot 0: two negatives multiply to a positive.

## 4. Add every slot, then add x
```
slot 3387              [ 0.0602, -0.0197,  0.0192, ...]
slot 17                [-0.0005, -0.0015, -0.0022, ...]
the other 4,862 slots  [ 0.0601,  0.0866,  0.4845, ...]
write back             [ 0.120,   0.065,   0.502,  ...]
+ x (before RMSNorm)   [ 1.122,   0.139,  -0.498,  ...]
= out, to layer 3      [ 1.242,   0.204,   0.004,  ...]
```
Matches the model's own output to within 0.0000005.

## Check yourself
word `[2, 1]`, gate row `[1, 2]`, value row `[3, -1]`, note `[1, -2]`, brightness 0.98. What does the slot write?

<details><summary>Answer</summary>

gate 4, value 5, SiLU 3.92, answer 19.6, writes [19.6, -39.2]
</details>

## In my words

