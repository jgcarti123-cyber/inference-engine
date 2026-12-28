# Lesson 7 · logic

## rms_norm
In: `x` [words, d], `weight` [d]. Out: [words, d].

### Version 1 (John)
1. square each number in x - [11,896]
2. take the mean of a row and divide it by 896
3. take the root of this answer
4. and divide each number of the row by this answer
5. Do this parallelly for all 11

Result: FAIL. Step 2 divides by d twice (a mean already includes it), and the weight is never used.

### Version 2 (John)
Step 2 unchanged. New step 5: after the divide each position is multiplied again by the learned weight.

Result: FAIL, only step 2 left.

### Version 3 (John)
2. add all the squares in a row and divide by 896

Result: small check PASS, 47 of 49 on Qwen. The two misses are in layer 1, where words are tiny.
Given by Claude: add 0.000001 before the root, so a word of all zeros never divides by 0.
