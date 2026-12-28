# Lesson 6 · logic

## feed_forward
In: `x` [words, d], `questions` [n, d], `notes` [n, d]. Out: [words, d].

### Version 1 (John)
1. so 11 tokens and 896 numbers come - x - [11,896]
2. Each token is asked the same 4864 questions so basically the dot product of each token to these questions - hence [11,4864] answers (my doubt is what would be the shape of the questions here)
3. Then all positive and 0 remains the same but all the -ve becomes 0
4. Then to get back to [11,896] these are then multiplied to the questions back
5. Then added to x back to get the final part of that layer from the feed forward and this goes into the next layer

Result: FAIL on word A (got [5, 0], by hand [4, 3]). B passed by luck: q3 and its note are the same.

### Version 2 (John)
4. each answer is multiplied by its question's note, then added up

Result: PASS.

## swiglu_feed_forward
In: `x` [words, d], `gate`, `value`, `notes` [n, d]. Out: [words, d].

### Version 1 (John)
1. ask the questions, get the dot answers
2. From the answers do swilu - answer x 1/1+e^(-answer)
3. And multiply this to the value to get the final answer
4. multiply each answer by its question's note, then add up
5. Add to X

Reading used for the code: step 1 asks both sets (gate and value); step 3's "value" is the word's answer to set 2.

Result: PASS on real Qwen, layer 2, all 11 words (largest difference 4.8e-07).
