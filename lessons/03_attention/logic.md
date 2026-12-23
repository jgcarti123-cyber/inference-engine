# Lesson 3 · logic

## attention
In:  Q [tokens, d], K [tokens, d], V [tokens, d]
Out: [tokens, d], one new vector per token
Tools: dot, matvec, softmax, "divide by the square root of d"

### Version 1 (John)
1. We find the dot product to find the word similar to the words with their key value
2. first after getting the dot product we divide by root d - d is the number of numbers in the matrix, then do the softmax then with the help of the values of other words find the new word
3. again from the V's, after the softmax we multiply with the values to get to the new word
4. We can do this parallelly for every token because the q,k,v does not really change for a specific sentence

Review: step 3 was missing an action. d is the count of numbers in each Q or K vector.

Fix to step 3 (John): add them together
Result: PASS.
