# Lesson 4 · logic

## matmul
In: `A` [m, n], `B` [n, p]. Out: `C` [m, p].

### Version 1 (John)
1. qxk(transpose)
2. for the number (i,j) in the matmul matrix - do the product of ith row in Q and jth column in Kt
3. just like explained before the multiplication is done and added to get the final number
4. Everything except the addition can be done at the same time because addition waits for the multiplication to get solve

Note: step 1 is the attention case (A = Q, B = K transposed). matmul takes B as given.
Result: PASS.
