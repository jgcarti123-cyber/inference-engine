# Matrix multiplication

**In one line:** number (i, j) of the answer is row i of A dotted with column j of B.

    C[i][j] = Σₖ A[i][k] B[k][j]

## Shapes
`[m, n] x [n, p] = [m, p]`, using m × n × p multiplications.

## In attention
`scores = Q Kᵀ`. The transpose stands each K up as a column.
```
      Q [3,2]        Kᵀ [2,3]        scores [3,3]
     [ 1  0 ]       [ 1  0  1 ]      [ 1  0  1 ]
     [ 0  1 ]   x   [ 0  1  1 ]  =   [ 0  1  1 ]
     [ 2  0 ]                        [ 2  0  2 ]
```

## What can run at the same time
- All m × n × p multiplications
- All m × p cells: no cell needs another
- Additions within one cell wait for the products, and can be done in pairs

## Where it's used
Q, K, V, attention scores, mixing the V's (`softmax(scores) V`) and the feed-forward
layers. It's where most of an LLM's compute goes.

## Read next
- [3Blue1Brown: linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
- [BLAS](https://www.netlib.org/blas/): the standard fast versions

## Check yourself
1. Shape of `[5, 896] x [896, 64]`?
2. How many multiplications for 512 x 512 times 512 x 512?

<details><summary>Answers</summary>

1. `[5, 64]`
2. 134,217,728
</details>

## In my words
-
