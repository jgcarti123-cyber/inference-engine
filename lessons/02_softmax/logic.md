# Lesson 2 · logic

## softmax
In: `scores` [n]. Out: `shares` [n], all positive, adding up to 1.

### Version 1 (John)
1. Convert every number in scores[i] to its e to the powered i and i++
2. create a variable total=0, total=total+e^i
3. now divide each e^i with the total to get the shares[n] matrix

Result: FAIL. Steps 1 and 2 used the position i instead of the value scores[i].

### Version 2 (John)
1. Convert every number in scores[i] to its e to the powered scores[i] and i++
2. create a variable total=0, total=total+e^scores[i]
3. now divide each e^scores[i] with the total to get the shares[n] matrix
Result: PASS.

### Version 3 (John): no overflow
0. Take c = the largest score, and subtract it from every score
Then steps 1 to 3 as in version 2.
Result: PASS, including scores around 1000.
