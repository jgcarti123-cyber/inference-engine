# Lesson 1 · logic

John writes the steps in plain English. Claude translates them into code exactly
as written, mistakes included, and the checker shows whether the logic holds.

## dot (worked example)
In: `a` [n], `b` [n]. Out: one number.

1. Make a total, starting at 0
2. For each position i in a:
3. Multiply a at i by b at i, and add it to the total
4. Give back the total

## matvec (John's turn)
In: `M` [rows, n], `x` [n]. Out: a list with one number per row.

1. Make totals as same as rows - for example if there are 2 rows we make 2 totals, where every total is set to 0
2. total(i) = total + M[i][n]*x[n] - only n keeps increasing, and all other totals can be calculated simultaneously
3. The answer would be another matrix of Ans[row] containing each totals
