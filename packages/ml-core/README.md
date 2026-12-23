# ml-core

Numeric functions, metrics and randomness shared by the other packages.

| Module | Contents |
|---|---|
| `ML.Core.Math` | `sigmoid`, `softplus`, `logSumExp`, `softmax` and logarithmic versions |
| `ML.Core.Metrics` | Mean squared error, cross-entropy, accuracy, precision, recall |
| `ML.Core.RNG` | Random values that depend only on a seed |

## Example

```haskell
import Data.Vector.Unboxed qualified as V
import ML.Core.Math (logSumExp)
import ML.Core.Metrics (precision)
import ML.Core.RNG (evalRand, normal, seeded)

-- Adding exp 1000 twice would overflow. This doesn't:
-- logSumExp (V.fromList [1000, 1000]) == 1000 + log 2

-- Metrics explain why they can't be computed, instead of returning NaN:
-- precision True [False, False] [True, False] == Left NoPositives

-- The same seed always gives the same number:
draw :: Double
draw = evalRand normal (seeded 42)
```

## Limitations

- Metrics take lists and are meant for evaluation, not inner training loops.
- `softmax` and `logSoftmax` need finite scores.
- Random numbers come from `splitmix`. They aren't suitable for cryptography.

## Related work

[`log-domain`](https://hackage.haskell.org/package/log-domain) provides a number type for logarithmic arithmetic, and [`mwc-random`](https://hackage.haskell.org/package/mwc-random) offers more distributions. This package covers only what the rest of the repository needs.

## Would Python be better here?

SciPy and scikit-learn cover far more. The Haskell difference is in the types: a random computation is marked as `Rand`, so hidden global random state can't affect a result, and an undefined metric is a separate case rather than a number.
