# bayes-dsl

Describe a probabilistic model once, then choose how to solve it.

## The idea

A model says what is unknown and what was seen. This one estimates how often visitors convert:

```haskell
import BayesDSL

conversionRate :: [Bool] -> Model Double
conversionRate visits = do
  rate <- sample "rate" (Beta 1 1)
  mapM_ (observe (Bernoulli rate)) visits
  pure rate
```

The model is an ordinary value that contains no inference code. Each algorithm gives it a different meaning:

| Function | What it does |
|---|---|
| `prior` | Runs the model, ignoring observations |
| `importance` | Weights each run by how well it explains the observations |
| `metropolisHastings` | Moves between outcomes, changing one choice at a time |
| `enumerate` | Follows every branch and gives exact answers, if all choices are yes or no |

## Example

With 7 conversions from 10 visits, the exact answer is 8/12, or about 0.667:

```haskell
import BayesDSL
import ML.Core.RNG (evalRand, seeded)

main :: IO ()
main = do
  let model = conversionRate (replicate 7 True <> replicate 3 False)
      Right weighted = evalRand (importance 10000 model) (seeded 1)
      Right chain = evalRand (metropolisHastings 10000 model) (seeded 1)
  print (fmap (expectation id) (normalize weighted))
  print (expectation id (equally (samples chain)))
```

A larger example compares two versions of a page. With 120 conversions from 1000 visitors for A, and 150 from 1000 for B:

```text
$ cabal run ab-test
exact mean rates: A 0.1208, B 0.1507

importance sampling, 100000 runs
  effective sample size  137
  rate A      mean  0.1209   95% interval  0.1016 to  0.1422
  rate B      mean  0.1506   95% interval  0.1274 to  0.1755
  B minus A   mean  0.0297   95% interval -0.0013 to  0.0615
  probability that B is better  96.5%

Metropolis-Hastings, 100000 steps
  effective sample size  910
  accepted changes       3.4%
  rate A      mean  0.1205   95% interval  0.1024 to  0.1409
  rate B      mean  0.1508   95% interval  0.1293 to  0.1735
  B minus A   mean  0.0303   95% interval  0.0019 to  0.0590
  probability that B is better  98.2%
```

**Read the effective sample size first.** It says how many independent results the output is worth. Out of 100,000 runs, importance sampling gives the equivalent of only 137, because few random guesses land near rates that fit the data. Metropolis-Hastings does better, but it still rejects most changes. That is why the two answers differ slightly.

## How Metropolis-Hastings works here

Each step redraws one named choice and runs the model again, keeping the other choices. That is why every `sample` needs a name.

A choice can change which other choices exist, so the acceptance rule needs care. It includes the choices whose distributions changed, and the number of choices before and after. Removing either part makes the tests fail.

## Errors

A repeated name, an invalid parameter or observations that can't happen are returned as a `ModelError`, not thrown as an exception.

## Limitations

- New values are drawn from the prior. When there is a lot of data, most are rejected, as the example shows. Methods that use gradients, such as Hamiltonian Monte Carlo, would be much more efficient.
- Changing one choice at a time explores strongly related choices slowly.
- There are four distributions: normal, beta, gamma and Bernoulli.
- Every step runs the whole model again, even if little has changed.

## Testing

- Densities add up to 1, and samples have the right mean and variance.
- Beta-Bernoulli and Normal-Normal posteriors match their exact means and variances.
- On a model whose choices change from run to run, both sampling algorithms match exact enumeration.
- Tolerances are based on the effective sample size, so they reflect how accurate each result should be.

## Related work

- [`monad-bayes`](https://hackage.haskell.org/package/monad-bayes) is a full library with more algorithms, built from monad transformers.
- David Wingate, Andreas Stuhlmüller and Noah Goodman, *Lightweight Implementations of Probabilistic Programming Languages Via Transformational Compilation*, describes the form of Metropolis-Hastings used here.

This package is smaller, and is meant to show how one model can have several interpretations.

## Would Python be better here?

For real analysis, yes. PyMC, NumPyro and Stan have much better samplers and diagnostics. Haskell suits the design: a model is a plain value, `do` notation makes it readable, and the types keep inference code out of it.
