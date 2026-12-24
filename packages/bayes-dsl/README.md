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

A repeated name, an invalid parameter or observations that can't happen are returned as a `ModelError`, not thrown as an exception.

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

`cabal run ab-test` compares two versions of a page. Version A had 120 conversions from 1,000 visitors, and version B had 150 from 1,000:

| | Importance sampling | Metropolis-Hastings |
|---|---|---|
| Runs or steps | 100,000 | 100,000 |
| Effective sample size | 137 | 910 |
| Mean increase from A to B | 0.0297 | 0.0303 |
| 95% interval | -0.0013 to 0.0615 | 0.0019 to 0.0590 |
| Probability that B is better | 96.5% | 98.2% |

The effective sample size says how many independent results the output is worth. It is low for importance sampling because few random guesses land near rates that fit the data, and low for Metropolis-Hastings because it rejects 97% of its changes. That is why the two answers differ slightly.

## How Metropolis-Hastings works here

The method comes from [*Lightweight Implementations of Probabilistic Programming Languages Via Transformational Compilation*](https://proceedings.mlr.press/v15/wingate11a.html), by David Wingate, Andreas Stuhlmüller and Noah Goodman.

**A run is a set of named choices.** Running a model makes a series of random choices. The paper gives each one a name and stores its value in a database. When the model runs again, each choice looks up its name and reuses the stored value, or draws a new one if there is none. This turns a random program into one that can be replayed and changed in a controlled way.

**One step changes one choice.** The algorithm picks a choice at random, gives it a new value, runs the model again with the other values kept, and then accepts or rejects the result.

**Names decide what can be reused.** If choices were numbered in order, removing one near the start would shift all those after it, and their values would be lost. The paper avoids this by deriving names from each choice's position in the program's structure, using a source-to-source compiler. This package has no compiler step, so names are written by hand, as in `sample "rate"`.

**The number of choices can change.** One choice may decide which others exist. The acceptance rule printed in the paper compares the probabilities of the two runs and of the changed value, but has no term for choices that appear or disappear. This package accepts a move from run `x` to run `x'` with probability `min(1, r)`, where:

```math
\log r = \log \frac{L(x')}{L(x)} + \sum_{i\ \text{reused}} \log \frac{p'(x_i)}{p(x_i)} + \log \frac{N(x)}{N(x')}
```

- `L` is the likelihood of the observations.
- The sum covers the choices that kept their values, since their distributions may have changed. New values are drawn from the model's own distributions, so their probabilities cancel out.
- `N` is the number of choices. A choice is picked with probability `1/N`, so the forward and reverse moves are equally likely to be proposed only if `N` stays the same.

## Limitations

- New values are drawn from the prior, so most are rejected when there is a lot of data. Methods that use gradients, such as Hamiltonian Monte Carlo, would be much more efficient.
- Changing one choice at a time explores strongly related choices slowly.
- There are four distributions: normal, beta, gamma and Bernoulli.
- Every step runs the whole model again, even if little has changed.

## Testing

- Densities add up to 1, and samples have the right mean and variance.
- Beta-Bernoulli and Normal-Normal posteriors match their exact means and variances.
- On a model whose choices change from run to run, both sampling algorithms match exact enumeration.
- Tolerances are based on the effective sample size.

## Related libraries

[`monad-bayes`](https://hackage.haskell.org/package/monad-bayes) has more algorithms, built from monad transformers.
