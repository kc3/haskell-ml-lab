# haskell-ml-lab

[![CI](https://github.com/kc3/haskell-ml-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kc3/haskell-ml-lab/actions/workflows/ci.yml)

Machine learning in Haskell, built from small packages that are short enough to read. Each one implements a published idea and shows what Haskell's types, purity and laziness contribute to it.

| Package | What it does | Main idea |
|---|---|---|
| [`optic-ad`](packages/optic-ad) | Reverse-mode automatic differentiation | A derivative is a function that composes, so no tape is needed |
| [`typed-nn`](packages/typed-nn) | Neural networks and attention | Sizes are part of the type, so mismatched layers don't compile |
| [`bayes-dsl`](packages/bayes-dsl) | Probabilistic models | One model runs under several inference algorithms |
| [`mcts-lab`](packages/mcts-lab) | Alpha-beta and Monte Carlo tree search | Game trees are lazy, so rules and search are separate |
| [`stream-etl`](packages/stream-etl) | Parallel feature engineering | Memory stays bounded and output doesn't depend on the number of threads |
| [`ml-core`](packages/ml-core) | Stable numerics, metrics and seeded randomness | |
| [`ml-testkit`](packages/ml-testkit) | Test helpers for gradients, random samples and type errors | |

The [occupancy demo](examples) connects three of them: `stream-etl` computes features from sensor readings, and `typed-nn` learns from them with gradients from `optic-ad`.

## Run it

You need Linux or WSL2, with GHC 9.6.7 and Cabal 3.10 or later from [GHCup](https://www.haskell.org/ghcup/). The first build compiles all dependencies, which takes several minutes.

```sh
cabal update
cabal test all
```

| Command | What it shows |
|---|---|
| `cabal run optic-ad-walkthrough` | Differentiation built from scratch in [one file](packages/optic-ad/walkthrough/Main.lhs) |
| `cabal run typed-nn-train -- spiral` | Training a small classifier |
| `cabal run typed-nn-recall` | Attention compared with a fully connected network |
| `cabal run ab-test` | Two inference algorithms on one A/B test |
| `cabal run connect4 -- play` | Connect 4 against the computer |
| `sh examples/fetch-occupancy.sh && cabal run occupancy` | The end-to-end demo |

## Scope

The packages are for learning and experiments. They run on the CPU, without BLAS or a GPU, and aren't published on Hackage. For production work, PyTorch, JAX, Stan and Polars are faster and far more complete.

The [design document](docs/design.md) explains how the packages fit together and why they are built this way.

## License

[BSD-3-Clause](LICENSE)
