# haskell-ml-lab

Machine learning in Haskell, built from small packages: automatic differentiation, shape-typed neural networks, streaming feature engineering, probabilistic programming and game-tree search.

The aim is to show where Haskell's types, purity and concurrency tools help with machine learning code, and to be honest about where they don't.

## Packages

| Package | What it does | Status |
|---|---|---|
| [`typed-nn`](packages/typed-nn) | Neural networks and attention, with sizes checked by the compiler | Ready |
| [`stream-etl`](packages/stream-etl) | Parallel feature engineering in bounded memory | Ready |
| [`bayes-dsl`](packages/bayes-dsl) | Probabilistic models with interchangeable inference | Ready |
| [`optic-ad`](packages/optic-ad) | Reverse-mode automatic differentiation from composable functions | Ready |
| [`ml-core`](packages/ml-core) | Stable numerics, evaluation metrics and seeded randomness | Ready |
| [`ml-testkit`](packages/ml-testkit) | Test helpers for gradients, random samples and type errors | Ready |
| [`mcts-lab`](packages/mcts-lab) | Alpha-beta and Monte Carlo tree search for Connect 4 | Ready |

## See it work together

The [occupancy demo](examples) predicts whether a room is occupied from a week of sensor readings. `stream-etl` parses the files and computes rolling features, and `typed-nn` trains on them with gradients from `optic-ad`:

```sh
sh examples/fetch-occupancy.sh
cabal run occupancy
```

On the following week, logistic regression reaches 97.5% accuracy, compared with 79.0% for always choosing the most common class. A network with a hidden layer does worse than logistic regression, and the [demo's README](examples) shows why.

## Try it

You need GHC 9.6.7 and Cabal 3.10 or later, both available through [GHCup](https://www.haskell.org/ghcup/). Development and testing use Linux. The first build compiles all dependencies, which takes several minutes.

```sh
cabal update
cabal test all
cabal run optic-ad-walkthrough
cabal run typed-nn-train -- spiral
cabal run typed-nn-recall
cabal run ab-test
cabal run connect4 -- play
```

The best place to start reading is the [differentiation walkthrough](packages/optic-ad/walkthrough/Main.lhs), which builds reverse-mode differentiation from scratch in one runnable file.

## Design

- [Design document](docs/design.md): goals, architecture and roadmap
- [Decision records](docs/decisions): why particular tools and approaches were chosen

## License

[BSD-3-Clause](LICENSE)
